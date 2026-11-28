"""Side-effect guard: at-most-once effect execution per operation key.

Wrap a tool function. Every invocation must carry an operation key grounded
in the caller's operation identity (adapter-supplied, e.g. the framework's
retry-stable calling object) - never argument equality, which cannot
distinguish a legitimate repeat from a retry.

Semantics:
- fresh key: record durable intent, execute, record result. On exception the
  operation becomes UNKNOWN (the effect may have happened) and the error
  propagates.
- succeeded: replay the recorded result without re-executing.
- intent, active, same owner: a concurrent duplicate - raise.
- intent (inactive) or unknown: a previous attempt may have executed the
  effect - raise OperationUnknown; never re-execute automatically.

Serialization/replay contract (honest): results are recorded as JSON. Replay
returns the JSON-decoded value, so only JSON types survive the round trip
(tuples replay as lists, custom objects are unsupported). A result that is
not JSON-serializable cannot be replayed: the operation is marked UNKNOWN
(not left active) and OperationUnknown is raised even though the effect ran.
Design tools to return JSON-serializable results.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import threading

from .ledger import INTENT, SUCCEEDED, UNKNOWN, Ledger, ResultNotSerializable, new_owner

# Adapters (e.g. CrewAI) set this to the current framework operation id.
current_operation_key: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "toolcall_guard_operation_key", default=None
)


class GuardError(Exception):
    pass


class OperationUnknown(GuardError):
    """A previous attempt at this operation may have executed the effect."""


class ConcurrentOperation(GuardError):
    """The same operation is executing concurrently in this process."""


class MissingOperationKey(GuardError):
    """No grounded operation identity available for this invocation."""


class Guard:
    def __init__(self, ledger: Ledger, owner: str | None = None):
        self.ledger = ledger
        self.owner = owner or new_owner()

    def _operation_key(self, fn, key_fn, args, kwargs) -> str:
        key = key_fn(*args, **kwargs) if key_fn else current_operation_key.get()
        if not key:
            raise MissingOperationKey(
                "no operation key: pass key_fn or call within an adapter context"
            )
        return f"{fn.__module__}.{getattr(fn, '__qualname__', fn.__name__)}:{key}"

    def _enter(self, key):
        """Returns (False, None) for a fresh operation (caller executes) or
        (True, recorded_result) for a replay. A recorded None result replays
        as None without confusion. Raises for ambiguous/concurrent."""
        state = self.ledger.begin(key, self.owner)
        if state == "fresh":
            return False, None
        if state == SUCCEEDED:
            return True, self.ledger.result(key)
        if state == INTENT and self.ledger.is_active(key, self.owner):
            raise ConcurrentOperation(key)
        # intent (inactive: raised or crashed) or unknown: ambiguous
        raise OperationUnknown(key)

    def _finish(self, key, result):
        try:
            self.ledger.succeed(key, self.owner, result)
        except ResultNotSerializable as e:
            # the effect ran but cannot be recorded for replay: surface the
            # honest ambiguous state instead of a bare serialization error
            raise OperationUnknown(
                f"{key}: effect executed but result is not JSON-serializable; "
                "operation marked unknown, it will not be retried"
            ) from e
        return result

    def _abandon(self, key, e: BaseException):
        # includes asyncio.CancelledError: after invocation began the effect
        # is unknowable, so the operation becomes unknown
        self.ledger.abandon(key, self.owner, f"{type(e).__name__}: {e}")

    def wrap(self, fn, key_fn=None, side_effect=True):
        """Wrap fn. key_fn(*args, **kwargs) -> str supplies the operation key;
        default reads the adapter contextvar.

        side_effect=False declares a pure/read-only tool: no ledger writes,
        retries always pass through (nothing to duplicate)."""

        if not side_effect:
            @functools.wraps(fn)
            def passthrough(*args, **kwargs):
                return fn(*args, **kwargs)

            passthrough.__wrapped__ = fn
            return passthrough

        if asyncio.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args, **kwargs):
                # intent is recorded synchronously BEFORE the first await; a
                # cancellation mid-invocation lands in BaseException -> unknown
                key = self._operation_key(fn, key_fn, args, kwargs)
                done, replay = self._enter(key)
                if done:
                    return replay
                try:
                    result = await fn(*args, **kwargs)
                except BaseException as e:
                    self._abandon(key, e)
                    raise
                return self._finish(key, result)

            async_wrapper.__wrapped__ = fn
            return async_wrapper

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = self._operation_key(fn, key_fn, args, kwargs)
            done, replay = self._enter(key)
            if done:
                return replay
            try:
                result = fn(*args, **kwargs)
            except BaseException as e:
                self._abandon(key, e)
                raise
            return self._finish(key, result)

        wrapper.__wrapped__ = fn
        return wrapper

    def recover(self, probe: bool = True):
        """Startup recovery of dead owners' intents.

        Default probe mode only recovers owners provably dead on this machine
        (pid not alive under the same boot_id): a live concurrent process's
        intents are never marked unknown. probe=False falls back to the
        explicit allowlist {self.owner} - use only for single-process
        deployments; it can mis-mark a live peer.

        Note: Guard instances sharing one explicit owner string across
        processes defeat the concurrency check (a crashed peer's intent looks
        active to the survivor). Use the default per-process owner."""
        if probe:
            return self.ledger.recover(probe=True)
        return self.ledger.recover({self.owner})


_thread_lock = threading.Lock()  # exported for tests that need it

"""Durable operation ledger: pre-call intent, post-call result, crash-honest states.

A local ledger CANNOT guarantee exactly-once remote effects: if the process
crashes (or the network answer is lost) between performing the effect and
recording its result, the true outcome is unknowable from here. The ledger
therefore records durable pre-call intent, and any intent left open by a dead
owner becomes UNKNOWN on sight - never silently retried. The guarantee offered
is at-most-once effect execution per operation key, plus an explicit signal
when the outcome is ambiguous.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid

INTENT = "intent"
SUCCEEDED = "succeeded"
UNKNOWN = "unknown"  # effect may or may not have happened; never auto-retry


class Ledger:
    """SQLite-backed ledger. One row per operation key.

    States: intent (recorded before invocation, active while executing),
    succeeded (result recorded), unknown (ambiguous - crash or raised after
    invocation started). Transitions are atomic single statements.
    """

    def __init__(self, path: str):
        self.path = path
        self._local = threading.local()
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute(
                """CREATE TABLE IF NOT EXISTS ops(
                    key TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 0,
                    result TEXT,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL)"""
            )

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30)
            conn.isolation_level = None  # autocommit; explicit BEGIN where needed
            self._local.conn = conn
        return conn

    def begin(self, key: str, owner: str) -> str:
        """Record durable intent. Returns 'fresh' if this call owns the
        operation, otherwise the current state ('intent', 'succeeded',
        'unknown'). Atomic via INSERT OR IGNORE + read."""
        now = time.time()
        with self._conn() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO ops(key, state, owner, active, created_at, updated_at)"
                " VALUES (?, ?, ?, 1, ?, ?)",
                (key, INTENT, owner, now, now),
            )
            if cur.rowcount == 1:
                return "fresh"
            row = c.execute("SELECT state FROM ops WHERE key=?", (key,)).fetchone()
            return row[0]

    def is_active(self, key: str, owner: str) -> bool:
        row = self._conn().execute(
            "SELECT active FROM ops WHERE key=? AND owner=?", (key, owner)
        ).fetchone()
        return bool(row and row[0])

    def succeed(self, key: str, owner, result) -> None:
        """Record a successful result. If the result is not JSON-serializable
        the effect HAS already happened but cannot be replayed: the operation
        is marked unknown (never left intent/active) and
        ResultNotSerializable is raised."""
        try:
            payload = json.dumps(result)
        except (TypeError, ValueError) as e:
            with self._conn() as c:
                c.execute(
                    "UPDATE ops SET state=?, active=0, error=?, updated_at=? WHERE key=? AND owner=?",
                    (UNKNOWN, f"result not JSON-serializable ({type(e).__name__})",
                     time.time(), key, owner),
                )
            raise ResultNotSerializable(key) from e
        with self._conn() as c:
            c.execute(
                "UPDATE ops SET state=?, active=0, result=?, updated_at=? WHERE key=? AND owner=?",
                (SUCCEEDED, payload, time.time(), key, owner),
            )

    def abandon(self, key: str, owner: str, error: str) -> None:
        """The invocation raised after intent was recorded. The effect may
        have happened; the honest state is unknown, not retryable."""
        with self._conn() as c:
            c.execute(
                "UPDATE ops SET state=?, active=0, error=?, updated_at=? WHERE key=? AND owner=?",
                (UNKNOWN, error[:2000], time.time(), key, owner),
            )

    def get(self, key: str):
        return self._conn().execute(
            "SELECT key, state, owner, active, result, error, created_at, updated_at"
            " FROM ops WHERE key=?",
            (key,),
        ).fetchone()

    def result(self, key: str):
        row = self._conn().execute(
            "SELECT result FROM ops WHERE key=? AND state=?", (key, SUCCEEDED)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def recover(self, live_owners: set[str] | None = None,
                probe: bool = False) -> list[str]:
        """Mark dead owners' intents as unknown. Returns recovered keys.

        live_owners: explicit allowlist of owners that can still be executing
        (normally just the current owner). Anything not listed is recovered.

        probe=True is the safer mode for shared machines: an owner is
        recovered only when it is provably dead - its recorded pid is not
        running under the same boot_id. A live process's intents are never
        marked unknown. Residual risk: pid reuse within the same boot can
        mimic liveness; owners from other machines are never probe-dead and
        are left alone (documented limit, not silently recovered)."""
        now = time.time()
        with self._conn() as c:
            rows = c.execute("SELECT key, owner FROM ops WHERE state=?", (INTENT,)).fetchall()
            if probe:
                dead = [k for k, o in rows if not owner_alive(o)]
            else:
                live = live_owners or set()
                dead = [k for k, o in rows if o not in live]
            for k in dead:
                c.execute(
                    "UPDATE ops SET state=?, active=0, updated_at=? WHERE key=? AND state=?",
                    (UNKNOWN, now, k, INTENT),
                )
        return dead


def _boot_id() -> str | None:
    """Linux boot id; None on platforms without /proc (Windows, macOS)."""
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return None


class ResultNotSerializable(Exception):
    """The effect ran, but its result cannot be JSON-recorded for replay."""


def new_owner() -> str:
    """Owner identity: pid + boot_id + random id. pid lets a same-machine
    recovery probe check liveness; boot_id distinguishes pids across reboots;
    the random id distinguishes processes that share a pid over time (pid
    reuse within a boot remains a documented residual risk)."""
    boot = _boot_id() or "noboot"
    return f"pid{os.getpid()}@{boot}:{uuid.uuid4().hex}"


def owner_alive(owner: str) -> bool:
    """Same-machine liveness probe for owners minted by new_owner().

    Fails closed: anything uncertain means 'alive' (never recover). Without
    /proc (Windows, macOS) there is no boot_id, so pid liveness alone is not
    trusted (pid reuse) and every owner counts as alive - probe recovery is
    effectively disabled on those platforms."""
    try:
        pid_s, rest = owner.split("@", 1)
        boot = rest.split(":", 1)[0]
        pid = int(pid_s[3:])
    except (ValueError, IndexError):
        return True  # unparseable: cannot prove dead
    current_boot = _boot_id()
    if boot == "noboot" or current_boot is None:
        return True  # no /proc: cannot rule out pid reuse - fail closed
    if boot != current_boot:
        return False  # different boot: that process is gone
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by someone else
    except OSError:
        return True  # unusual platform error: fail closed
    return True

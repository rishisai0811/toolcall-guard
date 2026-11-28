"""CrewAI adapter: grounded operation identity for CrewAI's retry paths.

Grounded behavior (crewai 1.15.45, crewai/tools/tool_usage.py):
- ToolUsage.use() retries any exception by recursing self.use(calling=calling)
  with the SAME ToolCalling object, up to _max_parsing_attempts (3); the async
  path ause() does the same via self.ause(calling=...).
- ToolCalling carries only tool_name + arguments: no framework operation id.
- The calling OBJECT is therefore the only identity that is stable across a
  framework retry and distinct across separate logical operations.

install() patches ToolUsage.use/ause: the first time a calling object is
seen it is minted an operation id; re-entries (retries) with the same object
reuse it. The id is exposed via the toolcall_guard contextvar, which guarded
tool functions read by default. The tool's invoke/ainvoke run INSIDE the
patched methods, so every framework invocation path passes the guard.
"""

from __future__ import annotations

import threading
import uuid
import weakref


from ..guard import current_operation_key

_lock = threading.Lock()
_registry: dict[int, tuple[weakref.ref, str]] = {}


def _operation_id_for(calling) -> str:
    k = id(calling)
    with _lock:
        entry = _registry.get(k)
        if entry is not None and entry[0]() is calling:
            return entry[1]
        op_id = uuid.uuid4().hex

        def _purge(ref, k=k):
            with _lock:
                if _registry.get(k, (None, None))[0] is ref:
                    _registry.pop(k, None)

        _registry[k] = (weakref.ref(calling, _purge), op_id)
        return op_id


import asyncio

_originals: dict[str, object] = {}
_key_fn = None


def _operation_id(calling) -> str:
    """Grounded identity: explicit caller-supplied key when the app provides
    one (survives restart/reconstruction), else per-object id (same-process
    retries only)."""
    if _key_fn is not None:
        supplied = _key_fn(calling)
        if supplied:
            return f"explicit:{supplied}"
    return f"obj:{_operation_id_for(calling)}"


def _patch(method_name: str) -> None:
    from crewai.tools.tool_usage import ToolUsage

    current = getattr(ToolUsage, method_name)
    if getattr(current, "_toolcall_guard_patched", False):
        return  # reentrant install: no double-wrap

    _originals[method_name] = current

    def make_sync(orig):
        def use_with_guard(self, calling, tool_string):
            token = current_operation_key.set(_operation_id(calling))
            try:
                return orig(self, calling=calling, tool_string=tool_string)
            finally:
                current_operation_key.reset(token)

        return use_with_guard

    def make_async(orig):
        async def ause_with_guard(self, calling, tool_string):
            token = current_operation_key.set(_operation_id(calling))
            try:
                return await orig(self, calling=calling, tool_string=tool_string)
            finally:
                current_operation_key.reset(token)

        return ause_with_guard

    wrapped = (
        make_async(current)
        if asyncio.iscoroutinefunction(current)
        else make_sync(current)
    )
    wrapped._toolcall_guard_patched = True
    setattr(ToolUsage, method_name, wrapped)


def install(key_fn=None) -> None:
    """Idempotent: patch ToolUsage.use and ToolUsage.ause.

    key_fn: optional callable(calling) -> str giving a caller-supplied stable
    operation id. Use it when the app has a durable id for the logical
    operation (task id, step id): object-derived ids only survive within one
    process and cannot protect across restart or reconstructed callings."""
    global _key_fn
    _key_fn = key_fn
    _patch("use")
    _patch("ause")


def uninstall() -> None:
    """Restore the original ToolUsage methods."""
    from crewai.tools.tool_usage import ToolUsage

    for name, orig in _originals.items():
        setattr(ToolUsage, name, orig)
    _originals.clear()

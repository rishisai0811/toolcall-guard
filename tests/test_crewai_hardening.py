"""Hardening: async path, reentrant install, cache interaction, pre- vs
post-invocation exceptions, cancellation, and the identity limits.

All effects are in-memory fakes; no external side effect is ever touched.
"""

import asyncio
import os
import types

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import pytest
from pydantic import BaseModel

from toolcall_guard import Guard, Ledger, OperationUnknown
from toolcall_guard.adapters import crewai as crewai_adapter

from fakes import FakeMailer


class MailArgs(BaseModel):
    to: str
    body: str


def _sync_tool(mailer, guard=None):
    from crewai.tools.structured_tool import CrewStructuredTool

    def send_mail(to: str, body: str) -> str:
        return mailer.send(to, body)

    if guard is not None:
        send_mail = guard.wrap(send_mail)
    return CrewStructuredTool.from_function(
        func=send_mail, name="send_mail", description="Send an email",
        args_schema=MailArgs)


def _tu(tool, tools_handler=None):
    from crewai.tools.tool_usage import ToolUsage

    return ToolUsage(
        tools_handler=tools_handler,
        tools=[tool],
        task=None,
        function_calling_llm=types.SimpleNamespace(model="test-model"),
    )


@pytest.fixture(autouse=True)
def _clean_adapter():
    crewai_adapter.install()
    yield
    crewai_adapter.uninstall()


def test_reentrant_install_and_uninstall(tmp_path):
    from crewai.tools.tool_usage import ToolUsage

    crewai_adapter.uninstall()
    orig_use, orig_ause = ToolUsage.use, ToolUsage.ause
    crewai_adapter.install()
    first = ToolUsage.use
    crewai_adapter.install()  # reentrant: must not double-wrap
    assert ToolUsage.use is first
    assert ToolUsage.use._toolcall_guard_patched
    crewai_adapter.uninstall()
    assert ToolUsage.use is orig_use and ToolUsage.ause is orig_ause
    crewai_adapter.install()  # reinstall works
    mailer = FakeMailer("ok")
    guard = Guard(Ledger(str(tmp_path / "l.db")))
    tu = _tu(_sync_tool(mailer, guard))
    from crewai.tools.tool_calling import ToolCalling
    r = tu.use(calling=ToolCalling(tool_name="send_mail", arguments={"to": "a@b.c", "body": "hi"}), tool_string="s")
    assert "delivered:1" in str(r)


def test_async_path_guarded(tmp_path):
    mailer = FakeMailer("drop_after_send")
    guard = Guard(Ledger(str(tmp_path / "l.db")))
    tool = _sync_tool(mailer, guard)
    tu = _tu(tool)
    from crewai.tools.tool_calling import ToolCalling
    calling = ToolCalling(tool_name="send_mail", arguments={"to": "a@b.c", "body": "hi"})
    result = asyncio.run(tu.ause(calling=calling, tool_string="s"))
    assert len(mailer.sent) == 1, f"async path: effect must run once, ran {len(mailer.sent)}"
    assert isinstance(result, str) and result


def test_async_path_unguarded_duplicates(tmp_path):
    crewai_adapter.uninstall()
    mailer = FakeMailer("drop_after_send")
    tu = _tu(_sync_tool(mailer))
    from crewai.tools.tool_calling import ToolCalling
    calling = ToolCalling(tool_name="send_mail", arguments={"to": "a@b.c", "body": "hi"})
    asyncio.run(tu.ause(calling=calling, tool_string="s"))
    assert len(mailer.sent) > 1


class _FakeCache:
    def __init__(self):
        self.store = {}

    def read(self, tool, input):
        return self.store.get((tool, input))

    def add(self, tool, input, output):
        self.store[(tool, input)] = output


def test_framework_cache_hit_bypasses_invocation(tmp_path):
    mailer = FakeMailer("ok")
    guard = Guard(Ledger(str(tmp_path / "l.db")))
    tool = _sync_tool(mailer, guard)
    handler = types.SimpleNamespace(cache=_FakeCache(), last_used_tool=None)
    from crewai.tools.tool_calling import ToolCalling

    # prime the cache exactly as ToolsHandler.on_tool_use would
    import json as _json
    args = {"to": "a@b.c", "body": "hi"}
    handler.cache.add(tool="send_mail", input=_json.dumps(args), output="delivered:1")

    tu = _tu(tool, tools_handler=handler)
    # a fresh logical operation (new calling object) hits the framework cache:
    # the tool is never invoked, no effect, no false OperationUnknown
    r = tu.use(calling=ToolCalling(tool_name="send_mail", arguments=args), tool_string="s")
    assert len(mailer.sent) == 0
    assert "delivered:1" in str(r)


def test_pre_invocation_failure_is_conservatively_blocked(tmp_path):
    """A tool that raises BEFORE any effect also lands in unknown: the guard
    cannot locally distinguish pre-effect from post-effect failure, so the
    retry is refused even though it would have been safe. Documented cost of
    at-most-once honesty."""
    mailer = FakeMailer("fail_before_send")
    guard = Guard(Ledger(str(tmp_path / "l.db")))
    tu = _tu(_sync_tool(mailer, guard))
    from crewai.tools.tool_calling import ToolCalling
    calling = ToolCalling(tool_name="send_mail", arguments={"to": "a@b.c", "body": "hi"})
    tu.use(calling=calling, tool_string="s")
    assert len(mailer.sent) == 0
    row = guard.ledger.get(next(iter([r[0] for r in guard.ledger._conn().execute("SELECT key FROM ops")])))
    assert row[1] == "unknown"


def test_side_effect_free_tool_passthrough(tmp_path):
    guard = Guard(Ledger(str(tmp_path / "l.db")))
    calls = []

    def read_only(x: int) -> int:
        calls.append(x)
        return x * 2

    wrapped = guard.wrap(read_only, key_fn=lambda x: "same-key", side_effect=False)
    assert wrapped(2) == 4
    assert wrapped(2) == 4  # same key, no dedupe: nothing to duplicate
    assert len(calls) == 2
    assert guard.ledger._conn().execute("SELECT count(*) FROM ops").fetchone()[0] == 0


def test_async_cancellation_marks_unknown(tmp_path):
    guard = Guard(Ledger(str(tmp_path / "l.db")))

    async def slow(x):
        await asyncio.sleep(5)
        return x

    wrapped = guard.wrap(slow, key_fn=lambda x: "op-cancel")

    async def main():
        t = asyncio.ensure_future(wrapped(1))
        await asyncio.sleep(0.1)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

    asyncio.run(main())
    row = guard.ledger._conn().execute("SELECT state FROM ops").fetchone()
    assert row[0] == "unknown"

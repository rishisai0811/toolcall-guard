"""LangGraph qualification tests (langgraph 1.2.24).

Reproduces two real unmet duplicate-effect paths and shows the adapter's
wrap_tool_call hook blocks them with stable identity. Local fakes only.
"""
import types

import pytest
from typing import Annotated
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from toolcall_guard import Ledger
from toolcall_guard.adapters.langgraph import make_hook


class S(TypedDict):
    messages: Annotated[list, add_messages]


def _graph(sent, hook=None, retry=None, replan=False):
    @tool
    def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    @tool
    def flaky_lookup(q: str) -> str:
        """Look something up."""
        raise ConnectionError("upstream lost")

    calls = {"n": 0}

    def model(state: S):
        # deterministic fake LLM: same tool_call ids each time
        return {"messages": [AIMessage(content="", tool_calls=[
            {"name": "send_email", "args": {"to": "a@b.c"},
             "id": "call_A2" if (replan and calls["n"] > 1) else "call_A", "type": "tool_call"},
            {"name": "flaky_lookup", "args": {"q": "x"}, "id": "call_B", "type": "tool_call"},
        ])]}

    def counting_model(state: S):
        calls["n"] += 1
        return model(state)

    tn_kwargs = dict(handle_tool_errors=False)
    if hook is not None:
        tn_kwargs["wrap_tool_call"] = hook
    node_kwargs = {}
    if retry is not None:
        node_kwargs["retry_policy"] = retry
    g = StateGraph(S)
    g.add_node("model", counting_model)
    g.add_node("tools", ToolNode([send_email, flaky_lookup], **tn_kwargs), **node_kwargs)
    g.add_edge(START, "model")
    g.add_edge("model", "tools")
    g.add_edge("tools", END)
    return g.compile(checkpointer=InMemorySaver())


def _run_with_resume(app):
    cfg = {"configurable": {"thread_id": "t"}}
    for payload in ({"messages": []}, None):
        try:
            app.invoke(payload, cfg)
        except ConnectionError:
            pass


def test_repro_resume_after_tool_error_duplicates_effect():
    """Unguarded baseline on 1.2.24: issue #9185 shape. Effect lands twice."""
    sent = []
    _run_with_resume(_graph(sent))
    assert len(sent) == 2, f"expected duplicated effect, got {len(sent)}"


def test_guarded_resume_replays_without_duplicate(tmp_path):
    sent = []
    hook = make_hook(Ledger(str(tmp_path / "l.db")))
    _run_with_resume(_graph(sent, hook=hook))
    assert sent == ["a@b.c"]


def test_retry_policy_path_duplicates_unguarded():
    """RetryPolicy re-runs the whole node after a retryable error (no crash)."""
    from langgraph.types import RetryPolicy
    sent = []
    app = _graph(sent, retry=RetryPolicy(max_attempts=2))
    try:
        app.invoke({"messages": []}, {"configurable": {"thread_id": "t"}})
    except ConnectionError:
        pass
    assert len(sent) == 2, f"expected duplicated effect, got {len(sent)}"


def test_retry_policy_guarded(tmp_path):
    from langgraph.types import RetryPolicy
    sent = []
    hook = make_hook(Ledger(str(tmp_path / "l.db")))
    app = _graph(sent, hook=hook, retry=RetryPolicy(max_attempts=2))
    try:
        app.invoke({"messages": []}, {"configurable": {"thread_id": "t"}})
    except ConnectionError:
        pass
    assert sent == ["a@b.c"]


def _loop_graph(sent, hook=None):
    """Agent loop: model -> tools -> model ... The model re-plans send_email
    with a NEW tool_call id after flaky_lookup errors (handle_tool_errors
    default converts the error to a ToolMessage)."""
    @tool
    def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    @tool
    def flaky_lookup(q: str) -> str:
        """Look something up."""
        raise ConnectionError("upstream lost")

    calls = {"n": 0}

    def model(state: S):
        n = calls["n"]; calls["n"] += 1
        if n == 0:
            return {"messages": [AIMessage(content="", tool_calls=[
                {"name": "send_email", "args": {"to": "a@b.c"}, "id": "call_A", "type": "tool_call"},
                {"name": "flaky_lookup", "args": {"q": "x"}, "id": "call_B", "type": "tool_call"},
            ])]}
        if n == 1:
            # re-plan after the error: same logical send, NEW tool_call id
            return {"messages": [AIMessage(content="", tool_calls=[
                {"name": "send_email", "args": {"to": "a@b.c"}, "id": "call_A2", "type": "tool_call"},
            ])]}
        return {"messages": [AIMessage(content="done")]}

    def route(state: S):
        return "tools" if state["messages"][-1].tool_calls else END

    tn_kwargs = {"handle_tool_errors": True}  # convert errors to ToolMessages
    if hook is not None:
        tn_kwargs["wrap_tool_call"] = hook
    g = StateGraph(S)
    g.add_node("model", model)
    g.add_node("tools", ToolNode([send_email, flaky_lookup], **tn_kwargs))
    g.add_edge(START, "model")
    g.add_conditional_edges("model", route, {"tools": "tools", END: END})
    g.add_edge("tools", "model")
    return g.compile(checkpointer=InMemorySaver())


def test_replan_new_tool_call_id_default_key_misses(tmp_path):
    """Documented limit: model re-plans the same call with a NEW tool_call id.
    Default id-keyed hook cannot see it is the same logical operation."""
    sent = []
    hook = make_hook(Ledger(str(tmp_path / "l.db")))
    _loop_graph(sent, hook=hook).invoke({"messages": []}, {"configurable": {"thread_id": "t"}})
    assert len(sent) == 2, "new tool_call id = new operation under default key"


def test_replan_caught_by_caller_supplied_key(tmp_path):
    """key_fn with a durable business key blocks the re-planned duplicate."""
    sent = []
    hook = make_hook(Ledger(str(tmp_path / "l.db")),
                     key_fn=lambda c: f"{c['name']}:{c['args'].get('to', '')}")
    _loop_graph(sent, hook=hook).invoke({"messages": []}, {"configurable": {"thread_id": "t"}})
    assert sent == ["a@b.c"]


def test_cross_process_restart_stable_id(tmp_path):
    """Faithful restart model: shared checkpointer, NEW app instance and NEW
    hook/Ledger handle (new owner), resume the same thread. The turn identity
    (checkpointed AIMessage id) is stable, so the duplicate stays blocked
    across the process boundary."""
    sent = []
    db = str(tmp_path / "l.db")
    cm = InMemorySaver()

    def _model_node():
        def model(state: S):
            return {"messages": [AIMessage(content="", tool_calls=[
                {"name": "send_email", "args": {"to": "a@b.c"}, "id": "call_A", "type": "tool_call"},
                {"name": "flaky_lookup", "args": {"q": "x"}, "id": "call_B", "type": "tool_call"},
            ])]}
        return model

    @tool
    def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    @tool
    def flaky_lookup(q: str) -> str:
        """Look something up."""
        raise ConnectionError("upstream lost")

    def build_app(hook):
        g = StateGraph(S)
        g.add_node("model", _model_node())
        g.add_node("tools", ToolNode([send_email, flaky_lookup],
                                     handle_tool_errors=False, wrap_tool_call=hook))
        g.add_edge(START, "model")
        g.add_edge("model", "tools")
        g.add_edge("tools", END)
        return g.compile(checkpointer=cm)

    cfg = {"configurable": {"thread_id": "t"}}
    try:
        build_app(make_hook(Ledger(db))).invoke({"messages": []}, cfg)
    except ConnectionError:
        pass
    assert sent == ["a@b.c"]
    # 'restart': new compiled app, new hook, new Ledger handle/owner; resume
    try:
        build_app(make_hook(Ledger(db))).invoke(None, cfg)
    except ConnectionError:
        pass
    assert sent == ["a@b.c"], "restart resume must not duplicate the effect"


def test_namespace_isolation_same_id_different_threads(tmp_path):
    """A reused tool_call id in an UNRELATED run must not be suppressed."""
    db = str(tmp_path / "l.db")
    sent = []
    hook = make_hook(Ledger(db))
    for thread in ("thread-1", "thread-2"):
        app = _graph(sent, hook=hook)
        _run_with_resume(app)  # each thread duplicates internally if unguarded
        # rename thread: rebuild config per thread
    # the shared _run_with_resume uses thread 't'; do explicit per-thread runs:
    sent2 = []
    for thread in ("A", "B"):
        app = _graph(sent2, hook=hook)
        cfg = {"configurable": {"thread_id": thread}}
        try:
            app.invoke({"messages": []}, cfg)
        except ConnectionError:
            pass
    # one legitimate effect per unrelated thread, same tool_call id 'call_A'
    assert sent2 == ["a@b.c", "a@b.c"]


def test_replay_preserves_message_fields(tmp_path):
    """Replayed ToolMessage keeps content, artifact, name, tool_call_id."""
    from langchain_core.messages import ToolMessage

    db = str(tmp_path / "l.db")
    ledger = Ledger(db)
    hook = make_hook(ledger)

    class FakeRuntime:
        config = {"configurable": {"thread_id": "t"}}

    class Req:
        tool_call = {"name": "send_email", "args": {"to": "a@b.c"}, "id": "call_X"}
        runtime = FakeRuntime()
        state = {"messages": [types.SimpleNamespace(id="turn-1")]}

    calls = {"n": 0}

    def execute(req):
        calls["n"] += 1
        return ToolMessage(content="delivered-1", artifact={"msg_id": "m-42"},
                           name="send_email", tool_call_id="call_X")

    first = hook(Req(), execute)
    second = hook(Req(), execute)  # duplicate: replay, no execution
    assert calls["n"] == 1
    assert second.content == "delivered-1"
    assert second.artifact == {"msg_id": "m-42"}
    assert second.tool_call_id == "call_X"
    assert second.name == "send_email"
    assert second.status == "success"
    assert first.content == second.content


def test_same_args_different_operation_ids_both_execute(tmp_path):
    """Intentional repeated call, same args, different op ids = two effects."""
    db = str(tmp_path / "l.db")
    sent = []

    @tool
    def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    def model(state: S):
        return {"messages": [AIMessage(content="", tool_calls=[
            {"name": "send_email", "args": {"to": "a@b.c"}, "id": "op-1", "type": "tool_call"},
            {"name": "send_email", "args": {"to": "a@b.c"}, "id": "op-2", "type": "tool_call"},
        ])]}

    g = StateGraph(S)
    g.add_node("model", model)
    g.add_node("tools", ToolNode([send_email], wrap_tool_call=make_hook(Ledger(db))))
    g.add_edge(START, "model")
    g.add_edge("model", "tools")
    g.add_edge("tools", END)
    g.compile(checkpointer=InMemorySaver()).invoke(
        {"messages": []}, {"configurable": {"thread_id": "t"}})
    assert sent == ["a@b.c", "a@b.c"]


def test_async_resume_duplicate_blocked(tmp_path):
    """Async path: awrap hook blocks the resume duplicate."""
    import asyncio

    sent = []

    @tool
    async def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    @tool
    async def flaky_lookup(q: str) -> str:
        """Look something up."""
        raise ConnectionError("upstream lost")

    def model(state: S):
        return {"messages": [AIMessage(content="", tool_calls=[
            {"name": "send_email", "args": {"to": "a@b.c"}, "id": "call_A", "type": "tool_call"},
            {"name": "flaky_lookup", "args": {"q": "x"}, "id": "call_B", "type": "tool_call"},
        ])]}

    from toolcall_guard.adapters.langgraph import make_ahook
    g = StateGraph(S)
    g.add_node("model", model)
    g.add_node("tools", ToolNode([send_email, flaky_lookup], handle_tool_errors=False,
                                 awrap_tool_call=make_ahook(Ledger(str(tmp_path / "l.db")))))
    g.add_edge(START, "model")
    g.add_edge("model", "tools")
    g.add_edge("tools", END)
    app = g.compile(checkpointer=InMemorySaver())

    async def main():
        cfg = {"configurable": {"thread_id": "t"}}
        for payload in ({"messages": []}, None):
            try:
                await app.ainvoke(payload, cfg)
            except ConnectionError:
                pass

    asyncio.run(main())
    assert sent == ["a@b.c"]


def test_async_cancellation_marks_unknown_and_blocks_retry(tmp_path):
    """CancelledError mid-tool -> abandon -> unknown; a later attempt at the
    same operation is blocked (conservative: effect may have landed)."""
    import asyncio

    sent = []

    @tool
    async def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)  # effect lands, then the call is cancelled
        await asyncio.sleep(30)
        return "sent"

    def model(state: S):
        return {"messages": [AIMessage(content="", id="turn-cancel-1", tool_calls=[
            {"name": "send_email", "args": {"to": "a@b.c"}, "id": "call_A", "type": "tool_call"},
        ])]}

    db = str(tmp_path / "l.db")
    from toolcall_guard.adapters.langgraph import make_ahook
    ledger = Ledger(db)

    def build():
        g = StateGraph(S)
        g.add_node("model", model)
        g.add_node("tools", ToolNode([send_email], handle_tool_errors=False,
                                     awrap_tool_call=make_ahook(ledger)))
        g.add_edge(START, "model")
        g.add_edge("model", "tools")
        g.add_edge("tools", END)
        return g.compile(checkpointer=InMemorySaver())

    async def main():
        cfg = {"configurable": {"thread_id": "t"}}
        task = asyncio.ensure_future(build().ainvoke({"messages": []}, cfg))
        await asyncio.sleep(0.3)  # let the effect land
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(main())
    assert sent == ["a@b.c"]
    rows = ledger._conn().execute("SELECT state, active FROM ops").fetchall()
    assert len(rows) == 1 and rows[0][0] == "unknown" and rows[0][1] == 0, rows

    # a retry of the same operation (same thread, same turn message id, same
    # tool_call id - exactly what a resume presents) is blocked, not re-run
    from langchain_core.messages import ToolMessage
    from types import SimpleNamespace as SN

    class FakeRuntime:
        config = {"configurable": {"thread_id": "t"}}

    class Req:
        tool_call = {"name": "send_email", "args": {"to": "a@b.c"}, "id": "call_A"}
        runtime = FakeRuntime()
        state = {"messages": [SN(id="turn-cancel-1")]}

    from toolcall_guard.adapters.langgraph import make_ahook as mk
    hook = mk(ledger)

    async def retry():
        return await hook(Req(), lambda r: None)  # execute must not run

    out = asyncio.run(retry())
    assert isinstance(out, ToolMessage) and out.status == "error"
    assert sent == ["a@b.c"]

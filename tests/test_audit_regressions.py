"""Regressions from the independent release audit (2026-11-27).

Each test reproduces an auditor probe that failed against 0.1.0 RC1.
"""
import tempfile
from types import SimpleNamespace as S

import pytest

from toolcall_guard import Guard, Ledger
from toolcall_guard.guard import OperationUnknown, MissingOperationKey
from toolcall_guard.adapters.langgraph import make_hook


def _d():
    return tempfile.mkdtemp()


def test_nonjson_result_marks_unknown_not_active_forever():
    """Audit blocker 2 (Guard): effect ran, result not JSON-serializable.
    Must become unknown; the next call raises OperationUnknown, never
    ConcurrentOperation-forever."""
    g = Guard(Ledger(_d() + "/l.db"))
    n = {"a": 0}

    def eff(x):
        n["a"] += 1
        return {"t": (1, 2), "o": object()}

    w = g.wrap(eff, key_fn=lambda x: x)
    with pytest.raises(OperationUnknown):
        w("bad")  # effect ran once, result unrecordable -> unknown
    with pytest.raises(OperationUnknown):
        w("bad")  # blocked honestly; effect NOT re-run
    assert n["a"] == 1
    row = g.ledger.get(f"{eff.__module__}.{eff.__qualname__}:bad")
    assert row[1] == "unknown"
    assert row[3] == 0  # not active


def test_replay_json_roundtrip_contract():
    """Audit blocker 3: replay is the JSON-decoded value. A tuple replays as
    a list; this is the documented contract, locked here."""
    g = Guard(Ledger(_d() + "/l.db"))
    w = g.wrap(lambda x: (1, 2), key_fn=lambda x: x)
    assert w("ok") == (1, 2)
    assert w("ok") == [1, 2]  # replay: JSON round trip, documented


def test_same_keyfn_different_functions_do_not_collide():
    """Guard keys include the function qualname: two different tools with the
    same key_fn value are independent operations."""
    g = Guard(Ledger(_d() + "/l.db"))
    calls = []

    def tool_a(x):
        calls.append("a")
        return "A"

    def tool_b(x):
        calls.append("b")
        return "B"

    w1 = g.wrap(tool_a, key_fn=lambda x: x)
    w2 = g.wrap(tool_b, key_fn=lambda x: x)
    assert w1("ok") == "A" and w2("ok") == "B"
    assert calls == ["a", "b"]


def _req(name, key_args, cfg, state=None):
    return S(tool_call={"name": name, "id": "c_" + name, "args": key_args},
             runtime=S(config=cfg), state=state or {"messages": [S(id="turn-1")]})


def test_cross_tool_business_key_collision_blocked():
    """Audit blocker 1: two different tools sharing a key_fn business key in
    one thread must BOTH execute - no silent false replay across tools."""
    from langchain_core.messages import ToolMessage
    h = make_hook(Ledger(_d() + "/m.db"), key_fn=lambda c: c["args"]["order"])
    cnt = []

    def mk(name):
        req = _req(name, {"order": "42"}, {"configurable": {"thread_id": "T"}})

        def ex(r):
            cnt.append(name)
            return ToolMessage(content="did " + name, name=name,
                               tool_call_id=r.tool_call["id"])
        return h(req, ex)

    assert mk("charge").content == "did charge"
    assert mk("email").content == "did email"
    assert cnt == ["charge", "email"]


def test_missing_run_identity_fails_closed():
    """Audit finding: no thread_id/run_id -> MissingOperationKey, never a
    silent shared 'default' namespace."""
    h = make_hook(Ledger(_d() + "/n.db"))
    with pytest.raises(MissingOperationKey):
        h(_req("pay", {}, {}), lambda r: None)
    # explicit namespace_fn is the supported escape hatch
    h2 = make_hook(Ledger(_d() + "/n2.db"), namespace_fn=lambda req: "manual")
    cnt = []
    out = h2(_req("pay", {}, {}),
             lambda r: (cnt.append(1), __import__("langchain_core.messages", fromlist=["ToolMessage"]).ToolMessage(content="ok", name="pay", tool_call_id="c_pay"))[1])
    assert cnt == [1] and out.content == "ok"


def test_nonserializable_artifact_marks_unknown():
    """Audit blocker 2 (LangGraph): non-serializable artifact -> error
    ToolMessage, operation unknown (not active), effect ran exactly once."""
    from langchain_core.messages import ToolMessage
    db = _d() + "/l.db"
    ledger = Ledger(db)
    h = make_hook(ledger)
    cnt = []
    req = S(tool_call={"name": "p", "id": "x1", "args": {}},
            runtime=S(config={"configurable": {"thread_id": "T"}}),
            state={"messages": [S(id="turn-1")]})

    def ex(r):
        cnt.append(1)
        return ToolMessage(content="ok", artifact=object(), name="p", tool_call_id="x1")

    out = h(req, ex)
    assert out.status == "error"
    assert cnt == [1]
    rows = ledger._conn().execute("SELECT state, active FROM ops").fetchall()
    assert len(rows) == 1
    row = (None, rows[0][0], None, rows[0][1])
    assert row[1] == "unknown" and row[3] == 0
    out2 = h(req, ex)  # blocked, not re-executed
    assert out2.status == "error" and cnt == [1]


def test_replay_restores_full_message_fields():
    """Audit blocker 3 (LangGraph): replay restores additional_kwargs,
    response_metadata and id as well as content/artifact/name/tool_call_id."""
    from langchain_core.messages import ToolMessage
    h = make_hook(Ledger(_d() + "/l.db"))
    req = _req("send", {}, {"configurable": {"thread_id": "T"}})
    original = ToolMessage(content="ok", artifact={"a": 1},
                           additional_kwargs={"raw": {"x": 1}},
                           response_metadata={"latency": 5},
                           id="msg-1", name="send", tool_call_id="c_send")
    cnt = []
    h(req, lambda r: (cnt.append(1), original)[1])
    replayed = h(req, lambda r: (_ for _ in ()).throw(AssertionError("must not execute")))
    assert cnt == [1]
    for f in ("content", "artifact", "additional_kwargs", "response_metadata", "id", "name", "tool_call_id", "status"):
        assert getattr(replayed, f) == getattr(original, f), f


def test_turn_scoped_id_reuse_not_suppressed(tmp_path):
    """Same thread, later turn, provider reuses the tool_call id: the new
    turn's call must execute (turn discriminator)."""
    from typing import Annotated
    from typing_extensions import TypedDict
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode
    from langgraph.checkpoint.memory import InMemorySaver
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool

    class St(TypedDict):
        messages: Annotated[list, add_messages]

    sent = []

    @tool
    def ping(x: str) -> str:
        """Ping."""
        sent.append(x)
        return "pong"

    calls = {"n": 0}

    def model(state: St):
        calls["n"] += 1
        if calls["n"] <= 2:  # two turns, SAME tool_call id each time
            return {"messages": [AIMessage(content="", tool_calls=[
                {"name": "ping", "args": {"x": "hi"}, "id": "call_0", "type": "tool_call"}])]}
        return {"messages": [AIMessage(content="done")]}

    def route(state: St):
        return "tools" if state["messages"][-1].tool_calls else END

    g = StateGraph(St)
    g.add_node("model", model)
    g.add_node("tools", ToolNode([ping], wrap_tool_call=make_hook(Ledger(str(tmp_path / "l.db")))))
    g.add_edge(START, "model")
    g.add_conditional_edges("model", route, {"tools": "tools", END: END})
    g.add_edge("tools", "model")
    g.compile(checkpointer=InMemorySaver()).invoke(
        {"messages": []}, {"configurable": {"thread_id": "t"}})
    assert sent == ["hi", "hi"], "later-turn id reuse must not be suppressed"

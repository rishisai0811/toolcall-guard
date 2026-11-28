"""Qualification: LangGraph 1.2.24 resume-after-tool-error duplicates effects.

Graph: model node -> AIMessage with two tool calls -> ToolNode.
Tool A applies a fake effect (append) and succeeds. Tool B raises an
unhandled error (handle_tool_errors=False), so the NODE fails after A's
effect already landed. Checkpoint holds pre-node state, so resuming
re-executes BOTH calls: A's effect lands twice (langgraph issue #9185).

Then the same graph with ToolNode(wrap_tool_call=<guard hook>) keyed on the
stable tool_call id: A's re-execution is blocked.

Local in-memory fake only; no network.
"""
import sys, tempfile
from typing import Annotated
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage
from langchain_core.tools import tool


class S(TypedDict):
    messages: Annotated[list, add_messages]


def make_graph(guard_hook=None):
    SENT = []

    @tool
    def send_email(to: str) -> str:
        """Send an email."""
        SENT.append(to)  # the effect
        return "sent"

    @tool
    def flaky_lookup(q: str) -> str:
        """Look something up."""
        raise ConnectionError("upstream lost")

    def model(state: S):
        return {"messages": [AIMessage(content="", tool_calls=[
            {"name": "send_email", "args": {"to": "a@b.c"}, "id": "call_A", "type": "tool_call"},
            {"name": "flaky_lookup", "args": {"q": "x"}, "id": "call_B", "type": "tool_call"},
        ])]}

    tn_kwargs = dict(handle_tool_errors=False)
    if guard_hook is not None:
        tn_kwargs["wrap_tool_call"] = guard_hook
    g = StateGraph(S)
    g.add_node("model", model)
    g.add_node("tools", ToolNode([send_email, flaky_lookup], **tn_kwargs))
    g.add_edge(START, "model")
    g.add_edge("model", "tools")
    g.add_edge("tools", END)
    return g.compile(checkpointer=InMemorySaver()), SENT


def run(guard_hook=None):
    app, SENT = make_graph(guard_hook)
    cfg = {"configurable": {"thread_id": "t1"}}
    try:
        app.invoke({"messages": []}, cfg)
    except ConnectionError:
        pass  # node failed AFTER A's effect landed
    try:
        app.invoke(None, cfg)  # resume from checkpoint
    except ConnectionError:
        pass
    return len(SENT)


if __name__ == "__main__":
    import langgraph
    print(f"langgraph {langgraph.__version__ if hasattr(langgraph,'__version__') else '1.2.24'}")
    n = run(None)
    print(f"unguarded resume: send_email effect executed {n}x (tool_call id stable: 'call_A')")

    ledger = tempfile.mktemp(suffix=".db")
    from toolcall_guard import Guard, Ledger
    from toolcall_guard.guard import OperationUnknown
    from langchain_core.messages import ToolMessage
    guard = Guard(Ledger(ledger))

    def hook(request, execute):
        call = request.tool_call
        key = f"lc:{call['id']}"
        state = guard.ledger.begin(key, guard.owner)
        if state == "succeeded":
            # idempotent replay: return the recorded result, no re-execution
            return ToolMessage(content=str(guard.ledger.result(key)),
                               name=call["name"], tool_call_id=call["id"])
        if state != "fresh":
            return ToolMessage(content="operation state unknown/in-flight; blocked by toolcall_guard",
                               name=call["name"], tool_call_id=call["id"], status="error")
        try:
            result = execute(request)
            guard.ledger.succeed(key, guard.owner, "ok")
            return result
        except Exception as e:
            guard.ledger.abandon(key, guard.owner, repr(e))
            raise

    n2 = run(hook)
    print(f"guarded resume:   send_email effect executed {n2}x")
    assert n == 2 and n2 == 1, f"unexpected: unguarded={n} guarded={n2}"
    print("OK: unmet behavior reproduced; guard with stable tool_call id blocks the duplicate")

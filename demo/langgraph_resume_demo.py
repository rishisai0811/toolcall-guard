"""Reproducible fake-effects demo: LangGraph 1.2.24 resume-after-tool-error
duplicates a side effect; the wrap_tool_call guard hook blocks it and replays
the recorded result. Local in-memory fake only - no network.

    PYTHONPATH=. python demo/langgraph_resume_demo.py
"""
import os, sys, tempfile
from typing import Annotated
from typing_extensions import TypedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage
from langchain_core.tools import tool


class S(TypedDict):
    messages: Annotated[list, add_messages]


def make_graph(sent, hook=None):
    @tool
    def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)  # the effect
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

    kw = dict(handle_tool_errors=False)
    if hook is not None:
        kw["wrap_tool_call"] = hook
    g = StateGraph(S)
    g.add_node("model", model)
    g.add_node("tools", ToolNode([send_email, flaky_lookup], **kw))
    g.add_edge(START, "model")
    g.add_edge("model", "tools")
    g.add_edge("tools", END)
    return g.compile(checkpointer=InMemorySaver())


def run(hook=None):
    sent = []
    app = make_graph(sent, hook)
    cfg = {"configurable": {"thread_id": "t1"}}
    for payload in ({"messages": []}, None):  # initial run, then resume
        try:
            app.invoke(payload, cfg)
        except ConnectionError:
            pass  # node failed AFTER send_email's effect landed
    return len(sent)


if __name__ == "__main__":
    from importlib.metadata import version
    print(f"langgraph {version('langgraph')}")
    n = run(None)
    print(f"unguarded resume: fake 'sent' folder has {n} emails (node re-ran after tool error)")
    from toolcall_guard import Ledger
    from toolcall_guard.adapters.langgraph import make_hook
    n2 = run(make_hook(Ledger(os.path.join(tempfile.mkdtemp(), "demo.db"))))
    print(f"guarded resume:   fake 'sent' folder has {n2} email (duplicate blocked, result replayed)")
    assert n == 2 and n2 == 1, "demo invariant broken"
    print("OK")

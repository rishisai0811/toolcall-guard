"""langchain.agents.create_agent compatibility (langchain 1.4.10).

Deterministic fake model; no LLM calls. Verifies the middleware seam works
and that a resume-after-tool-error does not duplicate the effect.
"""
import pytest

langchain = pytest.importorskip("langchain")

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool


class ScriptedModel(BaseChatModel):
    """Deterministic script: returns the queued AIMessages in order."""

    script: list

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self  # scripted model ignores tool schemas

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self.script.pop(0)
        return ChatResult(generations=[ChatGeneration(message=msg)])

from toolcall_guard import Ledger
from toolcall_guard.adapters.langchain_agent import make_middleware


def _agent(sent, ledger, cm):
    @tool
    def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    @tool
    def flaky_lookup(q: str) -> str:
        """Look something up."""
        raise ConnectionError("upstream lost")

    model = ScriptedModel(script=[
        AIMessage(content="", tool_calls=[
            {"name": "send_email", "args": {"to": "a@b.c"}, "id": "call_A", "type": "tool_call"},
            {"name": "flaky_lookup", "args": {"q": "x"}, "id": "call_B", "type": "tool_call"},
        ]),
        AIMessage(content="done"),
    ])
    return create_agent(model=model, tools=[send_email, flaky_lookup],
                        middleware=[make_middleware(ledger)], checkpointer=cm)


def test_create_agent_tools_execute_with_middleware(tmp_path):
    sent = []
    cm = InMemorySaver()
    agent = _agent(sent, Ledger(str(tmp_path / "l.db")), cm)
    cfg = {"configurable": {"thread_id": "t"}}
    try:
        agent.invoke({"messages": []}, cfg)
    except ConnectionError:
        pass
    assert sent == ["a@b.c"]
    # resume: the node re-runs; the effect must not duplicate
    try:
        agent.invoke(None, cfg)
    except ConnectionError:
        pass
    assert sent == ["a@b.c"], f"resume duplicated the effect: {sent}"


def test_create_agent_without_checkpointer(tmp_path):
    """No checkpointer: there is no durable run identity in the config (only
    private pregel internals), so the hook requires an explicit thread_id.
    Without one it raises BEFORE any effect; with distinct thread_ids two
    invokes are independent operations and both execute."""
    from toolcall_guard.guard import MissingOperationKey
    sent = []
    agent = _agent(sent, Ledger(str(tmp_path / "l.db")), None)
    with pytest.raises(MissingOperationKey):
        agent.invoke({"messages": []})
    assert sent == []  # fail closed before any effect

    sent2 = []
    for thread in ("t1", "t2"):
        a = _agent(sent2, Ledger(str(tmp_path / "l2.db")), None)
        try:
            a.invoke({"messages": []}, {"configurable": {"thread_id": thread}})
        except ConnectionError:
            pass  # flaky_lookup raising is orthogonal to the identity check
    assert sent2 == ["a@b.c", "a@b.c"]

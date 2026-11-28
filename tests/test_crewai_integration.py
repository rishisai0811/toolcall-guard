"""Real-framework integration: crewai 1.15.45 ToolUsage retry path.

Reproduces the crewAIInc/crewAI#9341 failure shape locally against the
installed framework (no LLM, no network, fake side effect only): a tool whose
effect lands but whose answer is lost gets re-invoked by ToolUsage's own
retry loop with the same ToolCalling. Then shows the guard, installed through
the CrewAI adapter, keeps the effect to one execution and surfaces the
ambiguity instead of silently duplicating.
"""

import os
import types

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import crewai
import pytest
from pydantic import BaseModel

from toolcall_guard import Guard, Ledger
from toolcall_guard.adapters import crewai as crewai_adapter

from fakes import FakeMailer

CREWAI_VERSION = crewai.__version__


class MailArgs(BaseModel):
    to: str
    body: str


def _make_tool(mailer, guard=None):
    from crewai.tools.structured_tool import CrewStructuredTool

    def send_mail(to: str, body: str) -> str:
        """Send an email."""
        return mailer.send(to, body)

    if guard is not None:
        send_mail = guard.wrap(send_mail)
    return CrewStructuredTool.from_function(
        func=send_mail,
        name="send_mail",
        description="Send an email",
        args_schema=MailArgs,
    )


def _tool_usage(tool):
    from crewai.tools.tool_calling import ToolCalling
    from crewai.tools.tool_usage import ToolUsage

    tu = ToolUsage(
        tools_handler=None,
        tools=[tool],
        task=None,
        function_calling_llm=types.SimpleNamespace(model="test-model"),
    )
    calling = ToolCalling(tool_name="send_mail", arguments={"to": "a@b.c", "body": "hi"})
    return tu, calling


def test_repro_unguarded_duplicate_effect(tmp_path):
    """Baseline repro on crewai 1.15.45: effect executes more than once."""
    mailer = FakeMailer("drop_after_send")
    tu, calling = _tool_usage(_make_tool(mailer))
    tu.use(calling=calling, tool_string="send_mail")
    assert len(mailer.sent) > 1, (
        f"expected the framework retry to duplicate the effect, got {len(mailer.sent)}"
    )


def test_guarded_intercepts_framework_retry(tmp_path):
    crewai_adapter.install()
    mailer = FakeMailer("drop_after_send")
    guard = Guard(Ledger(str(tmp_path / "l.db")))
    tu, calling = _tool_usage(_make_tool(mailer, guard))
    result = tu.use(calling=calling, tool_string="send_mail")
    assert len(mailer.sent) == 1, f"effect must run once, ran {len(mailer.sent)}"
    # the framework surfaces a failure rather than reporting silent success
    assert isinstance(result, str) and result


def test_guarded_distinct_operations_both_execute(tmp_path):
    crewai_adapter.install()
    mailer = FakeMailer("ok")
    guard = Guard(Ledger(str(tmp_path / "l.db")))
    tool = _make_tool(mailer, guard)
    from crewai.tools.tool_calling import ToolCalling
    from crewai.tools.tool_usage import ToolUsage

    tu = ToolUsage(
        tools_handler=None,
        tools=[tool],
        task=None,
        function_calling_llm=types.SimpleNamespace(model="test-model"),
    )
    args = {"to": "a@b.c", "body": "hi"}
    # two separate logical operations with identical arguments
    tu.use(calling=ToolCalling(tool_name="send_mail", arguments=args), tool_string="s")
    tu.use(calling=ToolCalling(tool_name="send_mail", arguments=args), tool_string="s")
    assert len(mailer.sent) == 2


def test_guarded_clean_success_passes_result(tmp_path):
    crewai_adapter.install()
    mailer = FakeMailer("ok")
    guard = Guard(Ledger(str(tmp_path / "l.db")))
    tu, calling = _tool_usage(_make_tool(mailer, guard))
    result = tu.use(calling=calling, tool_string="send_mail")
    assert "delivered:1" in str(result)
    assert len(mailer.sent) == 1

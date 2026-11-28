"""Reproducible fake-effects demo: CrewAI 1.15.45 retry duplication,
unguarded vs guarded. Local in-memory fake only - no network, no real
email/payment. Mirrors tests/test_crewai_integration.py exactly.

    PYTHONPATH=. CREWAI_DISABLE_TELEMETRY=true OTEL_SDK_DISABLED=true \
        python demo/fake_effects_demo.py
"""
import os, sys, tempfile, types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import crewai
from pydantic import BaseModel
from crewai.tools.structured_tool import CrewStructuredTool
from crewai.tools.tool_calling import ToolCalling
from crewai.tools.tool_usage import ToolUsage

from fakes import FakeMailer


class MailArgs(BaseModel):
    to: str
    body: str


def run_once(guarded: bool, tmp: str) -> int:
    mailer = FakeMailer("drop_after_send")  # effect lands, then 'connection lost'

    def send_mail(to: str, body: str) -> str:
        """Send an email."""
        return mailer.send(to, body)

    uninstall = None
    if guarded:
        from toolcall_guard import Guard, Ledger
        from toolcall_guard.adapters import crewai as crewai_adapter
        crewai_adapter.install()
        uninstall = crewai_adapter.uninstall
        guard = Guard(Ledger(os.path.join(tmp, "demo.db")))
        send_mail = guard.wrap(send_mail)
    try:
        tool = CrewStructuredTool.from_function(
            func=send_mail, name="send_mail",
            description="Send an email", args_schema=MailArgs)
        tu = ToolUsage(tools_handler=None, tools=[tool], task=None,
                       function_calling_llm=types.SimpleNamespace(model="demo"))
        tu.use(calling=ToolCalling(tool_name="send_mail",
                                   arguments={"to": "a@b.c", "body": "hi"}),
               tool_string="send_mail")
    except Exception as e:
        print(f"  surfaced to caller: {type(e).__name__}: {e}")
    finally:
        if uninstall:
            uninstall()
    return len(mailer.sent)


if __name__ == "__main__":
    print(f"crewai {crewai.__version__}")
    n_plain = run_once(guarded=False, tmp=tempfile.mkdtemp())
    print(f"unguarded: fake 'sent' folder has {n_plain} emails for ONE logical call")
    n_guarded = run_once(guarded=True, tmp=tempfile.mkdtemp())
    print(f"guarded:   fake 'sent' folder has {n_guarded} email (retries intercepted)")
    assert n_plain > 1 and n_guarded == 1, "demo invariant broken"
    print("OK")

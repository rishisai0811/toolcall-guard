"""Process-boundary behavior: kill/restart, multi-process races, and the
identity limits across restarts. Effects are lines in local files only."""

import os
import signal
import subprocess
import sys
import time

import pytest

from toolcall_guard import Guard, Ledger, OperationUnknown
from toolcall_guard.adapters import crewai as crewai_adapter

PY = os.environ.get("TG_PYTHON", sys.executable)


def _run(args, **kw):
    return subprocess.run([PY, "tests/worker.py"] + args, capture_output=True,
                          text=True, cwd=os.getcwd(), **kw)


def test_sigkill_restart_probe_recovery(tmp_path):
    db = str(tmp_path / "l.db")
    effects = str(tmp_path / "effects.txt")
    # process A begins an operation and is hard-killed mid-flight
    p = subprocess.Popen([PY, "tests/worker.py", "begin_then_die", db, effects, "op-1"],
                         cwd=os.getcwd())
    p.wait()
    assert p.returncode == 42
    # process B: probe-based recovery must find A dead (pid not alive)
    r = _run(["recover_and_try", db, effects, "op-1"])
    assert "OperationUnknown" in r.stdout, r.stdout + r.stderr
    assert "recovered: ['__main__.main.<locals>.die_midflight:op-1']" in r.stdout
    # effect landed exactly once (before the kill), never re-executed
    assert open(effects).read().count("effect") == 1


def test_live_owner_not_recovered(tmp_path):
    """A concurrent LIVE process's intent must never be marked unknown."""
    db = str(tmp_path / "l.db")
    p = subprocess.Popen([PY, "tests/worker.py", "race", db, "/dev/null", "op-live"],
                         cwd=os.getcwd(), stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "fresh"  # child is alive, holding intent
    # another process probes: child is alive under the same boot_id
    l = Ledger(db)
    assert l.recover(probe=True) == []
    p.wait()


def test_multi_process_single_winner(tmp_path):
    db = str(tmp_path / "l.db")
    procs = [subprocess.Popen([PY, "tests/worker.py", "race", db, "/dev/null", "op-race"],
                              cwd=os.getcwd(), stdout=subprocess.PIPE, text=True)
             for _ in range(4)]
    outcomes = [p.stdout.readline().strip() for p in procs]
    for p in procs:
        p.wait()
    assert outcomes.count("fresh") == 1


def test_reconstructed_calling_after_restart_is_unprotected(tmp_path):
    """Demonstrated limit: a ToolCalling rebuilt after restart mints a fresh
    object-derived id, so the ledger cannot recognize the operation and the
    effect WOULD re-execute. Object identity protects in-process retries
    only. The fix where available: caller-supplied stable ids (next test)."""
    crewai_adapter.install()
    try:
        import types
        from crewai.tools.tool_calling import ToolCalling
        from crewai.tools.tool_usage import ToolUsage
        from pydantic import BaseModel
        from crewai.tools.structured_tool import CrewStructuredTool

        class A(BaseModel):
            x: int

        sent = []
        guard = Guard(Ledger(str(tmp_path / "l.db")))

        def act(x: int) -> str:
            sent.append(x)
            if len(sent) == 1:
                raise ConnectionError("dropped after effect")
            return "ok"

        tool = CrewStructuredTool.from_function(
            func=guard.wrap(act), name="act", description="a", args_schema=A)
        tu = ToolUsage(tools_handler=None, tools=[tool], task=None,
                       function_calling_llm=types.SimpleNamespace(model="m"))
        tu.use(calling=ToolCalling(tool_name="act", arguments={"x": 1}), tool_string="s")
        assert len(sent) == 1

        # simulate restart: fresh process-equivalent - new adapter registry
        crewai_adapter._registry.clear()
        tu2 = ToolUsage(tools_handler=None, tools=[tool], task=None,
                        function_calling_llm=types.SimpleNamespace(model="m"))
        tu2.use(calling=ToolCalling(tool_name="act", arguments={"x": 1}), tool_string="s")
        assert len(sent) == 2, "documented limit: reconstructed calling = new id = duplicate"
    finally:
        crewai_adapter.uninstall()


def test_explicit_stable_id_protects_across_restart(tmp_path):
    """Caller-supplied stable ids (install(key_fn=...)) survive reconstruction."""
    crewai_adapter.install(key_fn=lambda calling: f"task:{calling.tool_name}:{calling.arguments.get('x')}")
    try:
        import types
        from crewai.tools.tool_calling import ToolCalling
        from crewai.tools.tool_usage import ToolUsage
        from pydantic import BaseModel
        from crewai.tools.structured_tool import CrewStructuredTool

        class A(BaseModel):
            x: int

        sent = []
        guard = Guard(Ledger(str(tmp_path / "l.db")))

        def act(x: int) -> str:
            sent.append(x)
            if len(sent) == 1:
                raise ConnectionError("dropped after effect")
            return "ok"

        tool = CrewStructuredTool.from_function(
            func=guard.wrap(act), name="act", description="a", args_schema=A)

        def run_once():
            tu = ToolUsage(tools_handler=None, tools=[tool], task=None,
                           function_calling_llm=types.SimpleNamespace(model="m"))
            tu.use(calling=ToolCalling(tool_name="act", arguments={"x": 1}), tool_string="s")

        run_once()
        assert len(sent) == 1
        crewai_adapter._registry.clear()  # simulated restart
        run_once()
        assert len(sent) == 1, "stable id: reconstructed calling recognized, no duplicate"
        assert "unknown" in [r[0] for r in guard.ledger._conn().execute("SELECT state FROM ops")]
    finally:
        crewai_adapter.uninstall()

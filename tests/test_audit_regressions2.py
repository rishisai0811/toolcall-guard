"""Second-round audit regressions: explicit turn identity, pruning
resistance, namespace_fn turn protection, delimiter/kind-tag collisions."""
import tempfile
from types import SimpleNamespace as S

import pytest

from toolcall_guard import Ledger
from toolcall_guard.guard import MissingOperationKey
from toolcall_guard.adapters.langgraph import make_hook
from langchain_core.messages import ToolMessage


def _d():
    return tempfile.mkdtemp()


def _req(name, cid, args=None, thread="T", turn="m1", cfg=None):
    return S(tool_call={"name": name, "id": cid, "args": args or {}},
             runtime=S(config=cfg or {"configurable": {"thread_id": thread}}),
             state={"messages": [S(id=turn)]})


def _run(hook, req, cnt):
    return hook(req, lambda r: (cnt.append(1),
                                ToolMessage(content="ok", name=req.tool_call["name"],
                                            tool_call_id=req.tool_call["id"],
                                            additional_kwargs={"k": 1}))[1])


def test_resume_same_turn_replays():
    h = make_hook(Ledger(_d() + "/a.db"))
    c = []
    _run(h, _req("pay", "c0"), c)
    _run(h, _req("pay", "c0"), c)
    assert len(c) == 1


def test_pruned_history_same_count_new_turn_not_suppressed():
    """Pruning can keep the message COUNT identical; the turn identity is the
    message id, so a later turn with a reused tool_call id still executes."""
    h = make_hook(Ledger(_d() + "/a.db"))
    c = []
    _run(h, _req("pay", "c0", turn="msg-aaa"), c)
    _run(h, _req("pay", "c0", turn="msg-bbb"), c)
    assert len(c) == 2


def test_namespace_fn_keeps_turn_protection():
    h = make_hook(Ledger(_d() + "/b.db"), namespace_fn=lambda r: "N")
    c = []
    _run(h, _req("pay", "c0", turn="t1", cfg={}), c)
    _run(h, _req("pay", "c0", turn="t2", cfg={}), c)
    assert len(c) == 2
    _run(h, _req("pay", "c0", turn="t1", cfg={}), c)  # same turn: replay
    assert len(c) == 2


def test_key_fn_legit_repeat_across_turns_suppressed_by_design():
    """Business keys are turn-independent: a second email to the same
    recipient in a later turn IS suppressed. This is the documented
    contract; key_fn must encode the occurrence, not the entity."""
    h = make_hook(Ledger(_d() + "/c.db"), key_fn=lambda c: c["args"]["to"])
    c = []
    _run(h, _req("email", "a", {"to": "x"}, turn="m1"), c)
    _run(h, _req("email", "b", {"to": "x"}, turn="m9"), c)
    assert len(c) == 1  # intended; scoped examples in the module docstring


def test_delimiter_collisions():
    h = make_hook(Ledger(_d() + "/d.db"))
    c = []
    _run(h, _req("a", "b:c"), c)
    _run(h, _req("a:b", "c"), c)
    assert len(c) == 2
    _run(h, _req("pay", "i", thread="t", turn="m5"), c)
    _run(h, _req("pay", "i", thread="t#m5", turn="m7"), c)
    assert len(c) == 4


def test_key_fn_value_cannot_collide_with_call_id():
    c = []
    h = make_hook(Ledger(_d() + "/e.db"))
    _run(h, _req("pay", "x", turn="m1"), c)  # id 'x'
    hk = make_hook(Ledger(_d() + "/e.db"), key_fn=lambda c: c["args"].get("k"))
    _run(hk, _req("pay", "y", {"k": "x"}, turn="m1"), c)  # key_fn value 'x'
    assert len(c) == 2


def test_parallel_different_ids():
    h = make_hook(Ledger(_d() + "/f.db"))
    c = []
    _run(h, _req("pay", "p1"), c)
    _run(h, _req("pay", "p2"), c)
    assert len(c) == 2


def test_default_key_without_message_id_fails_closed():
    h = make_hook(Ledger(_d() + "/g.db"))
    req = S(tool_call={"name": "pay", "id": "c0", "args": {}},
            runtime=S(config={"configurable": {"thread_id": "T"}}),
            state={"messages": [object()]})  # no .id
    with pytest.raises(MissingOperationKey):
        h(req, lambda r: None)


def test_replay_fidelity():
    h = make_hook(Ledger(_d() + "/h.db"))
    r1 = _run(h, _req("pay", "z"), [])
    r2 = _run(h, _req("pay", "z"), [])
    assert r1 == r2 and r2.additional_kwargs == {"k": 1} and r2.id == r1.id

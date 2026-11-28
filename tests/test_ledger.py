import threading

from toolcall_guard.ledger import INTENT, SUCCEEDED, UNKNOWN, Ledger


def test_fresh_then_succeeded(tmp_path):
    l = Ledger(str(tmp_path / "l.db"))
    assert l.begin("k1", "ownerA") == "fresh"
    l.succeed("k1", "ownerA", {"ok": 1})
    assert l.begin("k1", "ownerA") == SUCCEEDED
    assert l.result("k1") == {"ok": 1}


def test_abandon_marks_unknown(tmp_path):
    l = Ledger(str(tmp_path / "l.db"))
    l.begin("k1", "ownerA")
    l.abandon("k1", "ownerA", "boom")
    assert l.begin("k1", "ownerA") == UNKNOWN


def test_recover_dead_owner_intents(tmp_path):
    l = Ledger(str(tmp_path / "l.db"))
    l.begin("crashed", "deadOwner")
    l.begin("alive", "liveOwner")
    recovered = l.recover({"liveOwner"})
    assert recovered == ["crashed"]
    assert l.get("crashed")[1] == UNKNOWN
    assert l.get("alive")[1] == INTENT


def test_restart_recovery_via_new_ledger(tmp_path):
    # process A starts an operation and dies before any outcome write
    Ledger(str(tmp_path / "l.db")).begin("op", "processA")
    # process B starts up: recovers, must see unknown, not re-execute
    l2 = Ledger(str(tmp_path / "l.db"))
    assert l2.recover({"processB"}) == ["op"]
    assert l2.begin("op", "processB") == UNKNOWN


def test_concurrent_begin_single_winner(tmp_path):
    l = Ledger(str(tmp_path / "l.db"))
    outcomes = []

    def race():
        outcomes.append(l.begin("k", "ownerA"))

    ts = [threading.Thread(target=race) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert outcomes.count("fresh") == 1


def test_probe_fails_closed_without_proc(tmp_path, monkeypatch):
    """No /proc (Windows/macOS): liveness is unprovable, so every owner counts
    as alive and probe recovery recovers nothing."""
    import toolcall_guard.ledger as L

    monkeypatch.setattr(L, "_boot_id", lambda: None)
    l = Ledger(str(tmp_path / "l.db"))
    l.begin("k", f"pid99999999@noboot:abc")
    assert L.owner_alive("pid99999999@noboot:abc") is True  # fail closed
    assert l.recover(probe=True) == []


def test_probe_dead_pid_same_boot_recovered(tmp_path, monkeypatch):
    import toolcall_guard.ledger as L

    monkeypatch.setattr(L, "_boot_id", lambda: "bootX")
    assert L.owner_alive("pid999999@bootX:z") is False  # valid range, not running
    assert L.owner_alive(f"pid{__import__('os').getpid()}@bootX:z") is True
    assert L.owner_alive("pid1@otherboot:z") is False  # different boot = gone
    assert L.owner_alive("garbage") is True  # unparseable: fail closed

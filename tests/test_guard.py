import pytest

from toolcall_guard import (
    ConcurrentOperation,
    Guard,
    Ledger,
    MissingOperationKey,
    OperationUnknown,
    current_operation_key,
)

from fakes import FakeMailer


@pytest.fixture
def guard(tmp_path):
    return Guard(Ledger(str(tmp_path / "l.db")))


def test_success_records_and_replays(guard):
    m = FakeMailer("ok")
    send = guard.wrap(m.send, key_fn=lambda to, body: "op-1")
    assert send("a@b.c", "hi") == "delivered:1"
    # retry of the same operation replays the recorded result, no new effect
    assert send("a@b.c", "hi") == "delivered:1"
    assert len(m.sent) == 1


def test_drop_after_send_blocks_retry(guard):
    m = FakeMailer("drop_after_send")
    send = guard.wrap(m.send, key_fn=lambda to, body: "op-1")
    with pytest.raises(ConnectionError):
        send("a@b.c", "hi")
    assert len(m.sent) == 1  # effect happened once
    with pytest.raises(OperationUnknown):
        send("a@b.c", "hi")  # retry refused: previous attempt may have sent
    assert len(m.sent) == 1


def test_legitimate_repeat_with_new_key_executes(guard):
    m = FakeMailer("ok")
    n = [0]

    def keyed(to, body):
        n[0] += 1
        return f"op-{n[0]}"

    send = guard.wrap(m.send, key_fn=keyed)
    send("a@b.c", "same body")
    send("a@b.c", "same body")  # same args, new operation: must execute
    assert len(m.sent) == 2


def test_missing_key_raises(guard):
    m = FakeMailer("ok")
    send = guard.wrap(m.send)
    with pytest.raises(MissingOperationKey):
        send("a@b.c", "hi")
    assert len(m.sent) == 0


def test_contextvar_key(guard):
    m = FakeMailer("ok")
    send = guard.wrap(m.send)
    token = current_operation_key.set("ctx-op")
    try:
        send("a@b.c", "hi")
        assert send("a@b.c", "hi") == "delivered:1"  # replay
    finally:
        current_operation_key.reset(token)
    assert len(m.sent) == 1


def test_concurrent_same_key_raises(tmp_path):
    import threading
    import time

    guard = Guard(Ledger(str(tmp_path / "l.db")))
    started = threading.Event()
    errors = []

    def slow(x):
        started.set()
        time.sleep(0.3)
        return x

    wrapped = guard.wrap(slow, key_fn=lambda x: "op-slow")
    t = threading.Thread(target=wrapped, args=(1,))
    t.start()
    started.wait(2)
    try:
        wrapped(1)
    except ConcurrentOperation as e:
        errors.append(e)
    t.join()
    assert len(errors) == 1

"""Controlled local fake services. No real email/payment/external effect is
ever touched: 'effect' means an in-memory append on a fake."""


class FakeMailer:
    """Simulates a remote send with three outcomes:
    - ok: effect applied, clean return
    - drop_after_send: effect applied, then connection error (the classic
      'email sent, answer lost' case)
    - fail_before_send: error before any effect
    """

    def __init__(self, mode="ok"):
        self.mode = mode
        self.sent = []  # the 'remote' side: one entry per actual effect

    def send(self, to: str, body: str) -> str:
        if self.mode == "fail_before_send":
            raise ConnectionError("connection refused before send")
        self.sent.append({"to": to, "body": body})  # the effect
        if self.mode == "drop_after_send":
            raise ConnectionError("connection dropped after send")
        return f"delivered:{len(self.sent)}"

# Reproducible fake-effects demo

Proves the demand (CrewAI 1.15.45 duplicates a side effect across its internal
retry loop) and that the guard intercepts it. Local in-memory fake mailer only;
no network and no real email/payment is ever touched.

```bash
PYTHONPATH=. CREWAI_DISABLE_TELEMETRY=true OTEL_SDK_DISABLED=true \
    python demo/fake_effects_demo.py
```

Expected output:

```
unguarded: fake 'sent' folder has 6 emails for ONE logical call
guarded:   fake 'sent' folder has 1 email (retries intercepted)
OK
```

The fake mailer applies the effect, then raises "connection dropped after
send" — the classic sent-but-unconfirmed case. CrewAI retries the same
ToolCalling object; unguarded it lands 6 effects. The guard mints one
operation id per calling object and the ledger blocks re-execution.

This demo shows the same-process case only. Across a process restart with a
reconstructed call, the default identity DOES NOT protect (see the top of the
root README) — use `install(key_fn=...)` with a stable caller id.

## LangGraph resume demo

```bash
PYTHONPATH=. python demo/langgraph_resume_demo.py
```

Expected: unguarded resume duplicates the fake send (2 emails), guarded
blocks the duplicate and replays the recorded result (1 email). The default
key is namespaced by thread_id, so unrelated runs are never suppressed.

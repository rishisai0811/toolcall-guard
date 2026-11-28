# toolcall_guard — what it does NOT protect (read first)

**Demonstrated failure, not theoretical:** with the default (object-derived)
operation identity, a process restart plus a reconstructed tool call **re-sends
the effect**. `tests/test_process.py (restart with reconstructed calling)`
proves it: the guarded effect executes, the process is SIGKILLed, a new process
rebuilds an equivalent `ToolCalling`, and the effect runs a **second** time.
The default identity is anchored to the in-process `ToolCalling` object; a new
object after a restart has no relation to the old intent.

**Protection across a restart exists ONLY when the caller supplies a stable
operation id** (e.g. a message/request id or a UUID you generate once and
persist): `install(key_fn=lambda calling: my_stable_id)`.
`test_explicit_stable_operation_id_protects_across_restart` shows the same
restart scenario blocked when a stable id is supplied.

Other hard boundaries:

- **No /proc (Windows, macOS): probe recovery is disabled.** Without a boot id
  a dead pid cannot be told apart from a reused one, so the ledger never
  auto-recovers intents on those platforms; they stay `intent` until the
  timeout path (which defaults to leaving them failed-closed unless you opt in).
- **Not exactly-once.** This is at-most-once-*attempt*. A crash between the
  remote effect landing and `succeeded()` being recorded leaves the operation
  `unknown` and raises `OperationUnknown` — you must reconcile out of band.
- **Exceptions before vs after the effect are indistinguishable** — both become
  `unknown` (conservative: may block a retry of an effect that never happened).
- **Multi-machine**: same-machine probing only; a second host always treats
  another host's owners as alive (fail closed).

## Supported / unsupported

| Scenario | Default identity | With stable caller id |
|---|---|---|
| CrewAI framework retry, same process (sync + async) | blocked (6 -> 1 effect) | blocked |
| Process kill + **same** ToolCalling object resumed | n/a (object is gone) | blocked |
| Process kill + reconstructed equivalent call | **RE-EXECUTES (demonstrated)** | blocked |
| Crash after remote effect, before ledger write | `unknown` -> `OperationUnknown` | `unknown` |
| `CancelledError` mid-call | `unknown`, re-raise | same |
| 4 processes racing one key | exactly 1 executes | same |
| Cache-hit path (no tool execution) | untouched | untouched |

LangGraph 1.2.24 (adapter: `ToolNode(wrap_tool_call=make_hook(...))`,
official middleware seam). Operation identity is explicit and
length-prefixed: run namespace (thread_id / run_id / your namespace_fn,
required - the hook raises `MissingOperationKey` rather than guessing),
turn identity (the framework-assigned id of the triggering AIMessage,
checkpoint-stable across resume and RetryPolicy retries, distinct across
turns even with pruned history or provider-reused tool_call ids; if the
message has no id the hook raises instead of inferring), tool name, and
finally the tool_call id or your key_fn value.

key_fn scoping (business identity is turn-independent on purpose): encode
the operation per OCCURRENCE - "charge:order-42:invoice-2026-11", not
"charge:order-42" (blocks a legitimate second invoice) and not
"email:customer-7" (only the first email to that customer ever runs). A
business key suppresses every later same-key call in the run namespace;
that is the contract.

| Scenario | Default tool_call id key | With caller-supplied key_fn |
|---|---|---|
| Resume after tool error re-runs node (issue #9185) | blocked, result replayed | blocked |
| Node RetryPolicy re-run (issue #8464 thread) | blocked, result replayed | blocked |
| Fresh-process restart + resume, same ledger | blocked (turn id is checkpoint-stable) | blocked |
| Later turn, provider reuses the same tool_call id | executes (new turn id) | n/a |
| Pruned/summarized history, id reuse | executes (turn id is not a count) | n/a |
| Hand-built state with no message id | raises MissingOperationKey (fail closed) | key_fn works |
| Model re-plans identical call (NEW tool_call id) | **MISSES (demonstrated)** | blocked |
| Two legitimately identical calls | both run | both run only if keys differ |

Demand evidence LangGraph: langgraph issues #9185, #8464, #7417 (all open;
PRs #8463/#8465 auto-closed unmerged; no idempotency in 1.2.24).

## What it is

Local guard that intercepts LLM-framework tool execution so automatic retries
inside the framework cannot re-fire real side effects (emails, payments).
Backed by a SQLite WAL ledger (works under process races and SIGKILL).

Demand evidence (crewAI 1.15.45, reproduced 2026-11-27: unguarded tool body
runs 6 times for one logical call):
- https://github.com/crewAIInc/crewAI/issues/9341
- https://github.com/crewAIInc/crewAI/issues/9799
- https://github.com/crewAIInc/crewAI/issues/9434

## Use

```python
from toolcall_guard.adapters.crewai import install, uninstall

uninstall_fn = install(
    ledger_path=".toolcall_guard.db",
    key_fn=lambda calling: my_stable_operation_id,  # REQUIRED for restart safety
)
```

## Test

```bash
PYTHONPATH=. CREWAI_DISABLE_TELEMETRY=true OTEL_SDK_DISABLED=true \
  python -m pytest tests/ -q     # 60 passed, incl. subprocess SIGKILL + 4-process race
```

Reproducible demos (local fakes only): `demo/fake_effects_demo.py` (CrewAI
retry duplication 6x -> 1x) and `demo/langgraph_resume_demo.py` (LangGraph
resume duplication 2x -> 1x). Packaging: `pyproject.toml`, extras
`crewai` / `langgraph` pinned to the qualified versions; see SUPPORT.md for
the tested matrix.

## License

No open-source license is granted yet. The license choice is the project
owner's decision and is pending; until then all rights are reserved.

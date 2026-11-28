# Support matrix

Tested configuration (CI-equivalent local runs, 41/41 tests):

| Component | Version |
|---|---|
| Python | 3.10 (only version tested) |
| Platform | Linux x86_64 |
| CrewAI extra | crewai 1.15.45 (pinned) |
| LangGraph extra | langgraph 1.2.24 + langchain-core 1.7.x (pinned) |

Platform notes:

- The ledger core is stdlib-only (sqlite3 WAL) and platform-neutral.
- Probe-based crash recovery (`owner_alive`) requires Linux `/proc`
  (boot_id). On Windows/macOS it FAILS CLOSED: crashed intents are never
  auto-recovered. This is deliberate, not a missing feature.
- Async cancellation semantics tested via asyncio only.

Version policy: framework adapters are qualified against the exact pinned
versions above. Other versions are untested; the CrewAI adapter patches
private retry internals (ToolUsage.use/ause) and must be re-qualified per
CrewAI release. The LangGraph adapter uses the public wrap_tool_call /
awrap_tool_call hooks and tool_call ids, so it should be more stable across
minor releases, but is only claimed for 1.2.24.

## Supported LangGraph-family entry points (verified vs scoped out)

VERIFIED (tests run against the installed wheel, langgraph 1.2.24 /
langchain 1.4.10 / langchain-core 1.7.7, deterministic fake models, no LLM
calls, no external effects):
- StateGraph + ToolNode(wrap_tool_call=make_hook(...)) - sync and async
  (awrap_tool_call=make_ahook(...)). Runnable example:
  demo/langgraph_resume_demo.py.
- langchain.agents.create_agent(middleware=[make_middleware(...)]). Runnable
  example: tests/test_langchain_agent_adapter.py. Without a checkpointer
  there is no durable run identity: pass configurable.thread_id explicitly
  or the hook raises MissingOperationKey before any effect.

SCOPED OUT (do not assume support):
- langgraph.prebuilt.create_react_agent: deprecated in 1.2.24 and has NO
  middleware/wrap_tool_call parameter - the guard cannot attach.
- Standalone ToolNode.invoke outside a compiled graph: LangGraph itself
  raises ValueError ("Missing required config key") with or without the
  hook; not a supported context.
- langgraph.types.Send fan-out into tool nodes: unverified.
- CrewAI adapter: verified only by the builder's runs (crewai 1.15.45,
  Python 3.10, Linux); not independently audited.

## LangGraph identity contract (post-audit)

- Identity components are length-prefixed and kind-tagged (i = framework
  tool_call id, k = caller key_fn value); delimiter collisions are not
  possible.
- Turn identity is the framework-assigned id of the triggering message,
  not a message count: pruning/summarizing history cannot cause a
  collision. Hand-built state without message ids fails closed
  (MissingOperationKey); supply key_fn.
- A custom namespace_fn overrides the run namespace only; the turn
  discriminator still applies.
- The CrewAI adapter and its integration tests are verified only by the
  builder's runs (crewai 1.15.45, Python 3.10, Linux); the independent
  audit covered the LangGraph path, ledger and Guard.

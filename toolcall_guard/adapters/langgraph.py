"""LangGraph adapter: guard hooks for ToolNode(wrap_tool_call=/awrap_tool_call=).

Grounded behavior (langgraph 1.2.24, langgraph/prebuilt/tool_node.py):
- ToolNode supports official middleware hooks: wrap_tool_call (sync) and
  awrap_tool_call (async); hook(ToolCallRequest, execute) -> ToolMessage.
- Unmet duplication paths reproduced locally on 1.2.24:
  (a) resume after a tool error re-runs the whole node (issue #9185, open);
  (b) node-level RetryPolicy re-runs the node after a retryable tool error
      (issue #8464 thread). No idempotency ships in 1.2.24.

Operation identity (explicit, length-prefixed components - no delimiter
ambiguity, no unsafe inference):

    default:   lg | <run ns> | <turn id> | <tool name> | i | <tool_call id>
    key_fn:    lg | <run ns> | <tool name> | k | <key_fn value>

- run ns: thread_id (preferred) or run_id from the RunnableConfig, or a
  namespace_fn you supply. If none exists the hook RAISES
  MissingOperationKey - never a silent shared default.
- turn id: the id LangGraph assigns the triggering AIMessage. It is
  checkpoint-persisted, so a resume or RetryPolicy retry re-enters with the
  SAME turn id (blocked), while a later turn has a NEW one (never falsely
  suppressed, even if the provider reuses tool_call ids or history is
  pruned). If the message has no id (hand-built state outside a graph) the
  hook raises MissingOperationKey for default keys instead of guessing:
  supply key_fn with a stable business identity.
- key_fn: turn-INDEPENDENT on purpose - a durable business identity must
  block re-planned duplicates across turns. It must therefore encode the
  full operation per OCCURRENCE. Scope it to the action instance:
  GOOD: "charge:order-42:invoice-2026-11", "email:order-42:ship-notice"
  BAD:  "charge:order-42" (a legitimate second invoice for the order is
        blocked), "email:customer-7" (only the first email to that customer
        ever runs). A business key suppresses every later same-key call in
  the run namespace; that is the contract.

Replay contract (honest): the recorded fields of the ToolMessage - content,
artifact, additional_kwargs, response_metadata, id, name, tool_call_id,
status - are stored as JSON and restored on replay. Fields must be
JSON-serializable; if they are not, the effect has already run, the
operation is marked unknown (never left active) and the caller gets an
error ToolMessage. Non-ToolMessage results replay only their JSON value.

Semantics: at-most-once-attempt + replay of what was recorded. Never
exactly-once.
"""

from __future__ import annotations

from ..ledger import Ledger, ResultNotSerializable, new_owner
from ..guard import MissingOperationKey

_REPLAY_FIELDS = ("content", "artifact", "additional_kwargs", "response_metadata",
                  "id", "status")


def _lp(*parts: str) -> str:
    """Length-prefixed join: no component boundary is ever ambiguous."""
    return "|".join(f"{len(str(p))}:{p}" for p in parts)


def _default_namespace(request) -> str:
    """Run namespace from the request's RunnableConfig. Raises
    MissingOperationKey when no durable run identity exists."""
    config = getattr(getattr(request, "runtime", None), "config", None) or {}
    configurable = config.get("configurable") or {}
    base = configurable.get("thread_id") or config.get("run_id")
    if not base:
        raise MissingOperationKey(
            "no durable run identity: the RunnableConfig has neither "
            "configurable.thread_id nor run_id. Pass namespace_fn explicitly; "
            "toolcall_guard never falls back to a shared default namespace."
        )
    return str(base)


def _turn_id(request) -> str:
    """Explicit turn identity: the framework-assigned id of the triggering
    (last) message. Stable across resume/retry of the same turn, distinct
    across turns, immune to message-count collisions from pruning. Raises
    MissingOperationKey when unavailable - no inferred fallback."""
    try:
        msgs = request.state.get("messages")
        last = msgs[-1] if msgs else None
        mid = getattr(last, "id", None)
    except (AttributeError, TypeError, IndexError):
        mid = None
    if not mid:
        raise MissingOperationKey(
            "no explicit turn identity: the triggering message has no id "
            "(hand-built state outside a graph run?). Supply key_fn with a "
            "stable business identity, or run inside LangGraph so message "
            "ids exist."
        )
    return str(mid)


def _key(request, call, ns_fn, key_fn) -> str:
    supplied = key_fn(call) if key_fn is not None else None
    if supplied:
        # caller-supplied business identity is turn-independent on purpose
        return "lg|" + _lp(ns_fn(request), call["name"], "k", supplied)
    return "lg|" + _lp(ns_fn(request), _turn_id(request), call["name"], "i",
                       call["id"])


def _record(call, result):
    rec = {"tool": call["name"], "kind": "tool_message"}
    for f in _REPLAY_FIELDS:
        rec[f] = getattr(result, f, None)
    if not hasattr(result, "content"):
        rec["kind"] = "value"
        rec["content"] = result
    return rec


def _replay(ToolMessage, recorded: dict, call):
    if recorded.get("tool") != call["name"]:
        # unreachable while the key embeds the tool name; kept as a guard
        # against hand-rolled key_fn collisions across tools
        return _blocked(call, "recorded operation belongs to a different tool")
    if recorded.get("kind") != "tool_message":
        return ToolMessage(content=str(recorded.get("content")),
                           name=call["name"], tool_call_id=call["id"])
    return ToolMessage(**{f: recorded.get(f) for f in _REPLAY_FIELDS},
                       name=call["name"], tool_call_id=call["id"])


def _blocked(call, why: str):
    from langchain_core.messages import ToolMessage
    return ToolMessage(
        content=(f"toolcall_guard: {why}; operation already attempted, outcome "
                 "unknown or in flight. Reconcile before retrying."),
        name=call["name"], tool_call_id=call["id"], status="error")


def make_hook(ledger: Ledger, key_fn=None, namespace_fn=None, owner: str | None = None):
    """Sync wrap_tool_call hook. key_fn(call)->str supplies a durable
    business key (see the module docstring for required scoping);
    namespace_fn(request)->str overrides run namespacing (required when the
    RunnableConfig carries no thread_id/run_id)."""
    from langchain_core.messages import ToolMessage

    owner = owner or new_owner()
    ns_fn = namespace_fn or _default_namespace

    def hook(request, execute):
        call = request.tool_call
        key = _key(request, call, ns_fn, key_fn)
        state = ledger.begin(key, owner)
        if state == "succeeded":
            return _replay(ToolMessage, ledger.result(key), call)
        if state != "fresh":
            return _blocked(call, "duplicate or ambiguous operation")
        try:
            result = execute(request)
        except BaseException as e:
            ledger.abandon(key, owner, repr(e))
            raise
        try:
            ledger.succeed(key, owner, _record(call, result))
        except ResultNotSerializable:
            return _blocked(call, "result is not JSON-serializable; effect "
                                  "already ran and cannot be replayed")
        return result

    return hook


def make_ahook(ledger: Ledger, key_fn=None, namespace_fn=None, owner: str | None = None):
    """Async awrap_tool_call hook; same contract as make_hook."""
    from langchain_core.messages import ToolMessage

    owner = owner or new_owner()
    ns_fn = namespace_fn or _default_namespace

    async def ahook(request, execute):
        call = request.tool_call
        key = _key(request, call, ns_fn, key_fn)
        state = ledger.begin(key, owner)
        if state == "succeeded":
            return _replay(ToolMessage, ledger.result(key), call)
        if state != "fresh":
            return _blocked(call, "duplicate or ambiguous operation")
        try:
            result = await execute(request)
        except BaseException as e:
            ledger.abandon(key, owner, repr(e))
            raise
        try:
            ledger.succeed(key, owner, _record(call, result))
        except ResultNotSerializable:
            return _blocked(call, "result is not JSON-serializable; effect "
                                  "already ran and cannot be replayed")
        return result

    return ahook

"""langchain create_agent adapter (langchain 1.4.10 + langgraph 1.2.24).

The public agent factory `langchain.agents.create_agent` accepts middleware;
its `AgentMiddleware.wrap_tool_call` receives the SAME ToolCallRequest type
as ToolNode's wrap_tool_call hook (langgraph.prebuilt.tool_node.ToolCallRequest),
so the guard hook drops straight in. This is the supported entry point for
agent-loop use; langgraph's deprecated `create_react_agent` (1.2.24) has no
middleware/hook parameter and is NOT supported by this adapter.

Verified locally with a deterministic fake model (no LLM calls).
"""

from __future__ import annotations

from ..ledger import Ledger, new_owner
from .langgraph import make_hook, make_ahook


def make_middleware(ledger: Ledger, key_fn=None, namespace_fn=None,
                    owner: str | None = None):
    """AgentMiddleware subclass instance for create_agent(middleware=[...]).
    Same identity/replay/fail-closed contract as make_hook."""
    from langchain.agents.middleware import AgentMiddleware

    owner = owner or new_owner()
    hook = make_hook(ledger, key_fn=key_fn, namespace_fn=namespace_fn, owner=owner)
    ahook = make_ahook(ledger, key_fn=key_fn, namespace_fn=namespace_fn, owner=owner)

    class ToolcallGuardMiddleware(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            return hook(request, handler)

        async def awrap_tool_call(self, request, handler):
            return await ahook(request, handler)

    return ToolcallGuardMiddleware()

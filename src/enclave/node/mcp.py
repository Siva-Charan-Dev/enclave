"""The site's documents as an MCP server (Model Context Protocol), at /mcp.

Assistants and editors that speak MCP can search the documents with the same keys, workspaces and groups as the API.
"""

import asyncio
from collections.abc import Awaitable, Callable

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import Response

from .store import Caller, Store


class DocumentsServer:
    def __init__(
        self,
        store: Store,
        find: Callable[[Caller, str], Awaitable[list]],
        caller: Callable[[Request], Awaitable[Caller]],
        refuse: Callable[[Exception], Response],
    ):
        self._caller, self._refuse = caller, refuse
        server = MCPServer("enclave", instructions="Searches the documents of this organization that you may read.", log_level=None)

        @server.tool(structured_output=False)
        async def search_documents(query: str, ctx: Context) -> str:
            """Search the organization's documents. Returns the best passages, each with the id of its document."""
            found = await find(ctx.request_context.request.scope["enclave.caller"], query)
            return "\n\n".join(f"[{p.document_id}] {p.title}\n{p.text}" for p in found) or "No passages found."

        @server.tool(structured_output=False)
        async def list_documents(ctx: Context) -> str:
            """List the documents that can be searched, as lines of id and title."""
            who = ctx.request_context.request.scope["enclave.caller"]
            all_ = await asyncio.to_thread(store.documents, who.workspace)
            return "\n".join(f"{d['id']}: {d['title']}" for d in all_ if who.may_read(d)) or "There are no documents."

        # The check of the Host header protects servers without sign-in from web pages. Here every call needs a key.
        open_host = TransportSecuritySettings(enable_dns_rebinding_protection=False)
        self._app = server.streamable_http_app(
            streamable_http_path="/", stateless_http=True, json_response=True, transport_security=open_host
        )
        self.running = server.session_manager.run  # to be entered while the site runs

    async def __call__(self, scope, receive, send) -> None:
        """Nothing of the protocol is reachable without a valid key, not even the list of tools."""
        try:
            scope["enclave.caller"] = await self._caller(Request(scope))
        except Exception as e:
            return await self._refuse(e)(scope, receive, send)
        await self._app(scope, receive, send)

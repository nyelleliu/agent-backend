"""Enterprise MCP server (stdio).

Exposes the real Chroma knowledge base over MCP instead of static
demo data:

- ``search_company_knowledge``: vector search over **public**
  documents only. The MCP server does not receive the caller's role,
  so it enforces the most restrictive level itself (defense in
  depth); role-based access to employee/finance/admin documents
  stays on the in-process ``knowledge_search`` skill path, where
  PermissionChecker re-checks before execution.
- ``get_company_info``: looks the company up in the same public
  knowledge base and returns the best matching passage.
- ``get_knowledge_base_stats``: document counts per permission
  level (metadata only, no content). Restricted to admin in
  ``PermissionChecker.MCP_ROLE_PERMISSIONS``.

The collection is the same ``my_docs`` collection the FastAPI app
writes to (``CHROMA_PERSIST_DIRECTORY``, default ``./chroma_data``).
"""

from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer

server = MCPServer("enterprise-tools")

_collection = None


def _get_collection():
    """Lazily open the shared Chroma collection (read path)."""
    global _collection
    if _collection is None:
        import chromadb

        client = chromadb.PersistentClient(
            path=os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_data"),
        )
        _collection = client.get_or_create_collection(name="my_docs")
    return _collection


def _search_public(query: str, top_k: int) -> list[dict]:
    collection = _get_collection()
    if collection.count() == 0:
        return []
    result = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        where={"permission": "public"},
        include=["documents", "metadatas", "distances"],
    )
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    rows = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        if not document:
            continue
        # Re-check metadata: the where filter is an optimisation,
        # not the only enforcement (same rule as app/rag/retriever).
        if (metadata or {}).get("permission") != "public":
            continue
        rows.append(
            {
                "title": (metadata or {}).get("title", "Untitled"),
                "text": document,
                "distance": distance,
            }
        )
    return rows


@server.tool()
def search_company_knowledge(query: str, top_k: int = 3) -> str:
    """Search public company knowledge-base documents for a query."""
    if not query or not query.strip():
        return "Error: query is required"
    try:
        rows = _search_public(query.strip(), max(1, min(top_k, 10)))
    except Exception as exc:
        return f"Error: knowledge base unavailable ({type(exc).__name__})"
    if not rows:
        return "No public documents matched the query."
    return "\n\n".join(
        f"[{row['title']}] {row['text']}" for row in rows
    )


@server.tool()
def get_company_info(company_name: str) -> str:
    """Get basic information about a company from the public knowledge base."""
    if not company_name or not company_name.strip():
        return "Error: company_name is required"
    try:
        rows = _search_public(company_name.strip(), top_k=3)
    except Exception as exc:
        return f"Error: knowledge base unavailable ({type(exc).__name__})"
    for row in rows:
        if company_name.strip().lower() in row["text"].lower():
            return f"[{row['title']}] {row['text']}"
    return f"No information found for {company_name} in the public knowledge base."


@server.tool()
def get_knowledge_base_stats() -> str:
    """Return document counts per permission level (no document content)."""
    try:
        collection = _get_collection()
        result = collection.get(include=["metadatas"])
    except Exception as exc:
        return f"Error: knowledge base unavailable ({type(exc).__name__})"
    counts: dict[str, int] = {}
    for metadata in result.get("metadatas") or []:
        level = (metadata or {}).get("permission", "unknown")
        counts[level] = counts.get(level, 0) + 1
    if not counts:
        return "Knowledge base is empty."
    return ", ".join(
        f"{level}: {counts[level]} chunks" for level in sorted(counts)
    )


if __name__ == "__main__":
    server.run()

"""Expose the existing RAG backend through three local stdio MCP tools."""

from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field


server = MCPServer("Advanced RAG Document Intelligence")


def _validate_request(text: str, top_k: int, retrieval_mode: str) -> None:
    """Validate direct calls too, without echoing input or backend exceptions."""
    if not isinstance(text, str) or not text.strip():
        raise ToolError("Question or query must contain non-whitespace text.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ToolError("top_k must be a positive integer.")
    if retrieval_mode not in ("basic", "advanced"):
        raise ToolError("retrieval_mode must be basic or advanced.")


@server.tool()
def search_documents(
    query: Annotated[str, Field(strict=True)],
    top_k: Annotated[int, Field(strict=True, ge=1)] = 5,
    retrieval_mode: Literal["basic", "advanced"] = "basic",
) -> dict[str, Any]:
    """Search indexed passages with source metadata; advanced mode uses Gemini expansion and RRF.

    Returns passages, plus query/fallback diagnostics in advanced mode. Distances
    and RRF scores are ranking signals, not confidence estimates.
    """
    _validate_request(query, top_k, retrieval_mode)
    try:
        if retrieval_mode == "advanced":
            from app.rag.advanced_retrieval import advanced_retrieve

            return advanced_retrieve(query, top_k=top_k)
        from app.rag.retrieval import retrieve

        return {"passages": retrieve(query, top_k=top_k)}
    except Exception:
        # Do not pass raw backend exceptions to SDK logs or external clients.
        raise ToolError("Document search failed. Check local storage and RAG configuration.") from None


@server.tool()
def answer_question(
    question: Annotated[str, Field(strict=True)],
    top_k: Annotated[int, Field(strict=True, ge=1)] = 5,
    retrieval_mode: Literal["basic", "advanced"] = "basic",
) -> dict[str, Any]:
    """Return a grounded Gemini answer with numbered citations from indexed documents.

    Uses the existing pipeline, including its no-evidence response, timeout and
    advanced retrieval fallback. Requires Gemini configuration when evidence exists.
    """
    _validate_request(question, top_k, retrieval_mode)
    try:
        from app.rag.generation import answer_question as rag_answer_question

        return rag_answer_question(question, top_k=top_k, retrieval_mode=retrieval_mode)
    except Exception:
        raise ToolError(
            "Answer generation failed. Check local storage, Gemini configuration and service availability."
        ) from None


@server.tool()
def list_documents() -> dict[str, Any]:
    """List unique indexed document IDs, representative filenames and stored chunk counts.

    Reads only collection metadata; does not load embeddings or call Gemini.
    """
    try:
        from app.rag.document_catalog import list_indexed_documents

        return {"documents": list_indexed_documents()}
    except Exception:
        raise ToolError("Document listing failed. Check local storage and collection configuration.") from None


def main() -> None:
    """Start stdio serving; stdout belongs to the MCP protocol."""
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

"""Real stdio MCP smoke test; Gemini is called only with --answer-question.

Run with the project's working Python environment:
    python -m scripts.smoke_test_mcp
    python -m scripts.smoke_test_mcp --search-query "How does the system work?"
    python -m scripts.smoke_test_mcp --answer-question "How does the system work?"

Optional basic search uses cached model files only. No dependencies are installed.
"""

import argparse
import asyncio
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TOOLS = {"search_documents", "answer_question", "list_documents"}


class SmokeTestFailure(Exception):
    """A smoke-test assertion with an application-owned diagnostic message."""


def positive_seconds(value: str) -> float:
    """Reject unusable client time limits without changing the backend timeout."""
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Timeout must be a positive finite number.") from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("Timeout must be a positive finite number.")
    return seconds


def _validate_records(name: str, records, string_fields: tuple[str, ...],
                      integer_fields: dict[str, int]) -> None:
    """Check every metadata entry without coercion or echoing returned values."""
    if not isinstance(records, list):
        raise SmokeTestFailure(f"{name} returned invalid structured data: records must be a list.")
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise SmokeTestFailure(f"{name} returned invalid structured data: entry {index} must be an object.")
        for field in string_fields:
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise SmokeTestFailure(
                    f"{name} returned invalid structured data: entry {index} needs a nonempty {field} string."
                )
        for field, minimum in integer_fields.items():
            value = record.get(field)
            if type(value) is not int or value < minimum:
                raise SmokeTestFailure(
                    f"{name} returned invalid structured data: entry {index} needs integer {field} >= {minimum}."
                )


def validate_payload(name: str, data) -> dict:
    """Validate tool-specific success payloads before any completion PASS message."""
    if not isinstance(data, dict):
        raise SmokeTestFailure(f"{name} returned invalid structured data: expected an object.")
    if name == "list_documents":
        _validate_records(name, data.get("documents"), ("document_id", "filename"), {"chunk_count": 0})
    elif name == "search_documents":
        _validate_records(name, data.get("passages"), ("text", "filename", "document_id"),
                          {"page_number": 1, "chunk_index": 0})
    elif name == "answer_question":
        answer = data.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise SmokeTestFailure("answer_question returned invalid structured data: answer must be a nonempty string.")
        _validate_records(name, data.get("sources"), ("filename", "document_id"),
                          {"source_number": 1, "page_number": 1, "chunk_index": 0})
    else:
        raise SmokeTestFailure("Cannot validate an unknown smoke-test tool.")
    return data


def display_result(name: str, result) -> None:
    """Print the actual tool response, including its structured content and error flag."""
    print(f"RESULT {name}:", flush=True)
    print(result.model_dump_json(indent=2, exclude_none=True), flush=True)
    if result.is_error:
        raise SmokeTestFailure(f"{name} returned an MCP tool error.")
    validate_payload(name, getattr(result, "structured_content", None))
    print(f"PASS: {name} completed.", flush=True)


def display_answer_result(result) -> None:
    """Display the grounded answer/citations, or explain the server's safe error boundary."""
    if result.is_error:
        print("RESULT answer_question:", flush=True)
        print(result.model_dump_json(indent=2, exclude_none=True), flush=True)
        raise SmokeTestFailure(
            "answer_question returned an MCP tool error. Gemini timeout/API failure, configuration "
            "and retrieval errors are sanitized by the server; the underlying category is unavailable."
        )
    data = validate_payload("answer_question", getattr(result, "structured_content", None))
    print("ANSWER\n" + data["answer"], flush=True)
    print("SOURCE CITATIONS", flush=True)
    if not data["sources"]:
        print("None (no supporting passages returned).", flush=True)
    for source in data["sources"]:
        print(json.dumps(source, ensure_ascii=False), flush=True)
    print("PASS: answer_question returned an answer and source citations.", flush=True)


async def smoke_test(search_query: str | None, timeout: float,
                     answer_question: str | None = None) -> None:
    """Spawn the real server and perform initialization, discovery and tool calls."""
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.types import PaginatedRequestParams

    # The SDK inherits only selected variables. Forward existing RAG overrides
    # explicitly so the subprocess uses the same collection/model configuration.
    # Gemini configuration is forwarded only for the explicit answer opt-in.
    environment = {name: os.environ[name] for name in (
        "CHROMA_PERSIST_DIRECTORY", "CHROMA_COLLECTION", "EMBEDDING_MODEL",
    ) if name in os.environ}
    if answer_question is not None:
        environment.update({name: os.environ[name] for name in (
            "GOOGLE_API_KEY", "GEMINI_MODEL", "GEMINI_TIMEOUT_SECONDS",
        ) if name in os.environ})
    environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ANONYMIZED_TELEMETRY="False")
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", "app.mcp_server"],
        cwd=str(PROJECT_ROOT),
        env=environment,
    )
    print(f"INFO: Launching {sys.executable} -B -m app.mcp_server", flush=True)
    print(f"INFO: Server working directory: {PROJECT_ROOT}", flush=True)
    # Bound the complete exchange, including startup. SDK context managers own
    # process shutdown, including when a request fails or this deadline expires.
    with anyio.fail_after(timeout):
        async with stdio_client(parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream, read_timeout_seconds=timeout) as session:
                await session.initialize()
                print("PASS: Subprocess stdio connection and MCP initialization.", flush=True)

                listing = await session.list_tools()
                tools = list(listing.tools)
                cursor = listing.next_cursor
                seen_cursors = set()
                while cursor is not None:
                    if cursor in seen_cursors or len(seen_cursors) >= 20:
                        raise SmokeTestFailure("Tool discovery returned invalid or excessive pagination.")
                    seen_cursors.add(cursor)
                    listing = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
                    tools.extend(listing.tools)
                    cursor = listing.next_cursor
                names = [tool.name for tool in tools]
                print("INFO: Discovered tools: " + json.dumps(names), flush=True)
                if len(names) != 3 or set(names) != EXPECTED_TOOLS:
                    raise SmokeTestFailure("Discovery did not return exactly the three expected tools.")
                print("PASS: Exactly search_documents, answer_question and list_documents are available.", flush=True)

                result = await session.call_tool("list_documents", arguments={})
                display_result("list_documents", result)

                if search_query is not None:
                    tool = next(tool for tool in tools if tool.name == "search_documents")
                    schema = tool.input_schema
                    properties = schema.get("properties", {})
                    if (properties.get("query", {}).get("type") != "string"
                            or "basic" not in properties.get("retrieval_mode", {}).get("enum", [])):
                        raise SmokeTestFailure("Search schema does not support a string query with explicit basic mode.")
                    arguments = {"query": search_query, "retrieval_mode": "basic"}
                    if not set(schema.get("required", [])).issubset(arguments):
                        raise SmokeTestFailure("Search schema requires additional arguments; search was not called.")
                    print("PASS: Discovered search schema supports basic search without Gemini.", flush=True)
                    result = await session.call_tool("search_documents", arguments=arguments)
                    display_result("search_documents", result)
                else:
                    print("SKIP: Optional search_documents call (enable with --search-query).", flush=True)
                if answer_question is not None:
                    tool = next(tool for tool in tools if tool.name == "answer_question")
                    schema = tool.input_schema
                    properties = schema.get("properties", {})
                    top_k_schema = properties.get("top_k", {})
                    if (properties.get("question", {}).get("type") != "string"
                            or top_k_schema.get("type") != "integer"
                            or top_k_schema.get("minimum", 5) > 5
                            or top_k_schema.get("maximum", 5) < 5
                            or "basic" not in properties.get("retrieval_mode", {}).get("enum", [])):
                        raise SmokeTestFailure("Answer schema does not support a question, top_k=5 and basic mode.")
                    arguments = {"question": answer_question, "top_k": 5, "retrieval_mode": "basic"}
                    if not set(schema.get("required", [])).issubset(arguments):
                        raise SmokeTestFailure("Answer schema requires additional arguments; answer was not called.")
                    print("INFO: Explicit answer opt-in: top_k=5, basic retrieval; Gemini may be called.", flush=True)
                    result = await session.call_tool("answer_question", arguments=arguments)
                    display_answer_result(result)
                else:
                    print("SKIP: Optional answer_question call (enable with --answer-question).", flush=True)
    print("PASS: Session closed and server subprocess cleanup completed.", flush=True)


def failure_message(exc: Exception) -> str:
    """Unwrap task-group failures without dumping raw SDK messages or environment."""
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(dict.fromkeys(failure_message(item) for item in exc.exceptions))
    if isinstance(exc, SmokeTestFailure):
        return str(exc)
    if isinstance(exc, TimeoutError):
        return "MCP exchange exceeded the smoke-test deadline."
    if isinstance(exc, ImportError):
        return "MCP SDK or a required dependency could not be imported in this interpreter."
    if isinstance(exc, OSError):
        return "Server subprocess or stdio transport failed; check the executable and server stderr."
    return "MCP connection, protocol exchange or subprocess cleanup failed; check server stderr."


def main() -> int:
    """Return nonzero on every failure; never print an end-to-end PASS prematurely."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-query", help="Also run basic search using cached embeddings; never calls Gemini.")
    parser.add_argument("--answer-question", help="Opt in to a grounded answer with top_k=5 and basic retrieval; may call Gemini.")
    parser.add_argument("--timeout", type=positive_seconds, default=60.0,
                        help="Total smoke-test deadline in seconds (default: 60); does not alter Gemini settings.")
    args = parser.parse_args()
    if args.search_query is not None and not args.search_query.strip():
        parser.error("--search-query must contain non-whitespace text.")
    if args.answer_question is not None and not args.answer_question.strip():
        parser.error("--answer-question must contain non-whitespace text.")
    try:
        installed = version("mcp")
        if installed != "2.3.0":
            raise SmokeTestFailure("This smoke test requires the project's pinned mcp==2.3.0.")
        print("PASS: MCP SDK 2.3.0 is installed.", flush=True)
        asyncio.run(smoke_test(args.search_query, args.timeout, answer_question=args.answer_question))
    except PackageNotFoundError:
        print("FAIL: MCP SDK is not installed in this interpreter. Use the prepared project environment.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("FAIL: Smoke test interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"FAIL: {failure_message(exc)}", file=sys.stderr)
        return 1
    print("PASS: End-to-end MCP smoke test completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

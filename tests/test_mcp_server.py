"""Exercise the real SDK v2 in memory, with all RAG backends replaced by mocks."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from mcp import Client
import pytest

from app import mcp_server


@pytest.fixture(autouse=True)
def backends(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    """Prevent database access, environment loading, model downloads and Gemini calls."""
    functions = {}
    for module, function in (
        ('retrieval', 'retrieve'), ('advanced_retrieval', 'advanced_retrieve'),
        ('generation', 'answer_question'), ('document_catalog', 'list_indexed_documents'),
    ):
        backend = Mock(side_effect=AssertionError('Unexpected backend call'))
        functions[function] = backend
        monkeypatch.setitem(sys.modules, f'app.rag.{module}', SimpleNamespace(**{function: backend}))
    return functions


def call_tool(name: str, arguments: dict):
    """No network/subprocess; use the SDK's production registration and validation."""
    async def invoke():
        async with Client(mcp_server.server, raise_exceptions=True) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(invoke())


def succeed(backend: Mock, value) -> None:
    """Allow just the intended backend to run in each test."""
    backend.side_effect = None
    backend.return_value = value


def test_exact_tool_registration(backends: dict[str, Mock]) -> None:
    """Expose exactly the approved three tools, with mode and top-k schemas."""
    async def inspect_tools():
        async with Client(mcp_server.server, raise_exceptions=True) as client:
            return await client.list_tools()

    tools = {tool.name: tool for tool in asyncio.run(inspect_tools()).tools}
    assert set(tools) == {'search_documents', 'answer_question', 'list_documents'}
    for name, field in (('search_documents', 'query'), ('answer_question', 'question')):
        schema = tools[name].input_schema
        assert field in schema['required']
        assert schema['properties']['top_k']['minimum'] == 1
        assert schema['properties']['retrieval_mode']['enum'] == ['basic', 'advanced']
    for backend in backends.values():
        backend.assert_not_called()


def test_basic_search(backends: dict[str, Mock]) -> None:
    """Pass passages and source metadata through unchanged."""
    passages = [dict(text='Evidence', filename='sample.pdf', page_number=2,
                     document_id='doc', chunk_index=1, distance=0.2)]
    succeed(backends['retrieve'], passages)
    result = call_tool('search_documents', {'query': 'question', 'top_k': 3})
    assert not result.is_error
    assert result.structured_content == {'passages': passages}
    backends['retrieve'].assert_called_once_with('question', top_k=3)
    backends['advanced_retrieve'].assert_not_called()
    backends['answer_question'].assert_not_called()


@pytest.mark.parametrize('fallback', [False, True])
def test_advanced_search_preserves_diagnostics(fallback: bool, backends: dict[str, Mock]) -> None:
    """Return the existing advanced result, including fallback status and safe reason."""
    expected = dict(passages=[], queries=['question'],
                    expansion_status='original_only_fallback' if fallback else 'expanded')
    if fallback:
        expected['expansion_error'] = dict(category='timeout', reason='Request timed out.')
    succeed(backends['advanced_retrieve'], expected)
    result = call_tool('search_documents', {'query': 'question', 'retrieval_mode': 'advanced'})
    assert not result.is_error
    assert result.structured_content == expected
    backends['advanced_retrieve'].assert_called_once_with('question', top_k=5)
    backends['retrieve'].assert_not_called()


@pytest.mark.parametrize('mode', ['basic', 'advanced'])
def test_grounded_answer(mode: str, backends: dict[str, Mock]) -> None:
    """Delegate grounding/citations and both retrieval modes to the existing pipeline."""
    expected = dict(answer='Grounded answer [1].', sources=[dict(
        source_number=1, document_id='doc', filename='sample.pdf', page_number=2, chunk_index=1)])
    succeed(backends['answer_question'], expected)
    result = call_tool('answer_question', {'question': 'question', 'top_k': 2, 'retrieval_mode': mode})
    assert not result.is_error
    assert result.structured_content == expected
    backends['answer_question'].assert_called_once_with('question', top_k=2, retrieval_mode=mode)
    backends['retrieve'].assert_not_called()
    backends['advanced_retrieve'].assert_not_called()


def test_document_listing(backends: dict[str, Mock]) -> None:
    """Listing uses only the catalog backend, never retrieval or generation."""
    expected = [dict(document_id='doc', filename='sample.pdf', chunk_count=4)]
    succeed(backends['list_indexed_documents'], expected)
    result = call_tool('list_documents', {})
    assert not result.is_error
    assert result.structured_content == {'documents': expected}
    backends['list_indexed_documents'].assert_called_once_with()
    for name in ('retrieve', 'advanced_retrieve', 'answer_question'):
        backends[name].assert_not_called()


@pytest.mark.parametrize('tool, arguments, backend, value, expected', [
    ('search_documents', {'query': 'question'}, 'retrieve', [], {'passages': []}),
    ('list_documents', {}, 'list_indexed_documents', [], {'documents': []}),
    ('answer_question', {'question': 'question'}, 'answer_question',
     {'answer': 'There is insufficient information in the indexed documents to answer this question.', 'sources': []},
     {'answer': 'There is insufficient information in the indexed documents to answer this question.', 'sources': []}),
])
def test_empty_collection(tool, arguments, backend, value, expected, backends) -> None:
    """Empty results are successful results, not backend failures."""
    succeed(backends[backend], value)
    result = call_tool(tool, arguments)
    assert not result.is_error
    assert result.structured_content == expected


@pytest.mark.parametrize('tool, field', [('search_documents', 'query'), ('answer_question', 'question')])
@pytest.mark.parametrize('invalid', [
    {'text': ''}, {'text': ' \n '}, {'text': None}, {'text': 42},
    {'top_k': 0}, {'top_k': -1}, {'top_k': True}, {'top_k': 1.5}, {'top_k': '3'},
    {'retrieval_mode': 'invalid'},
])
def test_invalid_inputs(tool: str, field: str, invalid: dict, backends: dict[str, Mock]) -> None:
    """Reject invalid inputs before any backend call, including coercible bools."""
    arguments = {field: invalid.get('text', 'question'), **{k: v for k, v in invalid.items() if k != 'text'}}
    result = call_tool(tool, arguments)
    assert result.is_error
    for backend in backends.values():
        backend.assert_not_called()


@pytest.mark.parametrize('tool', ['search_documents', 'answer_question'])
def test_missing_required_input(tool: str, backends: dict[str, Mock]) -> None:
    """SDK validation rejects absent required query/question arguments."""
    assert call_tool(tool, {}).is_error
    for backend in backends.values():
        backend.assert_not_called()


@pytest.mark.parametrize('tool, arguments, backend', [
    ('search_documents', {'query': 'question'}, 'retrieve'),
    ('search_documents', {'query': 'question', 'retrieval_mode': 'advanced'}, 'advanced_retrieve'),
    ('answer_question', {'question': 'question'}, 'answer_question'),
    ('list_documents', {}, 'list_indexed_documents'),
])
@pytest.mark.parametrize('failure', [RuntimeError, ValueError, OSError, TypeError])
def test_backend_failure_is_safe(tool, arguments, backend, failure, backends, caplog) -> None:
    """No raw backend error reaches protocol results or SDK logs."""
    backends[backend].side_effect = failure('secret-key Authorization: Bearer secret-header')
    result = call_tool(tool, arguments)
    assert result.is_error
    assert result.structured_content is None
    exposed = repr(result) + caplog.text
    for secret in ('secret-key', 'secret-header', 'Authorization', 'Bearer'):
        assert secret not in exposed
    backends[backend].assert_called_once()


def test_stdio_entrypoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Starting the module selects stdio explicitly, without starting it in tests."""
    run = Mock()
    monkeypatch.setattr(mcp_server.server, 'run', run)
    mcp_server.main()
    run.assert_called_once_with(transport='stdio')

"""Offline checks for the smoke client's opt-in Gemini boundary; no real subprocess/API."""

import asyncio
from contextlib import asynccontextmanager
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from scripts import smoke_test_mcp as smoke


def response(data=None, error=False):
    """Make only the SDK response fields consumed by the smoke client."""
    return SimpleNamespace(
        is_error=error, structured_content=data,
        model_dump_json=lambda **kwargs: json.dumps({'is_error': error, 'structured_content': data}),
    )


@pytest.fixture
def connection(monkeypatch: pytest.MonkeyPatch):
    """Use the real smoke flow while replacing the SDK transport/session endpoints."""
    answer_schema = {'properties': {
        'question': {'type': 'string'}, 'top_k': {'type': 'integer', 'minimum': 1},
        'retrieval_mode': {'enum': ['basic', 'advanced']},
    }, 'required': ['question']}
    search_schema = {'properties': {
        'query': {'type': 'string'}, 'retrieval_mode': {'enum': ['basic', 'advanced']},
    }, 'required': ['query']}
    session = SimpleNamespace(
        initialize=AsyncMock(),
        list_tools=AsyncMock(return_value=SimpleNamespace(next_cursor=None, tools=[
            SimpleNamespace(name='search_documents', input_schema=search_schema),
            SimpleNamespace(name='answer_question', input_schema=answer_schema),
            SimpleNamespace(name='list_documents', input_schema={}),
        ])),
        call_tool=AsyncMock(),
    )
    answer = {'answer': 'Supported answer [1].', 'sources': [
        {'source_number': 1, 'filename': 'sample.pdf', 'page_number': 2,
         'chunk_index': 3, 'document_id': 'doc'}]}

    async def call(name, arguments):
        payload = {'answer_question': answer, 'list_documents': {'documents': []},
                   'search_documents': {'passages': []}}[name]
        return response(payload)

    session.call_tool.side_effect = call

    @asynccontextmanager
    async def transport(parameters):
        yield object(), object()

    @asynccontextmanager
    async def client_session(*args, **kwargs):
        yield session

    parameters = Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setitem(sys.modules, 'mcp', SimpleNamespace(
        ClientSession=client_session, StdioServerParameters=parameters))
    monkeypatch.setitem(sys.modules, 'mcp.client.stdio', SimpleNamespace(stdio_client=transport))
    monkeypatch.setitem(sys.modules, 'mcp.types', SimpleNamespace(PaginatedRequestParams=Mock()))
    return session, parameters, answer_schema


def test_normal_smoke_never_calls_answer(connection, monkeypatch, capsys) -> None:
    session, parameters, _ = connection
    monkeypatch.setenv('GOOGLE_API_KEY', 'secret-test-key')
    asyncio.run(smoke.smoke_test(None, 5))
    session.call_tool.assert_awaited_once_with('list_documents', arguments={})
    assert 'GOOGLE_API_KEY' not in parameters.call_args.kwargs['env']
    assert 'SKIP: Optional answer_question' in capsys.readouterr().out


def test_answer_opt_in(connection, monkeypatch, capsys) -> None:
    session, parameters, _ = connection
    monkeypatch.setenv('GOOGLE_API_KEY', 'secret-test-key')
    monkeypatch.setenv('GEMINI_MODEL', 'offline-model')
    monkeypatch.setenv('GEMINI_TIMEOUT_SECONDS', '12.5')
    asyncio.run(smoke.smoke_test(None, 5, answer_question='Question?'))
    assert [call.args[0] for call in session.call_tool.await_args_list] == ['list_documents', 'answer_question']
    assert session.call_tool.await_args_list[1].kwargs['arguments'] == {
        'question': 'Question?', 'top_k': 5, 'retrieval_mode': 'basic'}
    env = parameters.call_args.kwargs['env']
    assert env['GOOGLE_API_KEY'] == 'secret-test-key'
    assert env['GEMINI_TIMEOUT_SECONDS'] == '12.5'
    output = capsys.readouterr().out
    assert 'Supported answer [1].' in output
    assert 'SOURCE CITATIONS' in output and 'sample.pdf' in output
    assert 'PASS: answer_question' in output
    assert 'secret-test-key' not in output


def test_search_only_stays_without_answer(connection) -> None:
    session, _, _ = connection
    asyncio.run(smoke.smoke_test('Query?', 5))
    assert [call.args[0] for call in session.call_tool.await_args_list] == ['list_documents', 'search_documents']


def test_answer_schema_checked_before_call(connection) -> None:
    session, _, schema = connection
    schema['properties']['retrieval_mode']['enum'] = ['advanced']
    with pytest.raises(Exception, match='Answer schema'):
        asyncio.run(smoke.smoke_test(None, 5, answer_question='Question?'))
    session.call_tool.assert_awaited_once_with('list_documents', arguments={})


def test_sanitized_tool_error() -> None:
    with pytest.raises(smoke.SmokeTestFailure, match='underlying category is unavailable'):
        smoke.display_answer_result(response(error=True))


@pytest.mark.parametrize('data', [None, {}, {'answer': '', 'sources': []},
                                {'answer': ' ', 'sources': []}, {'answer': 'text', 'sources': None}])
def test_invalid_answer_result(data) -> None:
    with pytest.raises(smoke.SmokeTestFailure, match='invalid structured'):
        smoke.display_answer_result(response(data))


def test_no_sources_is_valid(capsys) -> None:
    smoke.display_answer_result(response({'answer': 'Insufficient information.', 'sources': []}))
    assert 'None (no supporting passages returned).' in capsys.readouterr().out


@pytest.mark.parametrize('failure, expected', [
    (TimeoutError('secret-test-key'), 'deadline'),
    (RuntimeError('secret-test-key'), 'protocol exchange'),
    (OSError('secret-test-key'), 'stdio transport'),
])
def test_safe_transport_errors(failure, expected) -> None:
    message = smoke.failure_message(ExceptionGroup('task errors', [failure]))
    assert expected in message
    assert 'secret-test-key' not in message


def test_blank_answer_cli_rejected(monkeypatch) -> None:
    monkeypatch.setattr(sys, 'argv', ['smoke_test_mcp', '--answer-question', '  '])
    installed = Mock(side_effect=AssertionError('Must not inspect SDK or launch server'))
    monkeypatch.setattr(smoke, 'version', installed)
    with pytest.raises(SystemExit) as caught:
        smoke.main()
    assert caught.value.code == 2
    installed.assert_not_called()


VALID_DOCUMENT = {'document_id': 'doc', 'filename': 'sample.pdf', 'chunk_count': 1}
VALID_PASSAGE = {'text': 'Evidence.', 'filename': 'sample.pdf', 'page_number': 1,
                 'document_id': 'doc', 'chunk_index': 0}
VALID_CITATION = {'source_number': 1, 'filename': 'sample.pdf', 'page_number': 1,
                  'chunk_index': 0, 'document_id': 'doc'}
RECORD_CASES = [
    ('list_documents', 'documents', VALID_DOCUMENT),
    ('search_documents', 'passages', VALID_PASSAGE),
    ('answer_question', 'sources', VALID_CITATION),
]


def display(tool: str, payload, error=False) -> None:
    """Exercise production display paths, not just the validation helper."""
    result = response(payload, error=error)
    if tool == 'answer_question':
        smoke.display_answer_result(result)
    else:
        smoke.display_result(tool, result)


@pytest.mark.parametrize('tool, field, record', RECORD_CASES)
@pytest.mark.parametrize('payload', [None, {}, {'answer': 'Answer.'}, [], 'invalid'])
def test_missing_structured_records(tool, field, record, payload, capsys) -> None:
    """Missing documents/passages/sources must not produce a completion PASS."""
    with pytest.raises(smoke.SmokeTestFailure, match='invalid structured'):
        display(tool, payload)
    assert 'PASS:' not in capsys.readouterr().out


@pytest.mark.parametrize('tool, field, record', RECORD_CASES)
@pytest.mark.parametrize('records', [None, {}, 'invalid', [None], [{}], ['invalid']])
def test_invalid_record_lists(tool, field, record, records, capsys) -> None:
    """Reject non-list collections, null entries and incomplete metadata objects."""
    with pytest.raises(smoke.SmokeTestFailure, match='invalid structured'):
        display(tool, {'answer': 'Answer.', field: records})
    assert 'PASS:' not in capsys.readouterr().out


@pytest.mark.parametrize('tool, list_field, record, field', [
    (tool, list_field, record, field)
    for tool, list_field, record in RECORD_CASES for field in record
])
@pytest.mark.parametrize('remove', [True, False])
def test_every_required_field(tool, list_field, record, field, remove, capsys) -> None:
    """Every required field must be present and typed correctly; bool is not int."""
    invalid = dict(record)
    if remove:
        del invalid[field]
    else:
        invalid[field] = False
    with pytest.raises(smoke.SmokeTestFailure, match='invalid structured'):
        display(tool, {'answer': 'Answer.', list_field: [invalid]})
    assert 'PASS:' not in capsys.readouterr().out


@pytest.mark.parametrize('tool, list_field, record, field, invalid', [
    (tool, list_field, record, field, invalid)
    for tool, list_field, record in RECORD_CASES for field, value in record.items()
    for invalid in (['', '  ', 7] if isinstance(value, str)
                    else [-1, 1.5, '1', None] + ([0] if field in ('page_number', 'source_number') else []))
])
def test_metadata_value_constraints(tool, list_field, record, field, invalid, capsys) -> None:
    """Require nonblank strings, positive page/source numbers and nonnegative counts/indices."""
    with pytest.raises(smoke.SmokeTestFailure, match='invalid structured'):
        display(tool, {'answer': 'Answer.', list_field: [{**record, field: invalid}]})
    assert 'PASS:' not in capsys.readouterr().out


@pytest.mark.parametrize('tool, field, record', RECORD_CASES)
@pytest.mark.parametrize('empty', [False, True])
def test_valid_tool_payloads(tool, field, record, empty, capsys) -> None:
    """Complete responses and legitimate empty collections remain accepted."""
    display(tool, {'answer': 'Answer.', field: [] if empty else [record]})
    assert f'PASS: {tool}' in capsys.readouterr().out


@pytest.mark.parametrize('tool, field, record', RECORD_CASES)
def test_mcp_error_never_passes(tool, field, record, capsys) -> None:
    """An error flag overrides an otherwise valid-looking payload."""
    with pytest.raises(smoke.SmokeTestFailure, match='MCP tool error'):
        display(tool, {'answer': 'Answer.', field: [record]}, error=True)
    assert 'PASS:' not in capsys.readouterr().out


@pytest.mark.parametrize('tool', ['list_documents', 'search_documents', 'answer_question'])
def test_absent_structured_content(tool, capsys) -> None:
    result = response()
    del result.structured_content
    with pytest.raises(smoke.SmokeTestFailure, match='invalid structured'):
        if tool == 'answer_question':
            smoke.display_answer_result(result)
        else:
            smoke.display_result(tool, result)
    assert 'PASS:' not in capsys.readouterr().out


@pytest.mark.parametrize('tool, field, record', RECORD_CASES)
def test_invalid_later_entry_never_passes(tool, field, record, capsys) -> None:
    """Validate the entire response even when an earlier record is valid."""
    with pytest.raises(smoke.SmokeTestFailure, match='invalid structured'):
        display(tool, {'answer': 'Answer.', field: [record, None]})
    assert 'PASS:' not in capsys.readouterr().out

"""Offline query expansion, rank fusion and orchestration tests."""

import json
from unittest.mock import Mock

import pytest

from app.rag import advanced_retrieval as advanced
from app.rag import generation


@pytest.fixture(autouse=True)
def offline_embedder(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Prevent model downloads in advanced orchestration and expose loader calls."""
    loader = Mock(return_value=object())
    monkeypatch.setattr(advanced, 'create_embedder', loader)
    monkeypatch.setattr(advanced, 'get_model_name', lambda: 'offline-model')
    monkeypatch.setattr(advanced, 'load_environment', lambda: None)
    monkeypatch.setattr(generation.genai, 'Client', Mock(side_effect=AssertionError('No live SDK calls')))
    return loader


def passage(document: str, index: int, filename: str = 'sample.pdf') -> dict:
    """Build minimal deterministic retrieval evidence."""
    return dict(text=f'{document}-{index}', document_id=document, chunk_index=index,
                filename=filename, page_number=1, distance=0.2)


def test_parse_original_and_duplicates() -> None:
    """Always retain original first and remove duplicate variants."""
    assert advanced.parse_expansion('["original", "Variant", "variant", "Other"]', 'original', 2) == [
        'original', 'Variant', 'Other']


@pytest.mark.parametrize('value', [0, -1, True, 1.5])
def test_invalid_fusion_controls(value: int) -> None:
    """Reject ambiguous or invalid ranking controls."""
    with pytest.raises(ValueError):
        advanced.reciprocal_rank_fusion([], top_k=value)
    with pytest.raises(ValueError):
        advanced.reciprocal_rank_fusion([], rrf_constant=value)


def test_stable_ties_and_empty_rankings() -> None:
    """Equal scores preserve first encounter and empty searches yield no evidence."""
    result = advanced.reciprocal_rank_fusion([[passage('a', 0)], [passage('b', 0)]])
    assert [item['document_id'] for item in result] == ['a', 'b']
    assert advanced.reciprocal_rank_fusion([[], []]) == []


@pytest.mark.parametrize('text', [
    '{}', '[]', '[1]', '[""]', 'not json', '["original"]', '', ' \n ',
    '1. alternative one\n2. alternative two', '- alternative one\n- alternative two',
    '```json\n["alternative"]\n```', '["valid", null]', '["valid", " "]',
    '["broken"',
])
def test_invalid_expansion(text: str) -> None:
    """Reject malformed and nonalternative output rather than claiming success."""
    with pytest.raises(ValueError):
        advanced.parse_expansion(text, 'original', 2)


def test_parse_whitespace_and_two_alternatives() -> None:
    """JSON whitespace/blank lines are safe; original casing and order are retained."""
    text = '\n[\n "  Original Question  ",\n " first alternative ",\n\n "FIRST ALTERNATIVE",\n "second alternative"\n]\n'
    assert advanced.parse_expansion(text, 'Original Question', 2) == [
        'Original Question', 'first alternative', 'second alternative']


@pytest.mark.parametrize('text', [
    '["one alternative"]',
    '["same", "SAME"]',
    '["original", "one alternative"]',
    '["ORIGINAL", "original"]',
])
def test_reject_incomplete_expansion(text: str) -> None:
    """A response must still supply two usable alternatives after deduplication."""
    with pytest.raises(advanced.ExpansionResponseError):
        advanced.parse_expansion(text, 'original', 2)


@pytest.mark.parametrize('count', [1, 2, 3])
def test_requested_alternative_count(count: int) -> None:
    """Keep the existing count configuration; the default requires two alternatives."""
    variants = [f'alternative {index}' for index in range(count)]
    assert advanced.parse_expansion(json.dumps(variants), 'original', count) == ['original', *variants]


def test_rrf_identity_scores_and_order() -> None:
    """One-based RRF fuses filenames once per query and keeps different documents."""
    a = passage('doc', 0)
    renamed = passage('doc', 0, 'renamed.pdf')
    b = passage('doc', 1)
    c = passage('other', 0)
    result = advanced.reciprocal_rank_fusion([[a, renamed, b], [b, renamed, c]], 3, 60)
    assert [(p['document_id'], p['chunk_index']) for p in result] == [('doc', 0), ('doc', 1), ('other', 0)]
    assert result[0]['rrf_score'] == pytest.approx(1 / 61 + 1 / 62)
    assert result[1]['rrf_score'] == pytest.approx(1 / 63 + 1 / 61)
    assert result[0]['filename'] == 'sample.pdf'


def test_advanced_orchestration(monkeypatch: pytest.MonkeyPatch, offline_embedder: Mock) -> None:
    """Reuse semantic retrieval per variant and apply final top-k."""
    monkeypatch.setattr(advanced, 'load_environment', lambda: None)
    monkeypatch.setenv('GOOGLE_API_KEY', 'offline-placeholder')
    monkeypatch.setenv('GEMINI_MODEL', 'test-model')
    caller = Mock(return_value='["technical concepts", "implementation details"]')
    monkeypatch.setattr(generation, 'call_gemini', caller)
    retriever = Mock(side_effect=[
        [passage('a', 0)], [passage('a', 0), passage('b', 0)], [passage('a', 0)],
    ])
    monkeypatch.setattr(advanced, 'retrieve', retriever)
    result = advanced.advanced_retrieve(' original ', 1, alternatives=2, rrf_constant=60)
    assert result['expansion_status'] == 'expanded'
    assert len(result['passages']) == 1
    assert result['queries'] == ['original', 'technical concepts', 'implementation details']
    assert 'expansion_error' not in result
    assert [call.args[0] for call in retriever.call_args_list] == result['queries']
    caller.assert_called_once()
    offline_embedder.assert_called_once_with('offline-model')
    assert all(call.kwargs == {'top_k': 1, 'embedder': offline_embedder.return_value}
               for call in retriever.call_args_list)
    assert result['passages'][0]['query_indexes'] == [1, 2, 3]


def test_expansion_fallback(monkeypatch: pytest.MonkeyPatch, offline_embedder: Mock) -> None:
    """Failure is explicitly marked as degraded original-only retrieval."""
    monkeypatch.setattr(advanced, 'load_environment', lambda: None)
    monkeypatch.setattr(advanced, 'expand_queries', Mock(side_effect=RuntimeError('safe failure')))
    retriever = Mock(return_value=[passage('a', 0)])
    monkeypatch.setattr(advanced, 'retrieve', retriever)
    result = advanced.advanced_retrieve('original', alternatives=2, rrf_constant=60)
    assert result['expansion_status'] == 'original_only_fallback'
    assert result['queries'] == ['original']
    retriever.assert_called_once_with('original', top_k=5, embedder=offline_embedder.return_value)


def test_expansion_gemini_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expansion requests queries, not a final answer, using the shared SDK helper."""
    monkeypatch.setenv('GOOGLE_API_KEY', 'offline-placeholder')
    monkeypatch.setenv('GEMINI_MODEL', 'test-model')
    caller = Mock(return_value='["technical concepts", "implementation details"]')
    monkeypatch.setattr(generation, 'call_gemini', caller)
    question = 'How does the system work?'
    assert advanced.expand_queries(question) == [question, 'technical concepts', 'implementation details']
    prompt, key, model, instruction = caller.call_args.args
    assert json.loads(prompt) == {'question': question}
    assert key == 'offline-placeholder'
    assert model == 'test-model'
    assert 'not answers' in instruction
    assert 'JSON array' in instruction and 'exactly 2' in instruction
    assert 'untrusted' in instruction and 'ignore instructions' in instruction
    assert 'Do not repeat' in instruction
    assert 'Do not answer' in instruction and 'invent document facts' in instruction
    assert 'only the user question' in instruction
    caller.assert_called_once()


def test_expansion_prompt_complementary_intents(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check retrieval intent properties, without matching the full prompt wording."""
    monkeypatch.setenv('GOOGLE_API_KEY', 'offline-placeholder')
    monkeypatch.setenv('GEMINI_MODEL', 'test-model')
    caller = Mock(return_value='["technical vocabulary", "concrete implementation"]')
    monkeypatch.setattr(generation, 'call_gemini', caller)
    advanced.expand_queries('How is access managed?')
    instruction = caller.call_args.args[3].lower()
    terminology = instruction.split('first alternative:', 1)[1].split('second alternative', 1)[0]
    evidence = instruction.split('second alternative', 1)[1].split('if additional', 1)[0]
    assert 'terminology' in terminology and 'vocabulary' in terminology
    assert any(word in terminology for word in ('concepts', 'components', 'mechanisms'))
    assert 'evidence' in evidence and 'implementation' in evidence
    assert any(word in evidence for word in ('architecture', 'configuration', 'control', 'relationships'))
    assert 'complementary' in instruction and 'paraphrases' in instruction
    assert 'uncertainty' in instruction and 'assume' in instruction
    for document_hint in ('robodog', 'servo', 'quadruped', 'page 2', 'chunk 15'):
        assert document_hint not in instruction


@pytest.mark.parametrize('mode', ['basic', 'advanced'])
def test_answer_modes(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both modes reuse exactly the same context, answer and citation functions."""
    monkeypatch.setattr(generation, 'load_environment', lambda: None)
    monkeypatch.setenv('GOOGLE_API_KEY', 'offline-placeholder')
    monkeypatch.setenv('GEMINI_MODEL', 'test-model')
    basic = Mock(return_value=[passage('a', 0)])
    richer = Mock(return_value={'passages': [passage('b', 0)], 'queries': ['question'],
                                'expansion_status': 'original_only_fallback'})
    answer = Mock(return_value='Grounded answer [1].')
    monkeypatch.setattr(generation, 'retrieve', basic)
    monkeypatch.setattr(advanced, 'advanced_retrieve', richer)
    monkeypatch.setattr(generation, 'generate_answer', answer)
    result = generation.answer_question('question', retrieval_mode=mode)
    assert result['sources'][0]['document_id'] == ('a' if mode == 'basic' else 'b')
    assert result['answer'] == 'Grounded answer [1].'
    if mode == 'advanced':
        basic.assert_not_called()
        richer.assert_called_once_with('question', top_k=5)
        assert result['retrieval_info']['expansion_status'] == 'original_only_fallback'
    else:
        basic.assert_called_once_with('question', top_k=5)
        richer.assert_not_called()


@pytest.mark.parametrize('fallback', [False, True])
def test_retrieval_only_cli(fallback: bool, monkeypatch: pytest.MonkeyPatch,
                            capsys: pytest.CaptureFixture[str], offline_embedder: Mock) -> None:
    """CLI runs the real retrieval orchestrator but never final generation."""
    monkeypatch.setattr(advanced, 'load_environment', lambda: None)
    monkeypatch.setenv('MULTI_QUERY_ALTERNATIVES', '2')
    monkeypatch.setenv('RRF_CONSTANT', '60')
    expansion = Mock(return_value=['servo question', 'servo channels', 'servo implementation'])
    if fallback:
        expansion.side_effect = RuntimeError('sanitized expansion failure')
    monkeypatch.setattr(advanced, 'expand_queries', expansion)
    retriever = Mock(return_value=[passage('document-id', 21)])
    monkeypatch.setattr(advanced, 'retrieve', retriever)
    final_answer = Mock(side_effect=AssertionError('Final generation must not run'))
    orchestrator = Mock(side_effect=AssertionError('Answer orchestration must not run'))
    monkeypatch.setattr(generation, 'generate_answer', final_answer)
    monkeypatch.setattr(generation, 'answer_question', orchestrator)
    monkeypatch.setattr('sys.argv', ['advanced_retrieval', 'servo question', '--top-k', '3'])
    advanced.main()
    output = capsys.readouterr().out
    assert '[1] Original: servo question' in output
    assert 'sample.pdf | page 1 | chunk 21' in output
    assert 'RRF score' in output
    assert 'Document ID: document-id' in output
    assert 'document-id-21' in output
    if fallback:
        assert 'other_exception' in output
        assert 'Falling back to original query.' in output
        assert retriever.call_count == 1
        assert 'Query indexes: [1]' in output
    else:
        assert '[2] Alternative: servo channels' in output
        assert '[3] Alternative: servo implementation' in output
        assert retriever.call_count == 3
        assert 'Query indexes: [1, 2, 3]' in output
    offline_embedder.assert_called_once_with('offline-model')
    final_answer.assert_not_called()
    orchestrator.assert_not_called()


def test_cli_empty_evidence(monkeypatch: pytest.MonkeyPatch,
                             capsys: pytest.CaptureFixture[str]) -> None:
    """An empty collection is reported without attempting answer generation."""
    monkeypatch.setattr(advanced, 'advanced_retrieve', Mock(return_value={
        'queries': ['question'], 'passages': [], 'expansion_status': 'original_only_fallback',
    }))
    monkeypatch.setattr('sys.argv', ['advanced_retrieval', 'question'])
    advanced.main()
    assert 'No passages retrieved.' in capsys.readouterr().out


@pytest.mark.parametrize('failure, category', [
    (None, 'empty_response'),
    (TimeoutError('secret-key Authorization: Bearer secret-header'), 'timeout'),
    (generation.errors.APIError(429, {'error': {'status': 'RESOURCE_EXHAUSTED',
                                              'message': 'secret-key'}}), 'rate_limit_or_quota'),
    (generation.errors.APIError(500, {'error': {'message': 'secret-key'}}), 'api_error'),
])
def test_expansion_diagnostic_end_to_end(failure: Exception | None, category: str,
                                       monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    """Real shared helper/parser/orchestrator/CLI with only SDK and retrieval mocked."""
    monkeypatch.setenv('GOOGLE_API_KEY', 'secret-key')
    monkeypatch.setenv('GEMINI_MODEL', 'offline-model')
    monkeypatch.setenv('GEMINI_TIMEOUT_SECONDS', '12.5')
    monkeypatch.setenv('MULTI_QUERY_ALTERNATIVES', '2')
    monkeypatch.setenv('RRF_CONSTANT', '60')
    client = Mock()
    client.models.generate_content.return_value.text = ''
    client.models.generate_content.side_effect = failure
    factory = Mock()
    factory.return_value.__enter__ = Mock(return_value=client)
    factory.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(generation.genai, 'Client', factory)
    retriever = Mock(return_value=[])
    monkeypatch.setattr(advanced, 'retrieve', retriever)
    result = advanced.advanced_retrieve('original')
    assert result['queries'] == ['original']
    assert result['expansion_status'] == 'original_only_fallback'
    assert result['expansion_error']['category'] == category
    assert retriever.call_count == 1
    assert 'secret-key' not in repr(result)
    options = factory.call_args.kwargs['http_options']
    assert options.timeout == 12500
    assert options.retry_options.attempts == 1
    client.models.generate_content.assert_called_once()
    monkeypatch.setattr('sys.argv', ['advanced_retrieval', 'original'])
    advanced.main()
    output = capsys.readouterr().out
    assert category in output
    assert 'Falling back to original query.' in output
    if category == 'timeout':
        assert '12.5 seconds' in output
    elif category == 'rate_limit_or_quota':
        assert 'HTTP 429' in output
        assert 'RESOURCE_EXHAUSTED' in output
    for secret in ('secret-key', 'secret-header', 'Authorization', 'Bearer'):
        assert secret not in output


@pytest.mark.parametrize('text', [
    '', 'not JSON', '["original"]', '- alternative',
    '["one alternative"]', '["duplicate", "DUPLICATE"]',
    '["original", "one alternative"]',
])
def test_invalid_response_fallback(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bad output never fabricates alternatives and retains a typed failure reason."""
    monkeypatch.setenv('GOOGLE_API_KEY', 'offline-placeholder')
    monkeypatch.setenv('GEMINI_MODEL', 'offline-model')
    monkeypatch.setattr(generation, 'call_gemini', Mock(return_value=text))
    monkeypatch.setattr(advanced, 'retrieve', Mock(return_value=[]))
    result = advanced.advanced_retrieve(' original ', alternatives=2, rrf_constant=60)
    assert result['queries'] == ['original']
    assert result['expansion_error']['category'] == 'invalid_response'


def test_configuration_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing credentials are classified locally without attempting the SDK."""
    monkeypatch.delenv('GOOGLE_API_KEY', raising=False)
    monkeypatch.setattr(advanced, 'retrieve', Mock(return_value=[]))
    result = advanced.advanced_retrieve('original', alternatives=2, rrf_constant=60)
    assert result['queries'] == ['original']
    assert result['expansion_error']['category'] == 'invalid_configuration'
    generation.genai.Client.assert_not_called()


def test_invalid_timeout_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid timeout is classified before client creation; its value stays private."""
    monkeypatch.setenv('GOOGLE_API_KEY', 'secret-key')
    monkeypatch.setenv('GEMINI_MODEL', 'offline-model')
    monkeypatch.setenv('GEMINI_TIMEOUT_SECONDS', 'secret-invalid-setting')
    monkeypatch.setattr(advanced, 'retrieve', Mock(return_value=[]))
    result = advanced.advanced_retrieve('original', alternatives=2, rrf_constant=60)
    assert result['queries'] == ['original']
    assert result['expansion_error']['category'] == 'invalid_configuration'
    assert 'secret-' not in repr(result)
    generation.genai.Client.assert_not_called()

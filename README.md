# Advanced RAG Document Intelligence System with MCP

## Phase 1A: local PDF ingestion and indexing

This foundation extracts text from PDFs, splits pages, computes local embeddings,
and persists chunks in ChromaDB. Phase 1B adds semantic passage retrieval.
Phase 1C adds grounded Gemini answers. Phase 2 adds a Streamlit document QA interface.
Phase 3 adds a local stdio MCP server. FastAPI remains reserved for a later phase.
All code was written independently; no reference repository code was copied.

Target: Python 3.11 or newer. Dependencies use bounded ranges plus an exact MCP
SDK pin, not a verified lockfile. See Phase 3 for current setup and test status.

## Manual commands (PowerShell)

Run from `advanced-rag-mcp-assistant` with your existing environment activated.
Explicit interpreter paths keep all commands inside the project environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -v
```

Place a text-based PDF at `data/sample.pdf`, then run:

```powershell
.\.venv\Scripts\python.exe -m app.rag.pipeline ".\data\sample.pdf"
```

Success prints the number of nonempty pages and indexed chunks. Repeat the same
command to upsert the same chunks without duplicating identical records.
Tests run offline and do not load models or call any API. The indexing command
downloads model weights on first use; later use can use the local cache.
Embedding computation runs locally on CPU and requires no API key.

## Configuration

Defaults work without editing `.env`. `.env.example` lists optional settings.
The application loads project `.env` only at runtime; existing shell variables
take priority. Never commit secrets. The existing `.env` was not inspected or edited.

| Variable | Default | Purpose |
| --- | --- | --- |
| CHUNK_SIZE | 800 | Maximum chunk length in characters |
| CHUNK_OVERLAP | 100 | Target overlap in characters |
| EMBEDDING_MODEL | sentence-transformers/all-MiniLM-L6-v2 | Local model name/path |
| CHROMA_PERSIST_DIRECTORY | chroma_db | Storage directory, relative to project root |
| CHROMA_COLLECTION | phase1_documents | Collection for this indexing experiment |

Overlap must be at least zero and smaller than chunk size. Recursive splitting
can produce less than the target overlap at natural boundaries. Model token limits
can truncate unusually dense chunks; character counts are not token counts.

## Files and functions

| File | Responsibility |
| --- | --- |
| app/__init__.py | Marks the application package; no initialization logic |
| app/rag/__init__.py | Marks the RAG package; no initialization logic |
| app/rag/ingestion.py | `load_pdf(path)` validates the path, hashes PDF bytes, extracts nonempty pages, rejects encrypted or textless files |
| app/rag/chunking.py | `chunk_pages(pages, chunk_size=800, chunk_overlap=100)` validates settings, splits pages and adds offsets/indices |
| app/rag/embeddings.py | `create_embedder(model_name)` loads a CPU model; `embed_texts(model, texts)` returns normalized float vectors |
| app/rag/vector_store.py | `store_chunks(chunks, vectors, persist_directory, collection_name, model_name)` validates vector count/model identity and batch-upserts chunks; returns the count |
| app/rag/pipeline.py | `index_pdf(path)` reads runtime configuration and coordinates indexing; `main()` handles command-line arguments and summaries |
| app/rag/retrieval.py | `retrieve(query, top_k=5)` returns structured ranked passages; `main()` provides a search CLI |
| app/rag/config.py | Shared environment loading, model name and storage settings for indexing/retrieval |
| tests/test_retrieval.py | Temporary real Chroma searches with mocked model loading/encoding; no model downloads or API calls |
| app/rag/generation.py | Grounded Gemini orchestration, numbered source dictionaries and answer CLI |
| tests/test_generation.py | Offline mocked retrieval/SDK tests for grounding, citations and errors |
| frontend/streamlit_app.py | Phase 2 upload, indexing, question answering and source display |
| frontend/ui_helpers.py | Safe upload names and local PDF persistence |
| tests/test_ui_helpers.py | Offline upload validation and persistence tests |
| tests/__init__.py | Marks the tests package |
| tests/test_ingestion.py | Real generated PDFs test text, provenance, content IDs, blank/missing/corrupt/encrypted input; `write_pdf()` builds offline fixtures |
| tests/test_chunking.py | Tests defaults, custom overlap, text reconstruction, page separation, metadata and invalid settings |
| data/.gitkeep | Keeps the initially empty input directory in Git |
| .env.example | Optional configuration template without secrets |
| requirements.txt | RAG dependencies, Google Gen AI SDK, Streamlit, official MCP SDK 2.3.0, and pytest; no FastAPI dependency |
| README.md | Setup, commands, design and limitations |

Test functions each describe their expected behavior in their docstrings. They
are executed by pytest, not called by application code.

## Classes and constructors

No custom runtime classes or `__init__` constructors are defined. `RetrievalResult`,
`SourceCitation` and `AnswerResult` are TypedDict schemas for plain result
dictionaries, not runtime validation classes.
`__init__.py` files mark
packages and are different from a class's `__init__` method. Library objects used:

- `Path(path)` represents a filesystem path.
- `PdfReader(stream)` opens a PDF for page extraction; the file stays open until extraction finishes.
- `Document(page_content=..., metadata=...)` carries page/chunk text and provenance.
- `RecursiveCharacterTextSplitter(...)` sets chunk length, overlap and offset tracking.
- `SentenceTransformer(model_name, device="cpu")` loads local embedding computation.
- `chromadb.PersistentClient(path=...)` opens or creates the persistent database;
  `get_or_create_collection(...)` obtains a collection without an automatic embedding function.
- `ArgumentParser(...)` defines the PDF indexing command.
- Tests use `PdfWriter()` and PDF dictionary/stream objects to build tiny fixtures;
  these are not extra application abstractions.

## Data flow

```text
PDF path
  -> load_pdf: one Document per nonempty page
  -> chunk_pages: smaller Documents, with copied page metadata
  -> embed_texts: normalized vector for each chunk
  -> store_chunks: text + vector + metadata in persistent ChromaDB
```

`document_id` is the SHA-256 hash of PDF bytes: identical bytes retain the same
ID, and changed bytes get another ID. Metadata includes `filename`, one-based
`page_number`, `document_id`, `start_index` and zero-based `chunk_index`.
Pages do not merge across boundaries. Blank pages are skipped without renumbering.

Chroma persists writes automatically. A model-name guard prevents mixing named
models in one collection. Replacing weights at the same model path is not detected.
Changing PDFs or chunk settings does not remove older records: choose a fresh
collection for a new experiment. Writes are batched, not transactional across an
entire PDF; retry identical input after an interrupted write.

No OCR is provided. Indexing/retrieval keep PDFs, chunks, vectors and model caches
local; Phase 1C sends the question and selected passages/metadata to Google Gemini.
Initial dependency/model downloads require network access. `data/` is not currently ignored:
do not commit private PDFs. The existing `.gitignore` remains unchanged.

API references: [recursive splitter](https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter),
[SentenceTransformer](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html),
and [Chroma usage](https://github.com/chroma-core/docs/blob/main/docs/usage-guide.md).

## Phase 1B: semantic retrieval

Phase 1A was confirmed working by the user: four nonempty pages, 38 indexed
chunks and persisted embeddings. Phase 1B has not been executed by the assistant.
No new dependencies were added.

Run manually from the project directory:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\python.exe -m app.rag.retrieval "What are the main ideas in this document?"
.\.venv\Scripts\python.exe -m app.rag.retrieval "What are the main ideas in this document?" --top-k 3
.\.venv\Scripts\python.exe -m app.rag.retrieval "What are the main ideas in this document?" --top-k 10
```

Search covers the configured collection, including any other indexed PDFs; it
does not automatically filter to sample.pdf. No reindexing is needed for the
existing Phase 1A collection with matching embedding-model metadata.

### Functions and return values

- `config.load_environment() -> None`: loads optional runtime .env values, retaining shell overrides.
- `config.get_model_name() -> str`: returns the configured model or the original MiniLM default.
- `config.get_storage_settings() -> tuple[Path, str]`: returns the absolute database directory and collection name.
- `vector_store.get_chroma_client(persist_directory: str) -> ClientAPI`: opens the shared persistent client. Indexing and search both use it.
- `retrieval.retrieve(query: str, top_k: int = 5) -> list[RetrievalResult]`: validates inputs, opens the existing collection, checks the model name, embeds the stripped query and returns ranked dictionaries. Each has `text`, `filename`, `page_number`, `document_id`, `chunk_index`, and `distance`. Empty collections return an empty list; missing stores/collections, invalid limits/queries and model mismatches raise useful errors.
- `retrieval.main() -> None`: parses the quoted query and optional `--top-k`, prints ranked passages or a readable error, and exits with a failure status for errors.
- Tests: `search_store` isolates configuration and substitutes model functions; `seed_passages` indexes known vectors. Test functions cover ranking/distances, provenance, embedding calls, default/custom/oversized limits, invalid queries/limits, missing/empty stores, model guards and CLI output.

### Query embedding and ranking

The query uses the existing `create_embedder` CPU loader and `embed_texts`
normalized encoding, exactly as indexing does. Search checks `embedding_model`
on the collection before encoding; a mismatch is rejected rather than mixing
incompatible vector spaces. The original Phase 1A metadata records only the model
name: changed model weights or package behavior cannot be detected automatically.
Keep the same local model/cache and environment for reproducibility.

Semantic similarity compares vectors representing meaning, so matching passages
need not contain the query's exact words. Top-k selects up to k nearest stored
vectors. Retrieval clamps k to the collection count and preserves Chroma's returned
order, including its handling of ties. Chroma's approximate nearest-neighbor index
does not guarantee an exhaustive exact search.

The original collection uses Chroma's default squared L2 distance: the sum of
squared differences between vector coordinates. Lower is closer; it is not a
confidence percentage. With normalized vectors, squared L2 equals
`2 * (1 - cosine_similarity)`, so it ranks equivalently to cosine similarity.
The returned distance is always the raw Chroma value; a collection configured
with another metric would have different distance semantics.

### Provenance and constructors

PDF extraction attaches filename, original one-based page number and PDF-byte
SHA-256 document ID to each page. Chunking copies those fields and adds a zero-based
chunk index plus character offset. Indexing stores this metadata alongside vectors
and text. Retrieval returns the stored source fields without rereading the PDF.

`RetrievalResult(TypedDict)` describes dictionary keys for type checkers. It has
no custom constructor or methods; `RetrievalResult(...)` creates a normal dict.
No new application class with an `__init__` is needed. Search reuses the existing
model, Chroma and argparse constructors. `get_collection(..., embedding_function=None)`
opens the existing collection without creating one or embedding query text itself;
the query supplies explicit locally computed vectors.

The assistant inspected source files only; it did not run Python, install packages,
read .env, change .venv, or access/modify the reference repository for Phase 1B.

## Phase 1C: grounded Gemini answer generation

The user verified Phases 1A/1B on Python 3.11.9: 27 tests passed in 16.65 seconds,
four nonempty PDF pages, 38 indexed chunks and successful real semantic retrieval.
Phase 1C has not been executed or tested by the assistant.

```text
Question -> retrieve(question, top_k) -> numbered context + trusted source list
         -> Gemini with grounding system instruction -> answer + source list
```

### SDK, environment and manual commands

Added `google-genai>=3,<4`, the current official Google Gen AI Python SDK, using
the documented `client.models.generate_content(...)` interface. The deprecated
`google-generativeai` package is not used. SDK reference:
[Google Gen AI SDK](https://pypi.org/project/google-genai/).

Set `GOOGLE_API_KEY` privately in your existing environment or local `.env`.
The assistant never inspects or edits that file. Runtime code calls the shared
`load_environment()` loader, then reads `os.getenv("GOOGLE_API_KEY")` and passes
the value explicitly to the client. It never falls back to `GEMINI_API_KEY`,
prints the key, or includes it in the prompt. Existing shell values take precedence.
The `.env.example` key is blank; do not overwrite your existing `.env` with it.

`GEMINI_MODEL` controls the answer model (default `gemini-4-hydrogen`, matching
the current official SDK examples). This is independent of `EMBEDDING_MODEL`;
do not change the latter when selecting an answer model. Model access depends
on your Google account; configure another supported Gemini text model if needed.

`GEMINI_TIMEOUT_SECONDS` defaults to `30` and must be a positive finite number.
The SDK receives milliseconds through `HttpOptions(timeout=...)`; automatic retries
are disabled (`HttpRetryOptions(attempts=1)`). This is a transport request timeout,
not a deadline for local retrieval or a strict wall-clock limit for the entire CLI.
Timeout errors are reported without raw SDK details or credentials.

Run manually from `advanced-rag-mcp-assistant`, using the existing environment:

```powershell
# Install only the newly added direct dependency (and its dependencies):
.\.venv\Scripts\python.exe -m pip install "google-genai>=3,<4"

# Run all tests. Generation tests use a dummy key and mocked SDK, never a real request:
.\.venv\Scripts\python.exe -m pytest tests -v

# One real grounded query (requires your private GOOGLE_API_KEY):
.\.venv\Scripts\python.exe -m app.rag.generation "What are the main ideas in this document?"

# Use three retrieved passages:
.\.venv\Scripts\python.exe -m app.rag.generation "What are the main ideas in this document?" --top-k 3
```

No reindexing is required. This command sends retrieved passages to Gemini;
indexing and retrieval commands continue to work without a generation key.

### Functions, parameters and return values

- `build_context(passages: list[RetrievalResult]) -> tuple[str, list[SourceCitation]]`:
  assigns one-based source numbers in retrieval order and returns JSON context plus
  provenance dictionaries. Context includes source number, filename, page number,
  chunk index, document ID and passage text. It never asks Gemini for metadata.
- `generate_answer(question: str, context: str, api_key: str, model: str) -> str`:
  combines the question and context into JSON, passes them as SDK `contents` alongside
  a `GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION)`, and returns stripped `response.text`.
  A context-managed client closes resources after the request; no tools or web search
  are enabled. It validates `GEMINI_TIMEOUT_SECONDS` before creating the client.
  SDK/transport failures become a sanitized RuntimeError without raw request/error
  data or exception chaining. Empty/blocked output also raises a useful RuntimeError.
- `answer_question(question: str, top_k: int = 5) -> AnswerResult`: the public entry
  point validates input, reuses `retrieve()`, loads the key/model from environment,
  builds context, calls Gemini and returns `{"answer": str, "sources": [...]}`.
  Empty questions/invalid limits raise ValueError. No passages returns a local
  insufficient-information message with an empty source list and no API call/key
  requirement. If passages exist but the key is missing, it raises ValueError.
  Retrieval errors propagate; retrieval logic and embedding configuration are reused.
- `main() -> None`: parses question/`--top-k` and prints ANSWER and SOURCES.
  Errors produce a useful message and a nonzero exit status.
- Test fixture `mocked_rag(monkeypatch)` replaces environment loading, retrieval
  and the SDK client using a dummy key. Test functions verify retrieval calls,
  context/metadata, source mapping, grounding instructions, configured model,
  input validation, missing keys, no evidence, sanitized API/transport failures,
  blank responses, timeout settings/errors, JSON escaping and CLI output. No real
  Gemini call is made.

### Grounding and citations

The separate system instruction tells Gemini to answer only from context, treat
passages and metadata as untrusted data, ignore embedded instructions, avoid
outside knowledge, acknowledge unsupported questions and cite source numbers.
Question and passages are JSON-escaped to retain structural boundaries. These
instructions guide behavior; they do not mathematically guarantee factual grounding
or immunity to prompt injection.

`SourceCitation` has source number, filename, page number, chunk index and
document ID; `AnswerResult` contains answer text and a list of those dictionaries.
Both are TypedDicts with no custom constructors or `__init__` methods.
`genai.Client(api_key=...)` is the new SDK constructor and is used in a `with` block.

Source metadata comes directly from retrieval and is numbered by application code.
The `sources` list contains **all passages supplied to Gemini**, not a verified list
of claims or proof that every passage was used. Inline `[1]` references are requested
from the model but their factual support is not automatically validated in this
phase. If Gemini declines for insufficient context, the supplied source list still
identifies what evidence it received. No citation metadata is parsed from model text.

For a no-evidence query, the application returns:
`There is insufficient information in the indexed documents to answer this question.`
When passages exist but do not answer the question, Gemini is instructed to use
the same fallback. There is no answer cache, chat history, advanced retrieval,
Streamlit, MCP or FastAPI implementation in this phase.

## Phase 2: Streamlit document QA

```text
PDF Upload -> existing index_pdf() -> ChromaDB
Question -> existing answer_question() -> Retrieval -> Gemini -> Answer + Sources
```

Run manually from the project root with your existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\python.exe -m streamlit run frontend/streamlit_app.py
```

Streamlit is the only new direct dependency (`streamlit>=1.48,<2`).
The upload widget uses the documented multiple-file interface:
[Streamlit file uploader](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader).
No packages were installed and no Python or tests were executed by the assistant.

1. Select one or multiple PDFs in the sidebar and click **Index Documents**.
   Indexing shows progress and actual successful page/chunk counts. A failure on one
   document does not stop the remaining uploads. Text PDFs are required; no OCR is added.
2. Choose **Top-K passages**, enter a question, and press **Ask**. Existing indexed
   documents are searchable even if they were indexed before opening this interface.
3. Read the answer and numbered sources, including filename, page and chunk index.
   Expand a source to see its document ID. All returned sources retain their original
   numbers, including repeated references; no sources or distances are invented.

`GOOGLE_API_KEY` stays in your local `.env`, loaded by the existing backend.
The interface never reads the file itself or displays environment values or raw errors.
Generation uses the existing configured model, grounding instructions and transport
request timeout. Failure shows a friendly retry message without a traceback or fake
answer. The interface adds no unbounded retry loop. Local embedding/indexing can take
some time; the backend transport timeout is not a strict deadline for the entire UI action.

### UI files and helpers

- `frontend/streamlit_app.py`: `main() -> None` builds the wide page, upload/index
  controls, session state, question form, answer and sources. It calls `index_pdf(path)`
  once per new successful upload on an explicit button click, using its actual returned
  `pages` and `chunks`. It calls `answer_question(question, top_k=...)` unchanged.
- `frontend/ui_helpers.py`: `safe_pdf_name(filename: str) -> str` rejects paths and
  non-PDF extensions, replaces unsafe characters, limits the basename length and
  prefixes names to avoid Windows reserved devices. `save_uploaded_pdf(filename: str,
  data: bytes, directory: Path, content_type: str | None = None) -> Path` validates
  nonempty bytes, MIME type and PDF header, and saves under
  `uploads/<SHA256-of-bytes>/<safe-name>.pdf`. Exclusive creation prevents overwrites;
  an existing identical file is reused and conflicting bytes are rejected. Resolved
  destinations must remain under the upload root; symbolic links are rejected.
  Full PDF parsing is still performed by `load_pdf()` through the indexing pipeline.
- `tests/test_ui_helpers.py`: offline tests cover path rejection, filename sanitization,
  repeat persistence, differing document contents, conflicts, empty files, headers and
  MIME types. They do not import Streamlit or invoke the backend, downloads or APIs.

`uploads/` was already covered by `.gitignore`; PDFs are stored locally and not committed.
Citations show the sanitized stored basename, which may differ from the original name.
Uploads persist on disk until manually removed.

Session state tracks only uploads successfully indexed in that browser session and
keeps the latest successful question/answer across widget reruns. Indexing never runs
just because Streamlit reruns. A failed attempt is not marked successful and can be retried.
There is no conversational memory. All questions search the existing shared collection,
not just the currently selected uploads.

The sidebar remains a record of files checked in this session, not a full inventory.
On each explicit indexing click the backend checks persistent Chroma state, even if
that upload was seen in the current session. Widget reruns never trigger indexing.

## Persistent deduplication and advanced retrieval

Real testing found the same servo passages under both `sample.pdf` and
`document_sample.pdf`. Content identity must survive filename changes and restarts.
The same tests also showed that generic servo wording could miss useful passages,
while more document-aligned terms found them. Multi-query retrieval was added to
explore recall across wording differences. Improved accuracy has **not** been established;
compare modes on representative questions before drawing that conclusion.

### Persistent document identity

`index_pdf(path)` still extracts pages through `load_pdf()` and uses its SHA-256
`document_id`. Before chunking or loading embeddings, `indexed_document_chunks()`
filters the persistent collection by that ID. Existing complete documents return
`IndexResult` with `status='already_indexed'`; new documents return `status='indexed'`.
Both retain `pages` and `chunks`, and add `document_id`. A skipped result's chunk count
is the existing stored count, not newly created chunks. Streamlit distinguishes the
statuses and only totals newly indexed chunks.

The check uses Chroma's metadata filtering, not filenames or session state:
[Chroma collection API](https://github.com/chroma-core/chroma/blob/main/chromadb/api/models/Collection.py).
New chunk IDs exclude filenames. The first successful indexing supplies the retained
filename; subsequent renamed copies do not replace it. `expected_chunks` metadata
lets an incomplete new batch sequence be retried. Existing legacy records without
that field are treated as already indexed; their completeness cannot be inferred.
This does not migrate or remove historical duplicates or guarantee an atomic
multi-process indexing transaction. Use one indexer at a time for this local demo.
Changing chunk settings does not override a completed document; use a fresh collection
for a new chunking experiment. No embedding settings or basic retrieval logic changed.

### Safely rebuilding historical development data (manual only)

No existing Chroma data has been removed. Existing duplicates will remain in Basic
results until a clean reindex. Advanced fusion merges matching logical chunks, but
historical duplicates may still occupy per-query top-k slots.

The simplest reversible clean start is a fresh collection. Stop Streamlit, then in
the terminal used for both indexing and launching the UI run:

```powershell
$env:CHROMA_COLLECTION = 'deduplicated_documents_v1'
.\.venv\Scripts\python.exe -m app.rag.pipeline data/sample.pdf
.\.venv\Scripts\python.exe -m streamlit run frontend/streamlit_app.py
```

Reindex each desired PDF once into that collection. Keep the same collection setting
for subsequent commands; shell environment overrides local `.env`. To use the old
configuration again, remove the temporary shell override:

```powershell
Remove-Item Env:CHROMA_COLLECTION
```

This retains the old collection as a backup. For a full directory reset instead,
stop all indexing/UI processes and manually rename the configured persistence
folder to a backup, then reindex. For the default directory only:

```powershell
Rename-Item -LiteralPath .\chroma_db -NewName chroma_db_backup_before_dedup
```

Use an unused backup name; confirm your configured directory before renaming.
Nothing in the application deletes or migrates the old database automatically.

### Basic versus advanced

```text
Basic:    Question -> single dense retrieval -> context -> Gemini -> citations
Advanced: Question -> query expansion -> multiple dense searches
                   -> Reciprocal Rank Fusion -> fused context -> Gemini -> citations
```

`answer_question(question, top_k=5, retrieval_mode='basic')` remains backward compatible.
Choose `'advanced'` to use the separate advanced module. Both modes reuse the same
`build_context()`, grounding instructions, generation and trusted citation metadata.
The Streamlit sidebar offers **Basic** or **Advanced (Multi-Query + RRF)** and keeps
Top-K. The generation CLI supports `--retrieval-mode basic|advanced`.

New functions in `advanced_retrieval.py`:

- `positive_integer(value, name)` validates integer controls without accepting booleans.
- `parse_expansion(text, question, alternatives)` parses a strict JSON array of nonempty
  strings, retains the original question first and removes case-insensitive duplicates.
  Malformed output or no new query is considered expansion failure.
- `expand_queries(question, alternatives=2)` asks Gemini for search reformulations only,
  never an answer. It uses the unchanged key/model settings and shared `call_gemini()`.
- `reciprocal_rank_fusion(rankings, top_k=5, rrf_constant=60)` merges each chunk by
  `(document_id, chunk_index)`. Each query contributes `1 / (rrf_constant + rank)`
  using **one-based** ranks. A repeated chunk within one ranking contributes only at
  its first occurrence. First encounter breaks equal-score ties and supplies metadata.
  Scores are ranking signals, not probabilities or confidence estimates. The retained
  Chroma distance belongs to the first contributing search, not to the fused ranking.
- `advanced_retrieve(question, top_k=5, alternatives=None, rrf_constant=None)` orchestrates
  expansion, calls existing `retrieve()` once per query and returns `AdvancedResult`:
  `passages`, `queries`, and `expansion_status`. `top_k` limits both each search and
  final evidence size; `rrf_constant` is an independent scoring constant.

`MULTI_QUERY_ALTERNATIVES` defaults to 2 (positive integer, at most 5);
`RRF_CONSTANT` defaults to 60 (positive integer). Examples are in `.env.example`;
the real `.env` was not inspected or changed. No new packages are required.
`FusedPassage` and `AdvancedResult` are TypedDicts without custom constructors.

The generation transport was extracted to `call_gemini(prompt, api_key, model,
system_instruction)`, preserving the configured timeout, no automatic retries,
and sanitized errors. Expansion errors yield `expansion_status='original_only_fallback'`
and search only the original query. This is explicitly shown in Streamlit/CLI and
exposed as optional `AnswerResult.retrieval_info`; it is not claimed as successful
multi-query expansion. Retrieval failures propagate. Final Gemini generation failures
still show the existing friendly error; no alternative queries or answers are fabricated.
Advanced mode normally makes one expansion request plus one final answer request, so
latency/cost may increase. Each request has the existing transport timeout; this is not
a single overall wall-clock deadline for the complete pipeline.

### Manual verification

No dependencies changed. No installation is required if the verified environment is current.

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\python.exe -m app.rag.pipeline data/sample.pdf
# Repeat to verify already_indexed (also try a byte-identical renamed PDF):
.\.venv\Scripts\python.exe -m app.rag.pipeline data/sample.pdf
.\.venv\Scripts\python.exe -m app.rag.generation "How are the servos used in the quadruped robot?" --top-k 5 --retrieval-mode basic
.\.venv\Scripts\python.exe -m app.rag.generation "How are the servos used in the quadruped robot?" --top-k 5 --retrieval-mode advanced
.\.venv\Scripts\python.exe -m streamlit run frontend/streamlit_app.py
```

New offline tests in `test_indexing_deduplication.py` use temporary Chroma storage,
mocked page extraction and deterministic embedding doubles. They cover repeated files,
renamed identical bytes, different content, compatible result counts, and incomplete
batch detection. Existing ingestion and upload helper tests remain unchanged.
`test_advanced_retrieval.py` tests strict expansion parsing, original-query retention,
fusion scores, identities, ranking, per-query retrieval, explicit failure fallback,
mocked Gemini expansion, and both answer modes. No test requests Gemini or downloads
an embedding model. The assistant has not executed Python or any tests.

### Retrieval-only advanced diagnostics

Evaluate retrieval independently of final LLM answer reliability:

```powershell
.\.venv\Scripts\python.exe -m app.rag.advanced_retrieval "How are the servos used in the quadruped robot?" --top-k 5
```

This performs Gemini query expansion, per-query semantic searches and unchanged
one-based RRF, but **does not generate a final answer**. It prints the original and
alternative queries, then fused ranks, filenames, pages, chunk indexes, shortened
document IDs, RRF scores, one-based contributing query indexes and short text previews.
An expansion failure is explicitly reported as degraded original-query-only retrieval.
Expansion still uses Gemini and the existing timeout; the command is not fully offline.
Query output is printed after retrieval completes; it may first pause for expansion
or model loading. Compare the resulting page/chunk references with known useful passages.

Previously each `retrieve()` constructed MiniLM independently. With the original plus
two alternatives, this loaded weights three times. `retrieve(query, top_k=5, *,
embedder=None)` now optionally accepts a model using the configured indexing model.
Omitting it preserves existing behavior. Each advanced operation creates that configured
embedder once and passes the same instance into every search. There is no global model
cache, and collection model checks, normalized encoding, distances and ranking stay
unchanged. RRF now records contributing `query_indexes` without changing its scores.
An advanced call loads its model once even if the collection is empty; basic retrieval
still returns early for empty collections without loading a model.

Offline tests cover shared model injection, unchanged basic search/rankings, one loader
call per advanced operation, diagnostic CLI output, original-only fallback, and absence
of final answer calls. Run manually:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

The assistant did not run Python or tests. Gemini timeout and final generation are unchanged.

## Phase 3: local MCP server

The official MCP Python SDK v2 is pinned to `mcp==2.3.0`. This integration uses
`MCPServer` from `mcp.server`, not the v1 `FastMCP` import or the separate
`fastmcp` package. Python 3.11+ remains the project target.

The server exposes exactly three tools:

| Tool | Inputs | Structured output |
| --- | --- | --- |
| `search_documents` | `query`, `top_k=5`, `retrieval_mode="basic"` | `passages`; advanced mode also returns `queries`, `expansion_status` and optional `expansion_error` |
| `answer_question` | `question`, `top_k=5`, `retrieval_mode="basic"` | Existing `answer`, numbered `sources`, optional advanced `retrieval_info` |
| `list_documents` | None | `documents`, each with `document_id`, `filename`, `chunk_count` |

Both search and answer accept `basic` or `advanced`. Basic search calls the
existing `retrieve()` function; advanced search calls `advanced_retrieve()`.
Answering calls the existing `generation.answer_question()` pipeline, preserving
grounding, source metadata, Gemini timeout and fallback behavior. RRF scores and
distances are ranking signals, not confidence estimates. An empty collection
returns empty search/list results or the existing insufficient-information answer.

`document_catalog.list_indexed_documents()` opens the configured existing
collection with `embedding_function=None` and reads only IDs and metadata in
batches of 256. It groups by content-based `document_id`, not filename. If several
stored filenames share an ID, the lexicographically first name is representative.
`chunk_count` counts stored records, including partial indexing; it does not certify
completion or report total PDF pages. Listing does not import the embedding or
Gemini backends, download models, create collections or index documents. Listing
assumes indexing is idle; concurrent writes can make an inventory inconsistent.
Missing storage/collections are errors, distinct from an existing empty collection.

All tools use existing configuration, including `CHROMA_PERSIST_DIRECTORY` and
`CHROMA_COLLECTION`; there is no hard-coded collection name. Keep the configuration
that selects your verified collection. The backend loads project `.env` at runtime
and preserves existing shell variables. Do not put credentials in client arguments
or tool inputs. No new credentials or MCP-specific environment variables are needed.

### Setup and stdio launch

The dependency entry is provided in `requirements.txt`; these commands are manual
setup instructions, not a claim that dependencies have been installed. Use a working
project environment and activate it before running these commands from the project
root. If `.venv` cannot find its base Python, repair that environment separately.

```powershell
# From the parent workspace, if needed:
Set-Location -LiteralPath .\advanced-rag-mcp-assistant
python -m pip install -r requirements.txt
python -B -m app.mcp_server
```

The server waits for an MCP client over stdin/stdout; there is no HTTP port or
interactive prompt. Normally the MCP host launches it as a subprocess. Configure
a host that supports stdio with the absolute path to the working environment's
`python.exe`, arguments `-B -m app.mcp_server`, and the project directory as its
working directory. Working-directory configuration is host-specific; if the host
does not support it, use a launcher that changes directory before running Python.
The Python environment must have the pinned SDK and the existing project dependencies.

Startup and listing defer backend/model imports. Basic search uses the existing
local embedding model; its first use may download weights if not already cached.
Advanced search additionally calls Gemini for expansion; answering calls Gemini
when passages exist. These runtime operations have the existing API/network needs.
The Streamlit application and its launch command are unchanged.

Backend exceptions are converted to fixed, safe MCP `ToolError` messages, without
raw exception strings, authorization headers or SDK tracebacks. Existing safe
expansion diagnostics remain available in successful advanced results. Empty input,
nonpositive/noninteger top-k (including booleans), and invalid modes are rejected.
Do not add `print()` calls to the server: stdout is reserved for MCP protocol data;
any future logging must use stderr and exclude secrets.

### MCP communication smoke test

Run from the project root with the prepared environment active. The smoke client
launches `app.mcp_server` with the same Python interpreter, `-B`, stdio transport,
and the project root as the subprocess working directory. It initializes the MCP
session, verifies exactly the three expected tools, and calls `list_documents`.

```powershell
python -m scripts.smoke_test_mcp
python -m scripts.smoke_test_mcp --search-query "How does the system work?"
python -m scripts.smoke_test_mcp --answer-question "How does the system work?"
```

Normal smoke tests do not call Gemini. `--search-query` opts into basic retrieval
with cached embeddings only; missing cached model files cause a failure rather
than a download. `--answer-question` explicitly opts into basic retrieval with
`top_k=5` and grounded answer generation, which may call Gemini. The script prints
the returned answer and source citations. Neither option enables query expansion.
Use `--timeout SECONDS` to change the overall smoke-test deadline (default 60),
without changing the existing Gemini request timeout or enabling retries.

A tool's completion PASS requires a successful MCP result and valid structured
content. Document entries require nonempty `document_id` and `filename` strings
and nonnegative integer `chunk_count`. Passages require nonempty `text`, `filename`
and `document_id`, positive integer `page_number`, and nonnegative integer
`chunk_index`. Answers require nonempty answer text and a sources list; every
citation requires nonempty `filename`/`document_id`, positive integer
`source_number`/`page_number`, and nonnegative integer `chunk_index`. Booleans,
numeric strings, missing fields and null entries are rejected. Empty document,
passage and source lists remain valid for no-evidence results.

Failures print FAIL and exit nonzero. Backend Gemini timeouts and API failures are
reported as sanitized MCP tool errors; the current server does not expose their
underlying category. Transport/deadline failures also terminate the test cleanly.
An end-to-end PASS is printed only after validation and subprocess cleanup finish.

### Offline tests

`tests/test_mcp_server.py` uses the real SDK's in-memory `Client` and mocks every
backend. It covers registration, schemas, basic/advanced search, citations, safe
fallback metadata, document listing, empty results, invalid input, backend failures
and explicit stdio selection. `tests/test_document_catalog.py` mocks Chroma and
environment loading to verify batching, configured collection selection, content
identity grouping, empty/missing storage and invalid metadata. Neither new test
module calls Gemini, downloads models or opens the project's Chroma database.

`tests/test_smoke_test_mcp.py` mocks the SDK transport/session and covers opt-in
answer behavior plus malformed and valid response payloads. These tests do not
start a server or call Gemini. Run this focused suite from the project root:

```powershell
python -B -m pytest -p no:cacheprovider tests/test_smoke_test_mcp.py -v
```

Run the complete suite in the working project environment:

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider tests -v
```

Implementation-time verification: the project `.venv` could not launch because its
base Python 3.11 executable was missing. The available Anaconda Python 3.13.9 ran
the full-suite command but pytest stopped during collection with eight errors
(missing `mcp`, `chromadb`, `langchain_core`, `google.genai` and `pypdf`). Thirteen
tests were collected; none executed. Four new Python files passed syntax parsing.
No dependencies were installed and `.venv` was not modified. This is not a passing
test result; rerun the complete suite in a working project environment.

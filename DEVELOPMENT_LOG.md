# Development Log — AI Customer Support Knowledge Assistant (RAG)

Running log of every phase: what was built, what was tested, what broke, what was decided.
All results below are from commands actually executed in this environment — no fabricated numbers.

---

## Phase 0 — Project Planning (2026-08-29)
Architecture, phase roadmap, tech stack, repo layout, knowledge-base design, evaluation
strategy, risks, and Definition of Done agreed with the user. Full autonomous execution
(Phases 1-18, no per-phase confirmation) approved by the user on 2026-08-29.

**Blocker flagged immediately**: no `GEMINI_API_KEY`/`OPENAI_API_KEY`/`GOOGLE_API_KEY` present
in the environment. Phases 1-7 do not require an LLM API key (local embeddings + FAISS only),
so execution proceeds through those first; the key is required starting Phase 8 (generation).

## Phase 1 — Repo Scaffolding (2026-08-29)
- Created `projects/RAG AI Knowledge Assistant/` as a new sibling project directory (separate
  from the Arabic NLP project and all other portfolio projects).
- Directory tree: `data/{raw/{policies,product,faq,troubleshooting,procedures},processed,evaluation}`,
  `notebooks/`, `src/{ingestion,chunking,embeddings,retrieval,generation,evaluation,utils}`,
  `app/`, `tests/`, `scripts/`.
- `git init` run.
- Files created: `requirements.txt`, `.gitignore`, `.env.example`, `LICENSE` (MIT), `__init__.py`
  in every `src` subpackage and `tests/`.
- Python virtual environment (`.venv`) created; dependencies installed successfully into `.venv`
  (langchain 0.3.27, faiss-cpu, sentence-transformers, streamlit, torch 2.13.0+cpu — CPU build is
  fine, no local LLM inference happens in this project). Verified by importing every core package.

## Phase 2 — Knowledge Base Authoring (2026-08-29)
Wrote 18 markdown documents for a fictional SaaS company, "CloudDesk" (a customer-support/
helpdesk platform), under `data/raw/{policies,product,faq,troubleshooting,procedures}/`:
- **Policies (7 files)**: refund_policy_v1 (deprecated), refund_policy_v2 (current — deliberately
  conflicting with v1: 14-day/no-usage-cap window superseded by 7-day/20%-usage-cap), cancellation,
  payment, account, escalation, privacy.
- **Product (4 files)**: plan_basic, plan_professional, plan_enterprise, features_and_usage_limits
  (comparison table).
- **FAQ (1 file)**: 18 Q&A pairs.
- **Troubleshooting (1 file)**: 5 sections (login, payment failure, account locked, connection,
  subscription issues).
- **Procedures (5 files, internal/agent-facing)**: refund, complaint escalation, technical
  escalation, customer verification, account recovery.

Each file has YAML frontmatter (`title`, `document_type`, `category`, `version`, `status`,
`last_updated`, etc.) so ingestion can attach real metadata, not inferred metadata. Deliberate
topical overlap was written in on purpose (refund info appears in the refund policy, cancellation
policy, FAQ, and refund procedure) to stress-test retrieval precision.

## Phase 3 — Ingestion Pipeline (2026-08-29)
Built `src/ingestion/loader.py` (splits each markdown file's frontmatter from its body, then
splits the body into one Document per `## `-headed section — not one Document per file — so
citations can be as precise as "Refund Policy v2 > Section 1" rather than just the whole
document) and `src/ingestion/cleaner.py` (whitespace/blank-line normalization only; markdown
structure like tables and headers is preserved deliberately since it carries meaning).

**Tested for real**: `load_knowledge_base()` run against all 18 files produced 98 section-level
Documents (all 18 sources present, no files dropped). One non-issue investigated and ruled out:
an em-dash in printed output showed as `�` in the Git Bash console — confirmed via a byte-level
check (writing to a UTF-8 file and reading it back) that this is a Windows console codepage
display limitation, not real data corruption; the actual string content is correct UTF-8.

## Phase 4 — Chunking Experiments (2026-08-29)
Built `src/chunking/chunker.py` (`ChunkConfig` + `chunk_documents`, wraps LangChain's
`RecursiveCharacterTextSplitter` and `CharacterTextSplitter`) and
`scripts/run_chunking_experiment.py`, which chunks the 98 section-Documents under each config,
embeds with a fixed small model (`all-MiniLM-L6-v2`, to isolate chunking as the only variable),
builds an in-memory FAISS index per config, and measures Recall@5 / Precision@5 against the 49/62
eval questions that have `expected_sources`.

**Real bug found and fixed during this phase**: the first run produced negative "relevance
scores" (e.g. -0.246 for an obviously correct match) via LangChain FAISS's
`similarity_search_with_relevance_scores`. Root-caused (not worked around) by inspecting
`langchain_community.vectorstores.faiss` source directly: for a `DistanceStrategy.COSINE` index,
`similarity_search_with_score` actually returns raw **squared L2 distance on normalized vectors**
(range 0-4), but the library's default `_cosine_relevance_score_fn` applies `1 - distance`, a
formula that assumes distance is already `1 - cosine_similarity` (range 0-2) — a real mismatch in
that library version. Verified the fix (`cosine_similarity = 1 - distance / 2`, derived from
`||a-b||^2 = 2 - 2*cos_sim` for unit vectors) with a 2-document sanity test before trusting it:
a relevant doc scored 0.7135, an irrelevant one -0.0887 — correct. Implemented as
`_cosine_similarity_search()` in `src/retrieval/retriever.py`, replacing the built-in method
everywhere in that module.

**Experiment results** (`data/processed/chunking_experiments/results.csv`, all 10 configs):

| config | strategy | chunk_size | overlap | num_chunks | recall@5 | precision@5 |
|---|---|---|---|---|---|---|
| recursive_300_45 | recursive | 300 | 45 | 139 | 0.9592 | 0.2408 |
| recursive_500_75 | recursive | 500 | 75 | 104 | 0.9592 | 0.2408 |
| recursive_800_120 | recursive | 800 | 120 | 99 | 0.9592 | 0.2408 |
| recursive_1200_180 | recursive | 1200 | 180 | 98 | 0.9592 | 0.2408 |
| fixed_500_75 | fixed | 500 | 75 | 103 | 0.9592 | 0.2408 |
| fixed_800_120 | fixed | 800 | 120 | 99 | 0.9592 | 0.2408 |
| fixed_1200_180 | fixed | 1200 | 180 | 98 | 0.9592 | 0.2408 |
| recursive_150_25 | recursive | 150 | 25 | 296 | 0.9524 | 0.2367 |
| fixed_150_25 | fixed | 150 | 25 | 231 | 0.9490 | 0.2367 |
| fixed_300_45 | fixed | 300 | 45 | 125 | 0.9490 | 0.2367 |

**Key finding**: the master-prompt-suggested sizes (500/800/1200) all tie because this knowledge
base's sections are naturally short (median 231 chars, 94.9% of sections <= 500 chars, verified by
direct measurement) — at those sizes, a "chunk" is almost always just one whole section, so the
comparison is vacuous until size drops low enough to actually fragment a section. Added 150 and
300 to the grid specifically to get a real signal: 150 measurably hurts recall (0.949-0.952 vs
0.959), confirming that splitting a coherent policy paragraph mid-thought loses retrievable
context. Precision@5 sits around 0.24 across the board, close to the ceiling for k=5 given most
eval questions have exactly 1 expected source (max possible precision@5 = 0.20 for those).

**Decision**: chose **recursive, chunk_size=300, chunk_overlap=45** — ties for the best Recall@5
while producing smaller, more citation-precise chunks than 500-1200 and clearly avoiding the
150-size degradation. This becomes the production chunking config for Phase 6 onward.

## Phase 5 — Embedding Model Experiments (2026-08-29)
Built `src/embeddings/embedder.py` (cached `HuggingFaceEmbeddings` wrapper, normalized
embeddings for cosine similarity) and `scripts/run_embedding_experiment.py`, which chunks the
corpus once with the Phase 4 winning config and compares 3 candidate models on Recall@5/
Precision@5, embedding dimension, and corpus embedding wall-clock time.

**Real results** (`data/processed/embedding_experiments/results.csv`, all models downloaded and
run live, no estimates):

| model | dim | recall@5 | precision@5 | corpus embed time |
|---|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | 384 | **0.9592** | 0.2408 | 1.11s |
| sentence-transformers/all-mpnet-base-v2 | 768 | 0.9388 | 0.2367 | 6.51s |
| BAAI/bge-small-en-v1.5 | 384 | 0.9184 | 0.2286 | 1.94s |

**Finding, stated honestly**: the smallest/fastest model won outright — `all-MiniLM-L6-v2` beat
both the larger `mpnet-base` (2x the dimensions, ~6x slower to embed) and `bge-small-en-v1.5`
despite BGE's reputation as a strong retrieval-focused model. Likely explanation: BGE models are
generally documented to perform best with an instruction-style query prefix (e.g. "Represent this
sentence for searching relevant passages:"), which was not applied here — noted as a limitation/
future-improvement rather than re-tuned away, since the goal was a fair head-to-head with default
usage of each model. This is a genuine example of "don't choose a model because it's popular" —
the measured evidence for this specific short-sentence customer-support corpus points to the
smallest model.

**Decision**: chose **sentence-transformers/all-MiniLM-L6-v2** (384-dim) as the production
embedding model — highest measured Recall@5, smallest index footprint, fastest to embed.
`.env.example` updated accordingly.

## Phase 6 — FAISS Vector Store (2026-08-29)
Built `src/retrieval/vector_store.py`: `build_index` (embed + `FAISS.from_documents`,
`DistanceStrategy.COSINE`), `save_index`/`load_index` (`save_local`/`load_local`,
`allow_dangerous_deserialization=True` — safe since it's our own locally-built index, not an
untrusted one), and `load_or_build_index` (the actual startup mechanism: reuse the persisted
index unless `rebuild=True` or none exists yet). `scripts/build_index.py` builds the production
index with the Phase 4/5 winning config.

**Tested for real**: `--rebuild` produced `data/processed/faiss_index/{index.faiss,index.pkl}`
with 139 vectors (matches the 139 chunks from the winning chunk config) in 6.84s. Running the
script again without `--rebuild` loaded the existing index in 4.83s without re-embedding
(verified by the vector count matching and no re-download log lines) — the persistence mechanism
works.

## Phase 7 — Retrieval + Top-K Experiment + Baseline vs Improved (2026-08-29)
Built `src/retrieval/retriever.py` with `similarity_topk` (baseline), `similarity_with_threshold`,
`mmr_topk`, `apply_version_preference` (drops a `status: deprecated` chunk when a `status:
current` chunk of the same `category` is already present), and `retrieve_improved` (bundles all
three). `scripts/run_retrieval_experiment.py` runs a Top-K sweep and a full ablation.

**Top-K sweep** (`data/processed/retrieval_experiments/topk_sweep.csv`), baseline similarity
search only:

| K | Recall@K | Precision@K |
|---|---|---|
| 3 | 0.9150 | 0.3673 |
| 5 | 0.9592 | 0.2408 |
| 10 | 0.9796 | 0.1245 |

Textbook tradeoff. K=5 (the configured default) is a reasonable balance; K=10 buys +2 points of
recall for a big precision hit, K=3 loses noticeably more recall than it gains in precision.

**Baseline vs improved ablation** (`data/processed/retrieval_experiments/baseline_vs_improved.csv`),
each retrieval-improvement component tested individually, not just as one bundle:

| strategy | Recall@5 | Precision@5 |
|---|---|---|
| baseline_topk | **0.9592** | 0.2408 |
| topk_plus_version_pref | 0.9490 | 0.2367 |
| threshold_only | 0.9388 | **0.2599** |
| mmr_only | 0.8741 | 0.2163 |
| full_combo (mmr+threshold+version_pref) | 0.8810 | 0.2435 |

**Honest finding**: none of the tested retrieval-improvement techniques beat plain baseline
Top-K on Recall@5 for this knowledge base. MMR actively hurts (it trades relevance for diversity,
but these questions are single-topic factual lookups that don't need diversity). The
threshold-only variant does improve precision but at a real recall cost. The version-preference
re-ranking *unconditionally* dropping deprecated-status chunks actually hurt recall on question
C002 ("I was told refunds used to have a 14-day window — is that still true?"), whose
`expected_sources` legitimately includes **both** `refund_policy_v1.md` and `refund_policy_v2.md`
— dropping v1 at the retrieval layer removes information a correct answer needs to reference (the
old rule) in order to say what changed.

**Root cause of the version-conflict question wrongly framed**: dropping the deprecated document
from *retrieval* is the wrong layer to solve "prefer the current version" — it destroys
information some questions legitimately need. The correct fix is at the **generation/prompt
layer**: retrieve both versions (baseline Top-K already does this — confirmed both v1 and v2
appear in the baseline results for C001/C002), and instruct the LLM via the system prompt to
treat `status: current` as authoritative and `status: deprecated` as historical-only context,
citing both when relevant. This is the document-versioning strategy actually implemented in
Phase 8, not retrieval-level filtering.

**Decision for the production system**: retrieval stays **plain baseline Top-K at K=5** (best
measured Recall@5, and the simplest option — no unproven complexity added). `apply_version_preference`,
`mmr_topk`, and `similarity_with_threshold` remain implemented and are reused for two narrower,
evidence-backed purposes instead of blanket retrieval ranking: (1) the similarity-score threshold
is used as a **guardrail signal** in Phase 9 (if the top retrieved score is below threshold, trigger
the "insufficient information" response) rather than a retrieval filter, and (2) version-conflict
handling moves to prompt engineering in Phase 8. This whole ablation — including the negative
results — is kept in the final report as evidence of measured, not assumed, engineering decisions.

## Phase 8 — Prompt Engineering + Grounded Generation + Citations (2026-08-29)
Built:
- `src/generation/prompt_templates/system_prompt.txt` — the system prompt, kept as a standalone
  text file (not a Python string mixed into logic), covering all 8 required instructions:
  context-only answers, no invented facts, an exact `INSUFFICIENT_CONTEXT` sentinel for
  "can't answer", ask-for-clarification on ambiguous questions, prefer `status: current` over
  `status: deprecated` (the actual document-versioning strategy — see Phase 7's finding for why
  this lives here and not at the retrieval layer), precision over vagueness, no internal
  implementation details (no mention of "chunks"/"vector database"/"embeddings"), concise prose.
- `src/generation/prompts.py` — loads that file, builds the numbered context block (each
  passage tagged with its status) and the user message.
- `src/generation/llm_client.py` — provider-agnostic factory (`get_llm`), reads `LLM_PROVIDER`
  from config, temperature=0.0 everywhere (groundedness over creativity).
- `src/generation/citations.py` — builds the displayed citation list **only** from retrieved-chunk
  metadata (title/section/source/status/score), de-duplicated by (source, section). The LLM never
  supplies citation text; it cannot invent a source that wasn't actually retrieved.

## Phase 9 — RAG Pipeline + Guardrails (2026-08-29)
Built `src/generation/rag_pipeline.py`, `answer_question()` — the single function everything
(app, scripts, tests) calls, so guardrail behavior lives in exactly one place:
- **Case 1 (relevant)**: retrieve -> LLM -> citations built from what was retrieved.
- **Case 2 (no relevant context) / Case 3 (out-of-domain)**: if the top retrieval score is below
  `RETRIEVAL_SCORE_THRESHOLD`, short-circuit to the standard "I couldn't find sufficient
  information..." message **without calling the LLM at all** (cheaper, faster, and removes any
  chance of the LLM answering from general knowledge). A second layer of defense: the LLM is
  also instructed to self-decline via the `INSUFFICIENT_CONTEXT` sentinel if a borderline
  question slips past the score threshold.
- **Case 4 (ambiguous) / Case 5 (conflicting)**: handled by prompt instructions (clarifying
  question / current-vs-deprecated framing), not hard-coded branches — validated empirically in
  Phase 12, not just assumed to work.
- Empty-question input handled directly (no retrieval/LLM call).

**Tested for real with a mocked LLM** (no API key needed for this level of testing, per the
project's own testing rule to mock the LLM): a real refund-eligibility question correctly
retrieved and cited **both** `refund_policy_v1.md` (deprecated) and `refund_policy_v2.md`
(current) — confirming the version-conflict handling strategy actually reaches the LLM with both
versions labeled, exactly as designed. "Who is the CEO of Tesla?" correctly short-circuited on
`low_relevance` (top score 0.207 vs threshold 0.35) **without invoking the mock LLM at all** —
verified by using an LLM stub that raises `AssertionError` if called, which did not fire. An
empty/whitespace-only question was handled without any retrieval call.

**Blocker still open**: no real `GEMINI_API_KEY`/`OPENAI_API_KEY` is available in this
environment, so `llm_client.get_llm()` and any real end-to-end generation (Phase 12 evaluation,
live Streamlit Q&A, a fully live Docker demo) cannot be executed yet. Everything up to the LLM
call boundary is built and verified; asking the user for a key to proceed past this point.

## Phase 14 — Streamlit App (2026-08-29)
Built `app/streamlit_app.py`: sidebar (Top-K slider, relevance-threshold slider, "show retrieved
context" debug toggle, provider/embedding-model display, clear-conversation button), chat-style
main panel, per-turn Sources section, and a debug expander showing retrieved chunks with their
scores (satisfies the observability requirement). Handles a missing LLM key gracefully (warns
instead of crashing; retrieval/citations still explorable without a key) and wraps the generation
call in try/except so a runtime API error surfaces as a chat message, not a crash.

**Tested for real in-browser** via a local preview server (`.claude/launch.json` +
`streamlit run`): app loads, sidebar renders, FAISS index loads without error, chat input works,
and — since no API key is configured yet — asking a question correctly shows "The assistant's
LLM is not configured. Please set an API key in `.env`." without crashing. Verified via
screenshot and page-text extraction, not just "it started." Live LLM-answer-with-citations
verification is pending the API key (same blocker as Phase 8/9).

## Phase 15 — Testing (2026-08-29)
Built `tests/{conftest,test_ingestion,test_chunking,test_retrieval,test_citations,
test_rag_pipeline,test_retrieval_metrics,test_integration}.py` — 32 tests total. The LLM is
mocked everywhere (a small fake object with `.invoke()` returning a controllable reply and
recording call count) per the project's own rule to avoid paid API calls in the test suite;
embeddings/FAISS are real (local, free, fast) since they're the actual thing worth testing.

Coverage: markdown frontmatter/section parsing, metadata preservation, chunk_id assignment,
fixed vs recursive splitting, similarity ranking, the version-preference re-ranker (including the
edge case of NOT dropping a deprecated chunk when no current chunk is present to prefer),
citation de-duplication and never-invented-sources, all RAG-pipeline guardrail branches
(relevant / low_relevance short-circuit / llm_declined sentinel / empty question), Recall@K /
Precision@K edge cases, and a full end-to-end integration test against the real 18-document
knowledge base with a mocked LLM.

**Run for real**: `pytest tests/ -v` -> **32 passed, 0 failed**, 8.28s.

## Phase 16 — Docker (2026-08-29)
Built `Dockerfile` (python:3.11-slim, `requirements-app.txt` — a lean runtime-only dependency
list that excludes eval/training-only packages like `ragas`/`datasets`/`pytest`, matches the
Arabic-NLP-project precedent of a slim API/app image), `docker-compose.yml` (port 8501, `.env`
via `env_file`, named volumes for the persisted FAISS index and the HuggingFace model cache so
neither re-downloads/re-embeds on every container restart), and `.dockerignore`.

**Known gap, verified not assumed**: `docker build` fails immediately with "failed to connect to
the docker API ... daemon is running?" — Docker Desktop's engine is not running in this
environment (confirmed by testing, same situation independently hit in the Arabic NLP project's
own Phase 16). The Dockerfile/compose file were written and every `COPY` source path
double-checked against the actual repo layout, but the build itself has not been executed.
Flagged to the user; will verify immediately if Docker Desktop is started.

## API key obtained; two real bugs found and fixed before Phase 12 (2026-08-30)
User provided a `GEMINI_API_KEY`. Live-tested immediately rather than assumed working.

**Bug A — free-tier rate limit is much stricter than assumed**: the first real batch call hit
`429 ResourceExhausted: ... limit: 5, model: gemini-2.5-flash` (5 requests/minute, confirmed from
the actual error body, which also specified a ~48-50s required cooldown). Fix: `answer_question()`
now goes through the same `invoke_with_retry` backoff helper the judge already used (previously
only the judge had retry logic — the main answer call didn't, so a 429 there crashed the whole
batch); `run_generation_eval.py`'s inter-call delay default raised from 3.0s to 13.0s (safely
under 5/min); `invoke_with_retry`'s base backoff raised from 5s to 15s to match the API's own
stated cooldown instead of retrying uselessly fast.

**Bug B — response.content can be a list, silently breaking the guardrail sentinel**: a real
eval call on E001 returned `response.content == ['INSUFFICIENT_CONTEXT', 'INSUFFICIENT_CONTEXT']`
(a list of two identical parts) instead of a plain string. The pipeline's
`raw_answer.startswith(INSUFFICIENT_CONTEXT_SENTINEL)` check silently failed against
`str(['INSUFFICIENT_CONTEXT', 'INSUFFICIENT_CONTEXT'])` (which starts with `"['"`, not the
sentinel), so the garbled list-repr text was passed through as if it were a real, citable answer
-- caught not by crashing but by the LLM-judge correctly scoring it faithfulness=0.0,
answer_relevance=0.0 with the rationale flagging the contradiction, which is exactly why the
judge step earns its place in this pipeline rather than being ornamental. Root-caused (not
patched around) by reproducing the exact call directly and inspecting `type(response.content)`.
Fixed with a new `extract_text()` in `src/generation/llm_utils.py` that normalizes str/list/
dict-part content and collapses exact-duplicate consecutive parts; `invoke_with_retry` and
`rag_pipeline.answer_question` both now go through it. Added `tests/test_llm_utils.py` (5 tests)
as a regression guard.

**Bug C (found while root-causing Bug B) — a real chunking-content defect, not an LLM problem**:
investigating *why* the LLM declined a perfectly answerable question (E001) revealed that
`refund_policy_v2.md`'s key "Refund Eligibility Window" section had been split by the recursive
splitter into a near-empty 44-character chunk containing only the "Title — Section" header text,
with the actual "7 days / 20% usage" sentence pushed into separate chunks — because that header
prefix was embedded directly into the chunkable text (`src/ingestion/loader.py`), and the
splitter's greedy merge doesn't combine a short header with a following body piece that already
nearly fills the chunk-size budget on its own. **Fix**: stopped embedding the title/section
header into the chunkable `page_content` at all -- it was always redundant with metadata and
already re-added at the generation-context stage (`src/generation/prompts.py:build_context`), so
removing it loses no information while eliminating the structural risk of orphaned header chunks
for every long section in the corpus, not just this one.

**Re-ran all prior experiments after the fix** (chunking, embedding, retrieval) rather than
assuming the earlier numbers still applied:

| experiment | before fix | after fix |
|---|---|---|
| chunking: recursive_300_45 Recall@5 | 0.9592 | 0.9490 |
| embedding: all-MiniLM-L6-v2 Recall@5 | 0.9592 | 0.9490 |
| retrieval Top-5 baseline Recall@5 | 0.9592 | 0.9490 |

Recall dropped by exactly 1 percentage point across the board (losing a small amount of
title-keyword matching signal), but the config ranking is unchanged (`recursive_300_45` /
`all-MiniLM-L6-v2` / baseline Top-K still win) — an honest, small, and worthwhile tradeoff for
eliminating a genuine content-fragmentation correctness bug. Production FAISS index rebuilt
(116 chunks, was 139) and E001 re-verified end-to-end: now answers correctly with
faithfulness=1.0, answer_relevance=1.0, context_relevance=1.0 (was silently wrong before, masked
by Bug B).

## Real infrastructure limits hit while starting Phase 12 (2026-08-30)

**Daily quota, not just per-minute**: launching the full 62-question batch hit a SECOND, more
severe quota error after only a couple of questions: `GenerateRequestsPerDayPerProjectPerModel-
FreeTier, limit: 20` for `gemini-2.5-flash` -- this free-tier key allows only **20 requests per
day** for that model, not just 5/minute. Earlier debugging calls during Phase 8/9/12 setup had
already used a meaningful chunk of that daily allowance, so the batch could not complete. This is
a real platform limit, not a bug -- no amount of retrying within the same day fixes it.

**Separate, more useful finding while investigating a workaround**: `gemini-2.5-flash` itself
returned a live `404 ... no longer available to new users` -- the environment's current date
(2026-08-30) is well past this project's original model assumption, and Google has moved the
default flash-tier model to the Gemini 3.x family in the meantime. Probed several model names
directly against the real API rather than guessing: `gemini-2.5-flash-lite` and `gemini-2.0-flash`
are both dead (404, pointing at `gemini-3.5-flash-lite` / `gemini-3.6-flash` as replacements);
`gemini-3.5-flash-lite`, `gemini-3.6-flash`, and `gemini-flash-latest` all responded successfully
and — since Google scopes free-tier quota per (project, model) — had **untouched quota**, unlike
`gemini-2.5-flash`.

**Fix**: `src/generation/llm_client.py` now requests `"gemini-flash-latest"` — an alias, not a
pinned version, chosen deliberately so the project doesn't hard-code a specific model name that
will itself be deprecated on a similar timeline. Verified with a fresh 3-question dry run:
3/3 correct answers, faithfulness/answer_relevance/context_relevance all 1.0, no quota errors.
Full 62-question batch relaunched with this model (see Phase 12 results below once complete).

**Update: the daily quota wall was hit again.** `"gemini-flash-latest"` resolves to a concrete
model (`gemini-3.7-flash` as of this run) that draws from its own `GenerateRequestsPerDayPerProjectPerModel-FreeTier`
bucket — same 20/day cap, just a fresh bucket that the earlier dry-run testing had already
partially used. The full-batch run completed only **1 of 62 questions** (E001, real result:
faithfulness=1.0/answer_relevance=1.0/context_relevance=1.0) before exhausting it too.

Deliberately stopped here rather than continuing to hunt across more model-name aliases to dodge
the same per-account limit — that's not a real fix, just delays the same wall, and isn't a good-
faith way to use a free tier. This is a genuine external constraint (this Google AI Studio
project's free tier caps at roughly 20 generateContent calls/day per model), not a bug in the
pipeline: retrieval evaluation (Recall@K/Precision@K, §7/8/10 experiments) needed zero LLM calls
and is fully real and complete; only the generation-evaluation batch (Phase 12) and error
analysis (Phase 13, which depends on Phase 12's output) are blocked on LLM quota. Flagging to the
user with real options (wait for daily reset / enable billing / provide an OpenAI key instead)
rather than fabricating the remaining 61 rows.

## Resume attempt (2026-08-30, ~15-20 min after the previous exhaustion)
User asked to resume Phase 12 from cache rather than restart. Inspected state first, per their
request: `generation_eval_cache.json` has exactly 1 row (E001, cached under key
`gemini::E001::...`), no `generation_eval_results.csv` yet (the script only writes it after a
*complete* pass over all 62 questions, so a crash mid-run leaves only the cache, not a partial
CSV — confirmed by checking the file didn't exist).

Tested for real whether quota had reset (not assumed): re-ran the script requesting question 2
(E002, the next uncached one). Still `429 ResourceExhausted ... limit: 20, model: gemini-3.7-flash`
— confirmed the daily quota has not reset yet (only ~15-20 minutes had passed; a 24h/day quota
was never going to reset that fast, but the project's own rule is to verify rather than assume,
so verified rather than skipped this check).

**Deliberately did not hop to yet another untried model name again** — done once already
(2.5-flash -> flash-latest/3.7-flash) to work around a genuine deprecation, but repeating that
purely to dodge the same per-account daily cap would not be a good-faith use of a free tier, and
each new model's bucket would just run out after ~20 calls too, still leaving the bulk of the
batch incomplete. This is a real, external blocker, not something to route around.

**What could still move forward without more LLM calls, executed now**: materialized the current
1-row cache into `generation_eval_results.csv` (same schema the full run would produce) and ran
`scripts/run_error_analysis.py` against it for real. Result: 1 row evaluated, 0 issues flagged
(correct, since E001 scored a perfect 1.0/1.0/1.0) — this **validates the entire Phase 12 -> Phase
13 pipeline executes correctly end-to-end**, independent of data volume. Only the *volume* of
generation-eval data is blocked by quota, not the implementation. This 1-row CSV is explicitly
preliminary and will be fully overwritten once the batch can complete (the script always writes
the complete result set at the end of a full pass).

**Docker re-checked too** (`docker ps`): still "failed to connect to the docker API ... daemon
running?" — Docker Desktop has not been started since the last check. Second open blocker,
independent of the Gemini quota one.

**Status of Phases 14-18 given both blockers**: Phase 14 (Streamlit) and Phase 15 (Testing) were
already fully completed and verified earlier and need no further LLM/Docker access. Phase 16
(Docker) has its Dockerfile/compose written and path-verified but the actual `docker build` stays
unexecuted until Docker Desktop runs. Phase 17 (README) and Phase 18 (portfolio materials) are
being completed now with every section that doesn't depend on the blocked generation-eval
numbers, and the generation-eval/error-analysis sections are marked explicitly as partial (n=1 of
62) pending the quota reset or an alternative credential.

## Final Verification Pass (2026-08-30)
Ran everything not blocked by the two open items, for real, before writing the final report:
- `pytest tests/ -q` -> **37 passed**.
- `pyflakes src/ app/ scripts/ tests/` -> clean (0 issues; fixed 2 minor findings first: an
  unused import in `run_generation_eval.py`, two f-strings without placeholders in
  `run_retrieval_experiment.py`).
- Import sanity: every module under `src/` imports cleanly via `pkgutil.walk_packages` +
  `importlib.import_module` -> 0 errors.
- Git hygiene: nothing committed yet (by design, no commit requested); `.env` confirmed NOT
  tracked (`git ls-files` empty for it); a targeted grep for the actual API key string across
  the whole project (excluding `.venv`/`.git`/`data`) found it ONLY in `.env` itself — no
  leakage into any source, doc, or config file.
- Dockerfile `COPY` sources (`src/`, `app/`, `data/raw/`, `requirements-app.txt`) all verified to
  exist on disk.
- `data/processed/{chunking_experiments,embedding_experiments,faiss_index,retrieval_experiments}`
  and `data/evaluation/{eval_dataset.json,generation_eval_cache.json,generation_eval_results.csv,
  error_analysis}` all present and match what the README documents.
- Streamlit's exception handling around the generation call (`app/streamlit_app.py`) was
  reviewed by inspection rather than re-triggered live: it already wraps `answer_question()` in
  try/except and would surface a `RuntimeError` from a real quota failure as a chat message, not
  a crash -- not re-verified live to avoid burning another ~225s retry cascade against an
  already-exhausted quota for no new information.
- Docker: `docker ps` re-checked -- still not connecting to the daemon. Confirmed unchanged,
  not re-attempted repeatedly.

**Final status**: every phase is either fully complete and verified, or blocked on exactly one of
two external, outside-this-session items (Gemini daily quota reset / billing; Docker Desktop
being started) with everything up to that boundary real, tested, and documented.

## Citations, Docker and held-out evaluation (2026-12-30)

- **Citations** listed every retrieved section. The LLM now marks the passages it used and only
  those are listed. Checked with fake LLM replies, not with a real LLM.
- **Docker** image built and run through `docker compose` for the first time. `build-essential` was
  not needed and is removed. PyTorch is the CPU build. Image size: 659 MB. A missing `.env` no longer
  stops `docker compose`. In the container the health check passed, the index was built, and a
  question was answered with a stub in place of the LLM. The app showed "No secrets found" boxes
  when there was no `secrets.toml`; fixed in `src/utils/config.py`.
- **Held-out set** of 65 questions, committed before the first run. The threshold alone reaches 0.754
  abstention accuracy there and 0.912 on the dev set. No setting was changed after seeing this.
- **Error analysis** gave reversed advice for the threshold (lower instead of raise, and the
  opposite). Fixed.
- **Generation evaluation** still not run: no LLM API key was available. `run_evaluation.py` replaces
  `run_generation_eval.py`, stops cleanly at a daily quota and continues on the next run.

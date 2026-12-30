# CloudDesk AI Customer Support Knowledge Assistant

A production-style Retrieval-Augmented Generation (RAG) system that answers customer-support
questions for a fictional SaaS company ("CloudDesk") using **only** its own knowledge base —
never the LLM's general knowledge. Built as a portfolio project demonstrating the full RAG
engineering lifecycle: ingestion, chunking, embeddings, vector search, grounded generation,
citations, hallucination guardrails, and measured evaluation.

> Every metric in this README comes from a script in this repo, run on this project's own data. The
> generation evaluation has not been run yet (§12). See [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) for the full phase-by-phase
> build log, including two real bugs found and fixed along the way.

---

## 1. Project Overview

The assistant answers questions like *"How many days do I have to request a refund?"* by
retrieving the relevant passages from CloudDesk's real (fictional) documentation, then asking an
LLM to answer **grounded strictly in that retrieved context**, with citations pointing back to
the actual source document and section used — not invented by the model.

## 2. Business Problem

Customer-support teams need consistent, policy-accurate answers. A generic LLM chatbot will
confidently answer using general internet knowledge, which is exactly wrong for company-specific
policies (refund windows, plan limits, escalation SLAs) that don't exist anywhere on the public
internet. This project's core constraint, enforced end-to-end, is:

**Groundedness > Creativity.** If the knowledge base doesn't contain the answer, the assistant
must say so — never guess.

## 3. Architecture

![Architecture diagram](docs/architecture_diagram.svg)

```
Knowledge Base (18 .md docs) --> Ingestion --> Chunking --> Embeddings --> FAISS Index
                                                                                |
User Question --> Query Embedding --> Retriever (Top-K) --> Guardrail Check ---+
                                                                    |
                                                     pass:   Prompt Construction --> LLM --> Grounded Answer + Citations
                                                     fail:   "Insufficient information" (no LLM call)
```

## 4. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Project requirement |
| RAG framework | LangChain 0.3 | Standard tooling for FAISS/HF embeddings/prompt orchestration |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | **Evidence-based** — see §7 |
| Vector DB | FAISS (`faiss-cpu`) | Local, free, persistent, no infra |
| LLM | Gemini (`gemini-flash-latest`), OpenAI (`gpt-4o-mini`) supported | Configurable via `LLM_PROVIDER` |
| Frontend | Streamlit | Fast, interactive demo UI |
| Evaluation | Custom LLM-as-judge (Recall@K/Precision@K + faithfulness/relevance) | Works with either LLM provider without extra setup |
| Containerization | Docker + docker-compose | Reproducible deployment |

## 5. Knowledge Base

18 markdown documents for "CloudDesk," a fictional SaaS helpdesk product, under `data/raw/`:

- **Policies (7)**: Refund (`v1` deprecated + `v2` current — a **deliberate versioned conflict**:
  the window shrank from 14 days to 7 days with a new 20%-usage cap), Cancellation, Payment,
  Account, Escalation, Privacy.
- **Product (4)**: Basic / Professional / Enterprise plans, Features & Usage Limits (comparison
  table).
- **FAQ (1)**: 18 Q&A pairs.
- **Troubleshooting (1)**: login, payment failure, account locked, connection issues,
  subscription issues.
- **Procedures (5, internal/agent-facing)**: refund, complaint escalation, technical escalation,
  customer verification, account recovery.

Each document has YAML frontmatter (`title`, `document_type`, `category`, `version`, `status`,
`last_updated`) so citations and version-conflict handling are metadata-driven, not guessed.
Topical overlap is deliberate (refund info appears in 4+ documents) to stress-test retrieval
precision.

## 6. RAG Pipeline

`src/ingestion/loader.py` splits each markdown file's frontmatter from its body, then splits the
body into one Document **per `##` section** (not per file) — 98 section-level documents total —
so citations can be as precise as "Refund Policy v2 > Refund Eligibility Window."

## 7. Chunking Strategy — Evidence, Not Assumption

Compared fixed-size vs. recursive splitting at 5 sizes each (150/300/500/800/1200 chars) against
the 62-question evaluation set's `expected_sources` (script: `scripts/run_chunking_experiment.py`,
full results: `data/processed/chunking_experiments/results.csv`):

| config | Recall@5 | Precision@5 | num_chunks |
|---|---|---|---|
| **recursive_300_45 (chosen)** | **0.9490** | 0.2408 | 116 |
| recursive_500_75 / 800_120 / 1200_180 | 0.9490 | 0.2408 | 102 / 98 / 98 |
| fixed_300_45 / 500_75 / 800_120 / 1200_180 | 0.9490 | 0.2408 | 115 / 102 / 98 / 98 |
| fixed_150_25 | 0.9150 | 0.2286 | 195 |
| recursive_150_25 | 0.8946 | 0.2286 | 206 |

**Finding**: 300-1200 all tie because this KB's sections are naturally short (median 231 chars);
150 measurably fragments sections and hurts recall. **Chose recursive, size=300, overlap=45** —
ties for best recall with the smallest/most citation-precise chunks.

**A real bug this surfaced**: the title/section header was originally embedded directly into the
chunkable text. For a section long enough to split, the splitter's greedy merge sometimes
stranded that short header as its own near-empty chunk — which caused the LLM to (correctly,
given the fragmented context it received) decline to answer an easily-answerable question. Fixed
by removing the header from chunkable content entirely (it's redundant with metadata and already
re-added at prompt-construction time). Recall dropped by exactly 1 point across every config
after the fix (0.959→0.949) — an honest, worthwhile tradeoff for eliminating a real correctness
defect. Full account in [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md).

## 8. Embedding Model — Evidence, Not Popularity

Compared 3 HuggingFace models on the winning chunk config (`scripts/run_embedding_experiment.py`,
`data/processed/embedding_experiments/results.csv`):

| model | dim | Recall@5 | corpus embed time |
|---|---|---|---|
| **all-MiniLM-L6-v2 (chosen)** | 384 | **0.9490** | 0.77s |
| BAAI/bge-small-en-v1.5 | 384 | 0.9218 | 1.40s |
| all-mpnet-base-v2 | 768 | 0.9116 | 4.78s |

The smallest, fastest model won outright on this short-sentence, single-domain corpus — a
genuine example of not choosing a model just because it's popular or larger. (Likely explanation
for BGE's relative underperformance: it typically needs an instruction-style query prefix not
applied here — noted as a limitation, not tuned away, to keep the comparison a fair
default-usage test.)

## 9. Vector Store

`src/retrieval/vector_store.py`: `build_index` / `save_index` / `load_index` /
`load_or_build_index` wrap FAISS's `save_local`/`load_local`. Verified for real: building the
production index, restarting, and reloading without `--rebuild` reused the persisted index
(116 vectors) without re-embedding.

## 10. Retrieval Strategy — Baseline vs. "Improved," Honestly

Top-K sweep (`scripts/run_retrieval_experiment.py`):

| K | Recall@K | Precision@K |
|---|---|---|
| 3 | 0.8912 | 0.3673 |
| **5 (chosen)** | **0.9490** | 0.2408 |
| 10 | 0.9898 | 0.1265 |

Full ablation of retrieval-improvement techniques, tested individually (not just bundled):

| strategy | Recall@5 | Precision@5 |
|---|---|---|
| **baseline_topk (chosen)** | **0.9490** | 0.2408 |
| topk_plus_version_pref | 0.9388 | 0.2367 |
| threshold_only | 0.9286 | 0.2592 |
| mmr_only | 0.8571 | 0.2082 |
| full_combo (mmr+threshold+version_pref) | 0.8231 | 0.2265 |

**Honest finding**: none of the "improvements" beat plain baseline Top-K on Recall@5 here. MMR
trades relevance for diversity these single-topic questions don't need. Naively dropping
deprecated-version chunks at the retrieval layer actively hurt recall on a question that
legitimately needs to reference the old policy to explain what changed. **Decision**: retrieval
stays baseline Top-K@5; the similarity threshold is repurposed as a **guardrail signal** (not a
retrieval filter — see §11), and version-conflict handling moved to the **prompt layer** instead
(§11), where it doesn't cost any recall.

## 11. Guardrails & Document-Versioning Strategy

Implemented in `src/generation/rag_pipeline.py::answer_question`:

1. **Relevant question** → retrieve → LLM → citations for the passages the answer marks.
2. **No relevant context / out-of-domain** → if the top retrieval score is below
   `RETRIEVAL_SCORE_THRESHOLD` (default 0.35), short-circuit to *"I couldn't find sufficient
   information in the provided knowledge base to answer this question"* **without calling the
   LLM at all**. A second defense layer: the system prompt instructs the LLM to self-decline via
   an `INSUFFICIENT_CONTEXT` sentinel if a borderline question slips past the score threshold.
3. **Ambiguous question** → the system prompt instructs the LLM to ask a short clarifying
   question rather than guess.
4. **Conflicting/versioned documents** → rather than dropping the deprecated version at
   retrieval time (shown in §10 to hurt recall), **both** versions are retrieved and passed to
   the LLM with their `status: current`/`status: deprecated` metadata visible; the system prompt
   instructs it to always answer from the current version and only reference the deprecated one
   if the question is specifically about what changed.

**Citations** (`src/generation/citations.py`): the LLM marks each statement with the number of the
passage it used, e.g. `[2]`. Only marked passages are listed as sources, and numbers that match no
retrieved passage are removed. An answer without markers shows no sources. Whether a marked passage
supports the statement depends on the LLM; the evaluation in §12 measures it as citation recall and
precision.

## 12. Evaluation

| Set | File | Questions | Use |
|---|---|---|---|
| Dev | `data/evaluation/eval_dataset.json` | 62 | Used to choose chunking, embeddings and Top-K (§7, §8, §10) |
| Held-out | `data/evaluation/heldout_dataset.json` | 65: 40 answerable, 12 out-of-domain, 13 on-topic but not in the documents | Reporting only |

The held-out questions were written after all settings were fixed and committed before the first
run. Do not use them to change a setting or prompt; otherwise they need replacing. They were written
by someone who had read the documents, so they are not a sample of real customer questions.

**Retrieval and abstention by the relevance threshold alone** (K=5, threshold 0.35, no LLM):

| | Dev | Held-out |
|---|---|---|
| Recall@5 | 0.949 | 0.975 |
| Precision@5 | 0.241 | 0.205 |
| Abstention accuracy | 0.912 (52/57) | 0.754 (49/65) |
| Unanswerable questions declined | 6/10 | 9/25 |
| - out-of-domain | 6/6 | 8/12 |
| - on-topic, not in the documents | 0/4 | 1/13 |
| Answerable questions wrongly declined | 1/47 | 0/40 |

Abstention accuracy is the share of questions where the decision to answer or decline was right.
Never declining would score 0.615 on the held-out set. Ambiguous questions (5, dev only) are left
out because the right response is a clarifying question.

The threshold stops most unrelated questions but almost none that are on-topic without an answer in
the documents, such as "Is CloudDesk HIPAA compliant?" (score 0.50). Those depend on the LLM
returning `INSUFFICIENT_CONTEXT`.

**Generation evaluation: not run.** It needs an LLM API key with enough quota: up to two calls per
question, so up to about 250 for both sets. A Gemini free tier of 20 requests per day is not enough
for one session. The script is tested with a fake LLM only. It will report faithfulness, relevance,
correctness against the reference answer, citation recall and precision, and abstention accuracy of
the full pipeline:

```bash
python scripts/run_evaluation.py --dataset heldout
```

```bash
python scripts/run_evaluation.py --dataset dev
```

Finished questions are cached. If the daily quota runs out, the script saves what it has and
continues from there on the next run. The summary states how many questions it covers. Add
`--retrieval-only` to reproduce the table above without a key. Results are written to
`data/evaluation/results/`.

The judge is the same LLM that writes the answers, which can make its scores too favourable.

## 13. Error Analysis

After a generation evaluation, `scripts/run_error_analysis.py --dataset heldout` lists likely
failures by type (retrieval, missing context, citation, abstention, hallucination, incomplete
answer). No results yet, because it needs the output of §12.

## 14. Testing

`pytest tests/ -v` → **55 passed**, ~6s. The LLM is mocked everywhere (per project rule, to avoid
paid API calls in the test suite); embeddings/FAISS are real. Covers ingestion metadata
preservation, chunking/chunk-ID assignment, retrieval ranking and version-preference re-ranking,
citation resolution, abstention metrics, held-out set
integrity, quota handling, all RAG-pipeline guardrail branches, Recall/Precision edge cases, LLM
response-content normalization (regression test for a real bug, see DEVELOPMENT_LOG.md), and a
full end-to-end integration test against the real 18-document knowledge base.

## 15. Streamlit Application

`app/streamlit_app.py` — chat interface, sidebar controls (Top-K, relevance threshold, "show
retrieved context" debug toggle), per-turn source citations, graceful degradation when no LLM key
is configured (the app says so and answers nothing). Verified live in-browser: index loads, chat
works, and — before a key was configured — correctly showed a "not configured" message instead
of crashing.

## 16. Local Installation

```bash
cd "RAG AI Knowledge Assistant"
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on Linux/Mac
pip install -r requirements.txt
cp .env.example .env          # then fill in GEMINI_API_KEY (or OPENAI_API_KEY)
python scripts/build_index.py
streamlit run app/streamlit_app.py
```

## 16b. Deploying to Streamlit Community Cloud

1. Push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing at this repo,
   branch `main`, main file path `app/streamlit_app.py`. Streamlit Cloud auto-detects
   `requirements.txt` at the repo root — no extra config needed.
3. In the app's **Settings > Secrets**, paste the contents of
   [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) with your real API key.
   (Streamlit Cloud secrets aren't exposed as OS environment variables the way a local `.env`
   is — `src/utils/config.py` handles this by falling back to `st.secrets` automatically.)
4. First load will take ~20-30s while it downloads the embedding model and builds the FAISS
   index from `data/raw/` (which is committed); subsequent loads within the same running
   container are fast. A redeploy rebuilds the index again since `data/processed/` isn't
   committed (intentional — it's a build artifact of the source markdown, not source itself).

## 17. Docker Installation

```bash
docker compose up --build
```

Serves the app at `http://localhost:8501`. `.env` is read via `env_file` in `docker-compose.yml`;
the FAISS index (`./data/processed`) and the embedding model (a named volume) persist across
restarts. Without a `.env` the app starts and
says that the LLM is not configured. The image uses the CPU build of PyTorch. The embedding model
(about 90 MB) is downloaded from huggingface.co on first use. After changing files in `data/raw/`,
rebuild the image and delete `data/processed/faiss_index/`; otherwise the old index is reused.

## 18. Environment Variables

See [.env.example](.env.example) — `LLM_PROVIDER`, `LLM_MODEL`, `GEMINI_API_KEY`/`OPENAI_API_KEY`,
`EMBEDDING_MODEL`, `FAISS_INDEX_DIR`, `RETRIEVAL_TOP_K`, `RETRIEVAL_SCORE_THRESHOLD`.

## 19. Project Structure

```
RAG AI Knowledge Assistant/
├── data/{raw,processed,evaluation}/
├── docs/architecture_diagram.svg
├── src/{ingestion,chunking,embeddings,retrieval,generation,evaluation,utils}/
├── app/streamlit_app.py
├── tests/
├── scripts/            # build_index, run_*_experiment, run_evaluation, run_error_analysis
├── Dockerfile, docker-compose.yml, requirements*.txt, .env.example, .gitignore
└── DEVELOPMENT_LOG.md   # full phase-by-phase build log
```

## 20. Future Improvements

- Hybrid dense + sparse (BM25) retrieval, since some questions hinge on exact policy terms.
- A reranker stage (cross-encoder) now that the retrieval-improvement ablation shows plain
  Top-K's ceiling on this corpus.
- Query rewriting for genuinely ambiguous questions before retrieval, not just at generation time.
- RAGAS integration once the ecosystem's non-OpenAI judge support matures further.

## 21. Limitations

- Fictional, small (18-document) knowledge base — real deployments need continuous ingestion
  pipelines for a much larger, changing corpus.
- The custom LLM-as-judge evaluator is a defensible but not industry-standard-certified metric.
- Citations rely on the LLM marking its passages correctly, and this has not been measured with a real
  LLM yet.
- Free-tier LLM API quotas (see DEVELOPMENT_LOG.md) constrain how large a batch evaluation can
  run per day without a paid tier.

## 22. Lessons Learned

Three real, non-obvious bugs were found and fixed by testing rather than assuming: a LangChain
FAISS relevance-score formula mismatch, an LLM response occasionally returning
`content` as a list of duplicate parts (silently defeating naive sentinel string matching), and a
chunking defect that stranded section headers as near-empty chunks. All three were caught because
this project's own rule is to verify every claim against real execution — see
[DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) for the full account, including root-cause analysis for
each.

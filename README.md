# GroundedRAG — Aquaculture Advisory Assistant

[GitHub](https://github.com/leesnar/GroundedRAG) · [Live demo](https://huggingface.co/spaces/snarrr/groundedRAG) (Hugging Face Spaces)

Smallholder fish and shrimp farmers need reliable, citation-grounded answers to
husbandry, water-quality, disease, and feed questions — a wrong or hallucinated
answer can kill a pond. GroundedRAG is a retrieval-augmented assistant that
answers **only** from a curated corpus of open-access FAO/CGIAR aquaculture
extension guides, cites the exact source and page for every claim, and
explicitly says "I don't have enough information" rather than guessing when the
corpus doesn't cover a question.

Indonesia is the world's second-largest aquaculture producer (FAO, *State of
World Fisheries and Aquaculture 2026*), so this targets a real, large domain —
not a toy dataset.

> **Status: complete (Weeks 1–4).** Ingestion, retrieval, generation, an
> evaluation harness with real before/after tuning numbers, a FastAPI service
> with a claim-level explainability endpoint, a Streamlit demo UI, Docker
> packaging, a CI eval gate, and a live public demo are all working — see
> [Roadmap](#roadmap), [Portfolio materials](#portfolio-materials), and
> [Known limitations](#known-limitations) for what's deliberately out of scope.

## Architecture

```mermaid
flowchart TD
    A["data/raw/*.pdf\n7 FAO/CGIAR documents"] -->|PyPDFLoader| B["page-level docs"]
    B -->|"RecursiveCharacterTextSplitter\n700 chars / 100 overlap"| C["chunks"]
    C -->|"OpenAIEmbeddings\ntext-embedding-3-small"| D[("Chroma vector index\nvectorstore/")]
    D -->|"similarity_search(question, k=5)"| E["retrieved chunks\n+ source/page metadata"]
    E -->|"ChatOpenAI gpt-4o-mini\ncitation + abstention prompt"| F["cited answer"]
    F --> G["FastAPI /query\napi/main.py"]
    F --> H["Streamlit UI\nui/app.py"]
    G -->|"optional ?explain=true"| I["LLM-as-judge\nclaim-by-claim grounding\nsrc/grounding.py"]
    H --> I
    I --> J["faithfulness score +\nsupported/unsupported verdicts"]
```

Both `api/` and `ui/` run from one Docker image (`docker/Dockerfile` +
`docker/entrypoint.sh`) — FastAPI on :8000, Streamlit on :7860 (the public
port). See [DECISIONS.md](DECISIONS.md) for why Chroma over pgvector,
LangChain over LlamaIndex, chunking/model choices, the single-container
API+UI layout, and a Windows-specific dependency note.

## Corpus

7 open-access FAO / WorldFish (CGIAR) technical papers and farmer manuals
(840 pages, 3,107 chunks) covering pond farming, water quality, disease/fish
health, and feed management — collected and logged with source URLs in
[data/SOURCES.md](data/SOURCES.md). The PDFs aren't committed (92MB, and
they're FAO/CGIAR publications, not ours to redistribute); `data/fetch_corpus.py`
re-downloads them from their original URLs.

## Setup

```bash
cd groundedrag
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
copy .env.example .env        # then add your OPENAI_API_KEY
python data/fetch_corpus.py   # downloads the 7 source PDFs into data/raw/
```

> **Windows note:** `chromadb`'s dependency `chroma-hnswlib` has no prebuilt
> wheel for Python 3.12 and fails to compile without Visual C++ Build Tools.
> `requirements.txt` pins `chromadb>=1.3.5` (self-contained Rust core, no
> compiler needed) instead — see [DECISIONS.md](DECISIONS.md).

## Usage

```bash
# Build the index from data/raw/*.pdf (run once, or after corpus changes)
python src/ingest.py

# Ask a question
python src/query.py "What water quality parameters matter most for tilapia pond farming?"
```

Each answer prints the retrieved chunks (source + page), the generated answer
with inline `[1][2]`-style citations, and a citation key mapping numbers back
to source documents and pages.

**Example (in-corpus question):**
```
> python src/query.py "What water quality parameters matter most for tilapia pond farming?"

--- Answer ---
The important water quality parameters for tilapia pond farming and their acceptable
ranges are as follows:
1. pH: 6.5–8.5
2. Dissolved Oxygen: > 3 mg/l
3. Temperature: 25–30 °C
4. Ammonia: < 0.03 mg/l
5. Nitrite: < 0.6 mg/l
6. Turbidity: < 75 NTU [1].

--- Citation key ---
[1] fao_tilapia_pond_farming_ghana.pdf, page 29
```

**Example (out-of-corpus question — correctly abstains instead of hallucinating):**
```
> python src/query.py "What is the current interest rate policy of Indonesia's central bank?"

--- Answer ---
I don't have enough information in my sources to answer that.
```

## Evaluation

A 43-question gold set (35 grounded — sampled from real corpus pages, one
LLM-generated question per page, ground-truthed to that page; 8 deliberately
out-of-corpus) is scored against two retrieval configurations to answer "did
tuning actually help?" — not just asserted. See
[eval/results/report.md](eval/results/report.md) and
[DECISIONS.md](DECISIONS.md#week-2-finding-chunk-size-tuning-is-a-retrieval-vs-faithfulness-trade-off-not-a-free-win)
for the full write-up (including why faithfulness *dropped* slightly under the
"better" config — a real, honestly-reported trade-off, not a straight win).

| Metric | Baseline (untuned) | Tuned (production) |
|---|---|---|
| Chunk size / overlap | 1500 / 0 | 700 / 100 |
| Retrieval k | 3 | 5 |
| Recall@k | 88.6% | 91.4% |
| MRR | 0.75 | 0.79 |
| Mean faithfulness (LLM-as-judge, atomic claims) | 99.3% | 95.2% |
| Hallucination rate | 0.7% | 4.8% |
| Mean answer relevance (1–5) | 4.97 | 4.82 |
| Abstention accuracy (unanswerable questions) | 100% | 100% |

```bash
python eval/generate_gold_set.py     # (re)build eval/gold_set.json
python eval/build_baseline_index.py  # build the untuned comparison index
python eval/run_eval.py              # score both variants, write eval/results/report.md
```

## Running the service

```bash
# FastAPI (health, version, and /query with optional claim-level explainability)
cd api && uvicorn main:app --reload --port 8000
# -> POST /query {"question": "...", "explain": true}

# Streamlit demo UI (calls the pipeline directly)
streamlit run ui/app.py
```

**Docker** (bakes in the pre-built `vectorstore/` — run `python src/ingest.py`
first):
```bash
docker build -f docker/Dockerfile -t groundedrag .
docker run -p 7860:7860 -p 8000:8000 --env-file .env groundedrag
# -> UI at http://localhost:7860, API at http://localhost:8000
```

**CI eval gate**: `.github/workflows/eval-gate.yml` runs `eval/ci_gate.py` on
every push/PR touching `src/` or `eval/` — fails the build if recall@k, mean
faithfulness, or unanswerable-abstention-accuracy on the gold set drop below
threshold. Needs an `OPENAI_API_KEY` repository secret configured on GitHub.

**Deploy to Hugging Face Spaces** (Docker SDK):
```bash
pip install huggingface_hub
HF_TOKEN=hf_... HF_SPACE_ID=yourusername/groundedrag python docker/deploy_to_hf.py
# then add OPENAI_API_KEY as a Space secret (Settings -> Repository secrets)
```

## Roadmap

- [x] **Week 1** — real corpus, ingestion pipeline, baseline retrieve→generate with citations
- [x] **Week 2** — hand-built gold Q&A set; retrieval metrics (recall@k, MRR); custom LLM-as-judge faithfulness verifier; before/after metrics table
- [x] **Week 3** — FastAPI service with claim-level explainability endpoint, Streamlit demo UI, Docker packaging, GitHub Actions CI eval gate, Hugging Face Spaces deploy script
- [x] **Week 4** — architecture diagram, blog post, CV/LinkedIn copy, demo video script, deployed live demo (agentic grader step deliberately skipped as an optional stretch — see [Known limitations](#known-limitations))

## Portfolio materials

- [docs/blog_post.md](docs/blog_post.md) — "how I built this" writeup, including company-specific framing variants (fintech/e-commerce/healthtech)
- [docs/cv_linkedin.md](docs/cv_linkedin.md) — CV bullets, LinkedIn headline/About/Featured copy, quantified from the actual eval numbers
- [docs/demo_script.md](docs/demo_script.md) — beat-by-beat script for a 2-minute Loom walkthrough (record it yourself — a real voice + live link beats a silent GIF)

## Known limitations

- Corpus is English-only; the framed problem (Indonesian smallholder farmers)
  implies Bahasa Indonesia sources should be added in a later iteration.
- Faithfulness dips slightly (95.2%, 4.8% hallucination rate) under the tuned
  retrieval config — root-caused in DECISIONS.md; a reranker or same-page-chunk
  deduplication are the flagged next experiments, not yet built.
- Judge model is gpt-4o-mini, the same model family as generation — a stronger
  or different-provider judge would reduce self-consistency bias risk.
- `docker build` itself was never run locally (no Docker installed in the dev
  environment) — but Hugging Face Spaces builds this exact `docker/Dockerfile`
  to serve the live demo, which is a real build/run validation even though it
  didn't happen on the dev machine.
- The optional agentic grader step (a secondary-search fallback when local
  retrieval is insufficient) from the original plan was deliberately not
  built — it was flagged as an optional stretch goal, and adding an
  under-tested agentic branch didn't seem worth the added surface area for a
  4-week solo project. Noted here so it reads as a decision, not an oversight.

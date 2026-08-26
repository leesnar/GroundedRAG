# Building GroundedRAG: a RAG assistant I evaluated instead of just demoing

*Cross-post this to Medium/Substack/a LinkedIn article — swap in your own voice, keep the numbers.*

## The problem I picked

Most RAG portfolio projects are chatbots wrapped around a PDF, with no way to
tell whether the answers are actually any good. I wanted to build something
where the answer to "does it work?" is a number, not a vibe — and to pick a
domain where a wrong answer has a real cost, not just an embarrassing one.

Indonesia is the world's second-largest aquaculture producer (FAO, *State of
World Fisheries and Aquaculture 2026*), and smallholder fish/shrimp farmers
routinely need husbandry, water-quality, disease, and feed guidance. A
hallucinated pH range or feed ratio here doesn't just look bad — it can kill a
pond. So: **GroundedRAG**, an assistant that answers only from a curated
corpus of open-access FAO/CGIAR aquaculture guides, cites the exact source and
page for every claim, and says "I don't have enough information" instead of
guessing.

## What I built

- **Corpus**: 7 real FAO/WorldFish (CGIAR) technical papers and farmer manuals
  (840 pages), fetched from their original open-access URLs — not a clean
  Kaggle CSV.
- **Pipeline**: PyPDFLoader → chunking → OpenAI embeddings → Chroma vector
  index → retrieval → GPT-4o-mini generation with a citation-and-abstention
  system prompt.
- **Evaluation harness** (the part I actually care about): a 43-question gold
  set and a custom LLM-as-judge that decomposes every answer into atomic
  claims and checks each one against the retrieved context — plus retrieval
  metrics (recall@k, MRR).
- **Service layer**: a FastAPI endpoint with an optional claim-level
  explainability view, a Streamlit demo UI, Docker packaging, a GitHub Actions
  CI gate that scores the pipeline on every push, and a live Hugging Face
  Spaces deployment.

Full source: [github.com/leesnar/GroundedRAG](https://github.com/leesnar/GroundedRAG)

## The finding I didn't expect

Going in, my assumption was simple: smaller chunks, more overlap, and a
deeper retrieval `k` should just make everything better. So I built a naive
baseline (1500-character chunks, no overlap, k=3) and compared it against a
tuned config (700 characters, 100 overlap, k=5) using the gold set:

| Metric | Baseline (untuned) | Tuned (production) |
|---|---|---|
| Recall@k | 88.6% | 91.4% |
| MRR | 0.75 | 0.79 |
| Mean faithfulness | 99.3% | 95.2% |
| Hallucination rate | 0.7% | 4.8% |

Retrieval got better, like I expected. Faithfulness got *worse* — which I did
not expect, and my first instinct was to assume it was judge noise. So I
pulled the specific low-faithfulness cases and read them:

- One question asked about a drainage canal height; the model answered with a
  suspiciously precise "30 cm minimum" that doesn't appear anywhere in the
  retrieved chunks.
- Another asked about Kenya maize export figures; the model produced numbers
  that weren't in the retrieved context. The page with the actual Kenya table
  wasn't among the 5 chunks retrieved — retrieval instead returned several
  overlapping fragments of the *same* page.

Real hallucinations, not judge noise. The mechanism I landed on: smaller
chunks packed into the same retrieval budget (k) cover less total context, so
on multi-fact questions the model sometimes fills a gap with a
plausible-sounding number, and duplicate same-page fragments can waste
retrieval slots that could have surfaced a different, more relevant page.

I kept the tuned config in production anyway — an answer the system can't
find is a guaranteed failure, and the citation trail still lets a human catch
a shaky number, so I'd rather optimize for coverage. But I wrote the
trade-off up honestly instead of only reporting the metric that improved, and
flagged rerankers / same-page deduplication as the next experiment rather
than pretending I'd solved it.

## What I'd tell another builder

1. **Build the eval harness before you trust any tuning decision.** I would
   have shipped "smaller chunks are better" as a one-line takeaway if I
   hadn't measured faithfulness separately from retrieval quality.
2. **Read your judge's low scores, don't just trust the aggregate.** The
   aggregate number told me something was wrong; the individual claim-level
   verdicts told me *what* was wrong and *why*.
3. **A citation trail is a safety net, not a substitute for faithfulness.**
   Grounded doesn't mean perfect — it means checkable. That distinction is
   the whole reason the explainability view exists.

## Try it

Live demo: [huggingface.co/spaces/snarrr/groundedRAG](https://huggingface.co/spaces/snarrr/groundedRAG)
Source, eval results, and full design write-up (`DECISIONS.md`):
[github.com/leesnar/GroundedRAG](https://github.com/leesnar/GroundedRAG)

---

### Framing variants (swap the closing paragraph per application)

**Fintech/banking:** The same architecture — retrieval, forced citation,
claim-level faithfulness scoring — is exactly what a credit-risk or
compliance explanation assistant needs: an answer that cites the specific
policy clause it came from, and a faithfulness score that tells a reviewer
whether to trust it. I'd be excited to bring this evaluation-first approach
to a lending or risk platform.

**Super-app/e-commerce:** Swap the corpus for product policies or merchant
documentation and this becomes a support-deflection assistant with a
measurable hallucination rate — the same discipline that matters for any
customer-facing generative feature at scale.

**Healthtech:** The abstention behavior and claim-level grounding map
directly onto clinical-guideline RAG, where "I don't know" has to be a valid,
frequent answer and every claim needs a citation a clinician can verify.

# CV / LinkedIn copy for GroundedRAG

Draft text — copy into your CV/LinkedIn and adjust tone/length to fit. All
numbers are pulled directly from `eval/results/report.md`; keep them exact if
you quote them (recruiters and interviewers do check GitHub).

## CV — Projects section

**GroundedRAG — Explainable, Evaluated RAG Assistant** | [GitHub](https://github.com/leesnar/GroundedRAG) | [Live demo](https://huggingface.co/spaces/snarrr/groundedRAG)
*Python, LangChain, OpenAI API, ChromaDB, FastAPI, Streamlit, Docker, GitHub Actions*

- Built a retrieval-augmented assistant grounded in 7 real FAO/CGIAR
  aquaculture technical papers (840 pages), with forced citation and
  abstention on out-of-scope questions.
- Designed and ran a from-scratch evaluation harness (43-question gold set,
  retrieval recall@k/MRR, custom LLM-as-judge atomic-claim faithfulness
  scoring) to measure retrieval tuning decisions instead of asserting them —
  identified and documented a real retrieval-vs-faithfulness trade-off
  (recall@k 88.6%→91.4%, faithfulness 99.3%→95.2%) rather than reporting only
  the metric that improved.
- Shipped a FastAPI service with a claim-level explainability endpoint, a
  Streamlit demo UI, Docker packaging, and a GitHub Actions CI gate that
  fails the build if evaluation metrics regress — deployed live on Hugging
  Face Spaces.

*(Shorter one-liner version, if space-constrained:)*
Built and evaluated a citation-grounded RAG assistant (LangChain, OpenAI,
ChromaDB) with a custom LLM-as-judge faithfulness harness, FastAPI+Streamlit
service, and CI-gated deployment to Hugging Face Spaces.

## LinkedIn headline

`AI/ML Engineer | RAG · LLM Evaluation · Python · Explainable AI`

(Swap "AI/ML Engineer" for whatever title you're targeting — Data Scientist,
AI Engineer, ML Engineer all fit given the project's scope.)

## LinkedIn About (paragraph to add/adapt)

I recently built GroundedRAG, an evaluated retrieval-augmented assistant for
aquaculture advisory — not just a chatbot demo, but a system where I measured
whether my tuning decisions actually helped. I built a custom LLM-as-judge
faithfulness harness, found and documented a real recall-vs-faithfulness
trade-off instead of only reporting the win, and shipped it end-to-end
(FastAPI, Docker, CI eval gate, live on Hugging Face Spaces). I'm looking for
[AI/ML/Data Science] roles where I can bring that same "prove it, don't just
ship it" approach.

## LinkedIn Featured entry

Title: **GroundedRAG — Explainable, Evaluated RAG Assistant**
Link: live demo URL (primary), GitHub as secondary link in the post text
Thumbnail: a screenshot of the Streamlit UI mid-answer, showing the citation
list and the claim-level grounding view (this is the single most
differentiating screenshot — it shows evaluation, not just generation)

## Keywords this project lets you truthfully claim

Python, SQL-adjacent (Chroma queries), RAG, LangChain, vector databases,
embeddings, prompt engineering, LLM evaluation, RAGAS-style metrics,
LLM-as-judge, hallucination detection, explainable AI, FastAPI, Docker,
CI/CD, GitHub Actions, Hugging Face Spaces deployment.

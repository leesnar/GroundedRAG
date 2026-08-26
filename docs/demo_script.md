# 2-minute demo video script (Loom/screen recording)

You record this yourself (screen + voice) — a working link + your own voice
narrating outperforms a polished-but-silent GIF. Rough timing below adds to
~2 minutes; don't script word-for-word, just hit these beats.

## Setup before recording
- Open the live Space (https://huggingface.co/spaces/snarrr/groundedRAG) in
  one tab, the GitHub repo in another.
- Restart the Space a few minutes before recording so it's warm (cold starts
  are slow and look bad on camera).
- Have `eval/results/report.md` open or visible in case you want to flash the
  metrics table.

## Beat 1 — the problem (0:00–0:20)
"Most RAG demos are a chatbot wrapped around a PDF, with no way to tell if
the answers are actually good. I wanted to fix that. This is GroundedRAG — an
assistant for smallholder fish farmers that answers only from real FAO
aquaculture guides, and I built an evaluation harness to actually prove it
works instead of just asserting it."

## Beat 2 — live in-corpus question (0:20–0:50)
- Type: *"What water quality parameters matter most for tilapia pond
  farming?"*
- While it loads: "It's retrieving from 840 pages of real FAO/CGIAR technical
  papers — not a toy dataset."
- When the answer appears: point at the citation numbers inline, then expand
  one source in the Sources section. "Every claim is cited back to an exact
  page."

## Beat 3 — the explainability view (0:50–1:15)
- Point at the claim-by-claim grounding section: "This is the part I'm
  actually proud of — each claim in the answer gets independently checked
  against the retrieved context by a separate LLM-as-judge call. Green means
  supported, and if something's not backed up, it shows up here, not hidden."

## Beat 4 — the abstention test (1:15–1:35)
- Type an out-of-corpus question: *"What's Bank Indonesia's current interest
  rate policy?"*
- "Watch — it doesn't guess." Point at the refusal message.
- "That matters more than it sounds: a wrong pH range or feed ratio here can
  kill a pond, so refusing to answer is the correct behavior, not a failure."

## Beat 5 — the evaluation finding (1:35–1:55)
- Flash the before/after metrics table (screen-share the README or
  report.md).
- "I compared a naive chunking config against a tuned one. Retrieval got
  better, but faithfulness actually dropped slightly — I could have hidden
  that, but I dug into the specific cases, confirmed they were real
  hallucinations, and wrote up the trade-off honestly. That's in
  DECISIONS.md if you want the full reasoning."

## Beat 6 — close (1:55–2:00)
"Full source, the eval harness, and the design decisions are all on GitHub —
link in the description. Thanks for watching."

## After recording
- Upload to Loom, get the shareable link.
- Add the Loom link to the top of the GitHub README (next to the live demo
  link) and to your LinkedIn Featured post.

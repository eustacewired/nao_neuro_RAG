# Latency study — phase 3: splitting condense / retrieve / generate

## Background

A benchmark of 150 exchanges (`latency_wav.csv`, 2026-11-26) found that every
question after the first in a conversation takes about 6.3s longer than the
first one. The server only timed retrieval+generation as a single combined
number, so the two could not be told apart. Prime suspect: `create_history_aware_retriever`
runs an extra LLM call (question-condensing) on every follow-up, and skips it
entirely when chat history is empty — a first question and a follow-up were
never doing the same work.

## What changed

`brain_server/rag_server.py`'s single `rag_chain.invoke()` call (prebuilt via
`create_history_aware_retriever` + `create_retrieval_chain`) was replaced with
the same three steps, written out explicitly so each can be timed on its own:

1. **CONDENSE** — `contextualize_prompt | llm | StrOutputParser()`, run only
   when `chat_history` is non-empty. Unchanged behaviour: a fresh question
   still skips this and goes straight to the retriever.
2. **RETRIEVE** — `retriever.invoke(condensed_question)`.
3. **GENERATE** — `question_answer_chain.invoke({input, chat_history, context})`.

`contextualize_prompt` and `system_prompt` were **not** edited — byte-identical
to before the split, so q1 numbers stay comparable with the original
150-exchange dataset. This phase was measurement only.

New fields in `/ask`'s `timing` dict (and the CSV, via `body_client/latency_log.py`):
`condense_ms`, `retrieve_ms`, `generate_ms`, `condensed_chars`, `condensed_question`.
`retrieval_plus_generation_ms` is kept, now equal to the sum of the three, so
old and new data stay comparable.

## Results — 30 runs × 5 fixed prompts (150 exchanges, `latency_split.csv`, 2026-12-08)

All 150 exchanges succeeded (0 failures, 0 retried attempts).

| stage                         | q1 median | q2+ median |
|--------------------------------|----------:|-----------:|
| condense_ms                    |         0 |       5998 |
| retrieve_ms                    |       586 |       1250 |
| generate_ms                    |      2752 |       2709 |
| retrieval_plus_generation_ms   |      3354 |       9998 |

`condensed_chars` (q2+, n=120): median **1208.5**, max 1458, min 577.

Per-question breakdown (`analyze_by_question.py`): q2/q3/q4/q5 all land in the
same 8–11s band for retr+gen, regardless of whether the question actually
needed pronoun resolution — only q3's "that" genuinely does; q2/q4/q5 are
standalone questions that, per the condensing prompt, should be "returned
unchanged".

## Finding

The condensing LLM call is not doing what it's prompted to do.
`contextualize_prompt` explicitly says: *"Do NOT answer the question, just
reformulate it if needed, otherwise return it unchanged."* In every q2–q5
sample inspected, the model instead wrote a full, multi-paragraph,
markdown-formatted **answer** (median 1208 chars) — not a short rewritten
question — which is then embedded and used as the retrieval query. Example
(`q2`, truncated to 300 chars):

> Here are some common strengths that people with ADHD often have:
> **Creative Thinking** - Often very imaginative and innovative - Good at
> thinking "outside the box" - Strong artistic abilities  **Hyperfocus** -
> Can become deeply absorbed in topics they are passionate about...

This single step accounts for the overwhelming majority of the q1→q2+ latency
gap: the `condense_ms` median (5998ms) alone is close to the originally
observed ~6.3s per-follow-up regression. `generate_ms` is essentially flat
(2752 → 2709ms); `retrieve_ms` roughly doubles (586 → 1250ms), plausibly
because embedding a ~1200-char paragraph costs more than embedding a short
question — a secondary effect riding on the same root cause.

## Recommendation (not yet implemented)

1. Cap `max_tokens` tightly on the condensing call (roughly 60–80) as an
   immediate backstop, independent of whether prompting alone ever fully
   fixes the model's behaviour.
2. Move the condensing step to a smaller/faster model (e.g. Claude Haiku)
   instead of reusing the generation model — reformulating a question doesn't
   need full Sonnet-level reasoning.

**Tradeoff:** a smaller model with a hard token cap could occasionally botch
a genuinely ambiguous pronoun-reference rewrite (like q3's "that"), so this
needs re-validating against the benchmark before being trusted — not
something to ship on the first try.

`contextualize_prompt` and `system_prompt` remain untouched pending explicit
go-ahead for the next phase.

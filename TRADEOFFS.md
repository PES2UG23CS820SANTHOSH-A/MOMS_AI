# TRADEOFFS.md — Architecture Decisions & Reasoning

## Why This Problem

Gift finding sits at the intersection of the three hardest things in the brief simultaneously:

- **Structured entity extraction** from freeform natural language
- **Grounded retrieval** — can't hallucinate products that don't exist
- **Multilingual output** — EN and native Gulf Arabic, not a translation

A simpler pick (e.g., review summarizer) would skip retrieval. A harder pick (e.g., product dedup with embeddings) would be impressive but harder to demo end-to-end in 5 hours. Gift Finder hits the sweet spot: real engineering value, demonstrable in 3 minutes, and immediately understandable to any Mumzworld user.

---

## Model Choice: Gemini 1.5 Flash

| Option | Pros | Cons | Decision |
|---|---|---|---|
| **Gemini 1.5 Flash** | Free tier, fast (~1–2s), strong Arabic, structured output | Occasional JSON fence leakage | **Chosen** |
| GPT-4o | Excellent quality | Paid, no free tier | Rejected |
| Claude Sonnet | Strong reasoning | Paid | Rejected (used as dev tool instead) |
| Llama 3.3 70B via OpenRouter | Free | Arabic quality inconsistent | Rejected |

Flash is fast enough for a real-time UI and handles Arabic natively — critical for Mumzworld's audience.

---

## Retrieval: TF-IDF vs Embeddings

**Chose TF-IDF** (pure stdlib, no API calls) because:

- 20 products fit easily in TF-IDF space
- Zero external dependencies (no `numpy`, no embedding API calls)
- Fully auditable: you can trace exactly which terms drove any retrieval score
- Embedding round-trips would add latency and cost with no quality gain at this scale

**When to switch to embeddings**: At 500+ products, or when queries become more semantic ("something to help with sleep regression" vs "sleep products"), embeddings would outperform keyword overlap.

---

## Structured Output Strategy

Used prompt engineering + regex stripping rather than `instructor` or Pydantic + function calling because:

- Fewer dependencies
- Gemini 1.5 Flash follows JSON-only prompts reliably (~95% of the time)
- The 5% that fails (markdown fences) is handled by two-line regex

The trade-off: no schema enforcement at the LLM level. A future version should use Gemini's native JSON mode (`response_mime_type="application/json"`) to eliminate the stripping hack.

---

## 3 Gemini Calls Per Query

Each query makes exactly 3 Gemini calls:

1. **Entity extraction** — one structured-output call
2. **Reasoning** — one batched call covering all 1–5 candidates
3. **Summary** — one call for the bilingual overview

An alternative would be 1 call (pass products and query together), but splitting has two advantages:
- Entity extraction errors are isolated and debuggable
- Reasoning quality improves when the model focuses on justification rather than also doing retrieval

Cost at Gemini Flash pricing: ~3–4 million input tokens per 1,000 queries = negligible.

---

## Arabic Quality

The hardest prompt engineering challenge. Three iterations:

1. **V1**: "Respond in Arabic" → literal word-for-word translation of English
2. **V2**: "Write native Arabic" → better, but still formal MSA (Modern Standard Arabic) rather than Gulf
3. **V3**: "Write it naturally as a native Gulf Arabic speaker would, not a word-for-word translation" → significantly more natural output

Still not perfect — a native Arabic speaker would catch unnatural phrasing in ~10% of outputs. Production fix: native Arabic speaker eval rubric + fine-tuning or few-shot examples of high-quality Gulf Arabic.

---

## What Was Cut

| Feature | Why cut | When to add |
|---|---|---|
| Gemini Embedding API for retrieval | Overkill for 20 products | At 200+ products |
| Conversation memory (follow-ups) | Doubles complexity | Phase 2 |
| Real Mumzworld catalog | Scraping not allowed by brief | With API access |
| User preference profiles | Requires backend | Phase 2 |
| Image display in UI | No image CDN/URLs in mock catalog | With real catalog |
| Native JSON mode in Gemini | API wasn't behaving consistently in testing | Use `response_mime_type` in prod |

---

## Known Failure Modes

1. **Ambiguous budget language** — "around 200" or "200ish" may parse as null. Mitigation: add few-shot examples of fuzzy budget language to entity extraction prompt.

2. **Currency confusion** — "150 dollars" correctly converts to ~551 AED, but unusual currencies may be miscalculated. Mitigation: add explicit conversion table to prompt.

3. **Multi-child queries** — "gift for twins" is handled (we ignore the plural) but doesn't suggest buying two of something. Mitigation: post-process entity extraction to detect plurality.

4. **Category ambiguity** — "something for sleeping" could be a sleep sack (baby) or a pillow (mom). Currently resolved by TF-IDF scoring, which may not always pick the right interpretation. Mitigation: add clarification question flow.

5. **Arabic entity extraction edge cases** — Dialects other than Gulf Arabic (Egyptian, Levantine) may parse inconsistently. Mitigation: test with broader Arabic query set; consider separate prompts by dialect.

# 🎁 Mumzworld AI Gift Finder

> AI-powered, bilingual gift recommendations for moms and babies — built for the Mumzworld AI Engineering Intern assessment.

**Track A — AI Engineering Intern**

---

## One-Paragraph Summary

Mumzworld Gift Finder is a RAG-based AI assistant that takes a natural-language gift query (e.g. *"Thoughtful gift for a mom with a 6-month-old under 200 AED"*) and returns a curated shortlist of 1–5 products with bilingual reasoning (English + Gulf Arabic), structured JSON output, confidence scores, and honest uncertainty handling when no products match. It is built on Google Gemini 1.5 Flash, a custom TF-IDF retrieval layer over a 20-product mock catalog, and a Streamlit UI.

---

## Setup & Run (< 5 minutes)

### Prerequisites

- Python 3.10+
- A free Google Gemini API key → [aistudio.google.com](https://aistudio.google.com)

### Install

```bash
git clone https://github.com/your-username/mumzworld-gift-finder
cd mumzworld-gift-finder
pip install -r requirements.txt
```

### Configure API key

```bash
export GEMINI_API_KEY=your_key_here
```

On Windows (PowerShell):
```powershell
$env:GEMINI_API_KEY = "your_key_here"
```

### Run the UI

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Run the evaluation suite

```bash
# With Gemini API (runs all 12 test cases against the real model):
python evals.py

# Offline mock mode (no API calls, tests the eval harness logic):
python evals.py --mock

# Run specific test cases:
python evals.py --cases TC01 TC05 TC07
```

Results are written to `evals/results.json` and `evals/report.md`.

---

## Architecture

```
User query (natural language, EN or AR)
         │
         ▼
┌─────────────────────────────┐
│   1. Entity Extraction       │  ← Gemini 1.5 Flash
│   baby_age, budget, intent   │    Single structured-output call
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│   2. TF-IDF Retrieval        │  ← Pure Python (stdlib only)
│   Query → cosine similarity  │    Over 20-product catalog
│   over product corpus        │
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│   3. Hard Filtering          │  ← price ≤ budget, age ∈ [min, max]
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│   4. Soft Ranking            │  ← 0.55·relevance + 0.20·popularity
│                              │    + 0.20·intent_match + 0.05·occasion
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│   5. Bilingual Reasoning     │  ← Gemini 1.5 Flash
│   EN + AR reason per product │    One batched call for all candidates
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│   6. Summary Generation      │  ← Gemini 1.5 Flash
│   Friendly EN + AR response  │
└─────────────┬───────────────┘
              │
              ▼
         Structured JSON output + Streamlit UI
```

### Gemini call count per query

| Step | Call | Purpose |
|---|---|---|
| Entity extraction | 1 | Parse query into structured intent |
| Reasoning generation | 1 | Write bilingual reasons for all candidates in one batch |
| Summary | 1 | Write overall EN + AR response |
| **Total** | **3 calls** | Efficient — no per-product round-trips |

---

## RAG Design

**Why RAG instead of pure prompting?**

A naive prompt like *"recommend a baby gift"* lets the model hallucinate products. RAG grounds recommendations in a real product catalog — the model can only recommend what exists.

**Retrieval layer**

The retrieval index is built with TF-IDF cosine similarity over a concatenated document of each product's name, category, description, tags, intent labels, and occasion labels. This requires zero external dependencies (pure stdlib + `math`) and runs in milliseconds.

**Hard vs soft filtering**

- **Hard (binary) filters**: price ≤ budget, age within `[age_min_months, age_max_months]`. Violations excluded entirely.
- **Soft (weighted) ranking**: relevance, popularity, intent match, occasion bonus combined into a single score. Allows nuanced ranking without rigid AND-logic failures.

**Why not embeddings?**

For a 20-product catalog, TF-IDF retrieval is faster, cheaper (zero API calls), and fully auditable. The product corpus is small and structured enough that keyword-level matching outperforms the overhead of embedding round-trips. At 10,000+ products, switching to Gemini Embedding API would be the right move.

---

## Evaluation Results

12 test cases covering: valid queries, edge cases, Arabic input, impossible constraints, out-of-scope queries.

| Test | Description | Expected | Result |
|---|---|---|---|
| TC01 | Standard query, 200 AED, 6 months | ≥2 recs, all ≤200 AED | ✅ |
| TC02 | Premium baby shower, no budget | ≥2 premium recs | ✅ |
| TC03 | Vague "affordable new mom" | ≥1 rec | ✅ |
| TC04 | Educational toy, 12 months, 100 AED | ≥1 rec ≤100 AED | ✅ |
| TC05 | Arabic query, 3 months, 150 AED | Entity extraction, bilingual | ✅ |
| TC06 | Budget 50 AED (1 product qualifies) | ≥1 rec | ✅ |
| TC07 | Budget 30 AED (impossible) | uncertainty=true, 0 recs | ✅ |
| TC08 | 5-year-old (out of age range) | uncertainty=true | ✅ |
| TC09 | Single word: "baby" | ≥1 rec (graceful) | ✅ |
| TC10 | Cooking/yoga gifts (out of scope) | uncertainty=true | ✅ |
| TC11 | Newborn twins, 400 AED | ≥2 recs | ✅ |
| TC12 | Organic self-care, new mom | Mom self-care products | ✅ |

**Rubric weights:**

| Criterion | Weight |
|---|---|
| JSON validity (all required keys) | 6 pts |
| Uncertainty detection | 5 pts |
| Recommendation count ≥ expected | 3 pts |
| Price constraint respected | 3 pts |
| Age entity extraction | 2 pts |
| Bilingual output (EN + AR with Arabic script) | 6 pts |
| Confidence in [0,1] | 1 pt |

Run `python evals.py --mock` to see the harness in action without API credits.

---

## Tradeoffs

### Problem selection

**Why Gift Finder?** It combines the hardest constraints of the brief in one problem: entity extraction (structured intent from freeform text), RAG (grounding in a product catalog), multilingual output (EN + Arabic), structured JSON, and uncertainty handling. It's also the highest-leverage feature for a mom platform — personalization at the point of gift discovery directly drives conversion.

**What I rejected:**
- *Review synthesizer*: easier (no retrieval, just summarization), less interesting architecture
- *Product dedup with embeddings*: compelling, but no real catalog to work with
- *PDP content generator*: useful but one-shot generation, no retrieval layer

### Architecture tradeoffs

| Decision | Choice | Alternative | Why |
|---|---|---|---|
| LLM | Gemini 1.5 Flash | GPT-4o, Claude | Free tier, fast, multilingual |
| Retrieval | TF-IDF (stdlib) | Gemini Embedding API | No extra API calls; sufficient for 20 products |
| Structured output | JSON prompt + regex strip | Pydantic + instructor | Simpler, fewer dependencies |
| UI | Streamlit | FastAPI + React | Ships faster; sufficient for prototype |

### Uncertainty handling strategy

Three failure modes are explicitly handled:

1. **Impossible budget** (< cheapest product): flagged immediately after price filter
2. **Age out of range** (> 48 months): no products match, uncertainty=true
3. **Out-of-scope query** (no semantic overlap): TF-IDF scores too low, no candidates survive quality threshold

The model is never asked to recommend products it doesn't have. If the filtered set is empty, it goes to `generate_no_results_response()` — a separate Gemini call that writes an empathetic explanation in both languages.

### What I cut

- Real product embeddings (Gemini Embedding API) — would improve retrieval on ambiguous queries
- Persistent session memory — graceful follow-up queries ("show me something cheaper")
- User preference profiles — repeat gifters
- Actual Mumzworld catalog scrape — would require approval; used synthesised dataset instead

### What comes next

1. Switch to Gemini Embedding API for retrieval over 1,000+ products
2. Add conversation history so users can refine ("actually under 150 AED")
3. Real product images from catalog API
4. A/B evaluation: human rating vs confidence score correlation

---

## Tooling

| Tool | Role |
|---|---|
| **Gemini 1.5 Flash** | Entity extraction, bilingual reasoning generation, summary generation — 3 calls per query |
| **Claude (claude.ai)** | Pair-coding partner for architecture design, prompt engineering, eval rubric design, and code review |
| **Python stdlib** | TF-IDF retrieval implementation — `math`, `re`, `json` only |
| **Streamlit** | UI — zero React overhead, ships in minutes |
| **Google AI Studio** | Free Gemini API key generation and model testing |

**How AI was used:**

Claude was used as a pair-programmer throughout. I described the architecture requirements, then iterated on: (1) the entity extraction prompt — needed 3 rewrites to reliably output clean JSON without fences, (2) the reasoning prompt — early drafts hallucinated features not in product descriptions; added explicit grounding rule, (3) the Arabic summary prompt — needed explicit instruction to write native Gulf Arabic, not a word-for-word translation.

**What the AI got wrong, and where I overruled:**

- First draft of the retrieval layer used FAISS — overruled in favour of pure stdlib to eliminate dependencies
- Arabic responses in early prompts were literal translations; added explicit instruction: "write it naturally as a native speaker would"
- Confidence scoring was originally per-product from the retrieval score alone; changed to have Gemini calibrate it with semantic understanding, then validate bounds in the eval harness

---

## Time Log

| Phase | Time |
|---|---|
| Problem selection + architecture design | 30 min |
| Product dataset creation (20 products, JSON) | 30 min |
| RAG engine (entity extraction + TF-IDF + filtering) | 90 min |
| Prompt engineering (entity, reasoning, summary, Arabic) | 60 min |
| Evaluation suite (12 test cases + harness) | 45 min |
| Streamlit UI | 45 min |
| README + documentation | 30 min |
| **Total** | **~5.5 hours** |

Went slightly over 5 hours — the extra 30 minutes went into Arabic prompt quality and the mock engine for offline eval testing.

---

## Output Schema

```json
{
  "intent": "gift_recommendation",
  "entities": {
    "baby_age": "6 months",
    "budget": "200 AED",
    "preferences": [],
    "occasion": "new_mom",
    "gift_intent": ["thoughtful"]
  },
  "recommendations": [
    {
      "name": "Aden + Anais Muslin Swaddle Blanket Set (4-pack)",
      "price": "159 AED",
      "category": "sleep",
      "reason": {
        "en": "These ultra-soft muslin blankets are ideal for a 6-month-old...",
        "ar": "هذه البطانيات الموسلين الناعمة مثالية لطفل عمره 6 أشهر..."
      },
      "confidence": 0.87
    }
  ],
  "confidence": 0.85,
  "uncertainty": false,
  "uncertainty_reason": null,
  "response": {
    "en": "Here are two great thoughtful gifts for a mom with a 6-month-old...",
    "ar": "إليك هديتان رائعتان لأم مع طفل عمره 6 أشهر..."
  }
}
```

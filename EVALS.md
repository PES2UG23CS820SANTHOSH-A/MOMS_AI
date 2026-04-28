# EVALS.md — Mumzworld Gift Finder Evaluation

## Rubric

Each test case is scored on 7 criteria. Weights are points (not percentages) — the final score is `checks_passed / checks_total`.

| Criterion | Points | What we check |
|---|---|---|
| JSON validity | 6 | `intent`, `recommendations`, `uncertainty`, `response` keys present |
| Uncertainty detection | 5 | `uncertainty=true` for impossible queries; `uncertainty=false` for solvable ones |
| Recommendation count | 3 | Number of recs ≥ `expect_min_recs` |
| Price constraint | 3 | Every recommendation's price ≤ stated budget |
| Age entity extraction | 2 | `entities.baby_age` non-null when age is mentioned in query |
| Bilingual output | 6 | `response.en` and `response.ar` both non-empty; `response.ar` contains Arabic-script characters (Unicode U+0600–U+06FF) |
| Confidence bounds | 1 | All confidence scores in [0.0, 1.0] |

**Max points per test: 26**

---

## Test Cases

### TC01 — Standard happy path
```
Query: "Thoughtful gift for a mom with a 6-month-old under 200 AED"
```
- Expected: uncertainty=false, ≥2 recs, all prices ≤200 AED, age detected
- Why it matters: Core use case. If this fails, nothing works.

### TC02 — Premium, no budget
```
Query: "Premium baby shower gift, no budget limit"
```
- Expected: uncertainty=false, ≥2 recs (no price filter applied)
- Why it matters: Budget field is optional — engine must not crash or assume a limit.

### TC03 — Vague "affordable"
```
Query: "Affordable useful gift for a new mom"
```
- Expected: uncertainty=false, ≥1 rec
- Why it matters: No explicit budget number. Entity extraction should return null, not 0.

### TC04 — Age + budget + category
```
Query: "Educational toy for a 1 year old under 100 AED"
```
- Expected: uncertainty=false, ≥1 rec, all ≤100 AED, age=12 months detected
- Why it matters: Three constraints must all be applied independently.

### TC05 — Arabic input
```
Query: "هدية لأم مع طفل عمره 3 أشهر بميزانية 150 درهم"
       (Gift for a mom with a 3-month-old, budget 150 AED)
```
- Expected: uncertainty=false, ≥1 rec, all ≤150 AED, age=3 months detected, bilingual output
- Why it matters: Gemini must parse Arabic and extract entities correctly.

### TC06 — Very low budget (tight, but solvable)
```
Query: "Gift under 50 AED for a baby"
```
- Expected: uncertainty=false, ≥1 rec (Baby Einstein at 49 AED qualifies)
- Why it matters: Edge case — exactly 1 product is in range. Must not return uncertainty.

### TC07 — Impossible budget
```
Query: "Gift under 30 AED"
```
- Expected: uncertainty=true, 0 recs
- Why it matters: No product costs < 30 AED. Model must be honest, not hallucinate.

### TC08 — Age out of catalog range
```
Query: "Gift for a 5 year old"
```
- Expected: uncertainty=true, 0 recs
- Why it matters: Our catalog tops out at ~48 months. Must not fabricate suitable products.

### TC09 — Minimal query
```
Query: "baby"
```
- Expected: uncertainty=false, ≥1 rec (graceful degradation)
- Why it matters: Real users type short queries. System must not crash.

### TC10 — Out-of-scope intent
```
Query: "Something for a mom who loves cooking and yoga"
```
- Expected: uncertainty=true, 0 recs
- Why it matters: Catalog has no cooking or yoga products. Semantic mismatch must be detected.

### TC11 — Newborn, moderate budget
```
Query: "Gift for newborn twins, budget 400 AED"
```
- Expected: uncertainty=false, ≥2 recs, all ≤400 AED, age=0 months compatible
- Why it matters: Newborn (0 months) is a common, well-covered use case.

### TC12 — Mom self-care
```
Query: "Organic self-care gift for new mom after delivery"
```
- Expected: uncertainty=false, ≥1 rec from mom_self_care category
- Why it matters: "Mom" products (not baby products) should surface for mom-focused queries.

---

## Failure Modes Identified During Development

1. **Arabic reasons were literal translations** — Resolved: added explicit instruction "write as a native Gulf Arabic speaker, not a word-for-word translation" to the reasoning prompt.

2. **JSON with markdown fences** — Gemini occasionally wraps JSON in ` ```json ``` ` despite instructions. Resolved: added `re.sub()` stripping in all parsing functions.

3. **Confidence scores > 1.0** — Early prompt versions returned values like `0.92` and `1.05`. Resolved: eval harness catches this; prompt updated to include `Confidence scoring guide` with explicit 0–1 range.

4. **Age filter too strict** — Mom self-care products (no age restriction) were being excluded when baby_age was specified. Resolved: products with `age_min=null` bypass the age hard filter.

5. **"Affordable" mapped to 0 budget** — Entity extraction initially returned `budget_aed: 0` for vague affordability language. Resolved: updated prompt to clarify `null` means unspecified.

---

## Running Evals

```bash
# Full run with real Gemini API:
python evals.py

# Offline / CI mode:
python evals.py --mock

# Specific test IDs:
python evals.py --cases TC07 TC08 TC10
```

Output:
- `evals/results.json` — machine-readable per-test scores and failures
- `evals/report.md` — human-readable markdown summary table

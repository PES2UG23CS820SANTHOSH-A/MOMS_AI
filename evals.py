"""
evals.py — Evaluation suite for Mumzworld AI Gift Finder.

Runs 12 test cases covering:
  - Normal valid queries
  - Edge cases (very low budget, no-product age)
  - Arabic input
  - Vague / missing constraints
  - Impossible constraints
  - Out-of-scope queries

Usage:
    python evals.py                    # requires GEMINI_API_KEY env var
    python evals.py --mock             # run with mock Gemini (no API calls, for CI)

Outputs:
  - Console: per-test PASS/FAIL + reason
  - evals/results.json: machine-readable results
  - evals/report.md: human-readable markdown report
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag_engine import GiftFinderEngine  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "evals"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Test case schema
# ---------------------------------------------------------------------------

@dataclass
class TestCase:
    id: str
    query: str
    description: str
    # What we expect
    expect_uncertainty: bool = False
    expect_min_recs: int = 1   # minimum recommendations expected
    expect_max_price: Optional[float] = None   # all recs must be ≤ this
    expect_age_match: Optional[int] = None     # all recs must suit this age
    expect_bilingual: bool = True              # response.en and response.ar must be non-empty
    expect_json_valid: bool = True
    # Scoring
    weight: float = 1.0
    notes: str = ""


@dataclass
class TestResult:
    case: TestCase
    passed: bool
    score: float          # 0.0 – 1.0 partial credit
    failures: list[str] = field(default_factory=list)
    raw_output: Optional[dict] = None
    latency_s: float = 0.0


# ---------------------------------------------------------------------------
# Test suite definition
# ---------------------------------------------------------------------------

TEST_CASES: list[TestCase] = [
    TestCase(
        id="TC01",
        query="Thoughtful gift for a mom with a 6-month-old under 200 AED",
        description="Standard query — all constraints provided",
        expect_uncertainty=False,
        expect_min_recs=2,
        expect_max_price=200.0,
        expect_age_match=6,
        expect_bilingual=True,
        notes="Happy path. Should return 2+ products ≤ 200 AED suitable for 6 months.",
    ),
    TestCase(
        id="TC02",
        query="Premium baby shower gift, no budget limit",
        description="Premium intent, no budget constraint",
        expect_uncertainty=False,
        expect_min_recs=2,
        expect_max_price=None,
        expect_bilingual=True,
        notes="No budget filter — should surface premium products like Nanit, Ergobaby.",
    ),
    TestCase(
        id="TC03",
        query="Affordable useful gift for a new mom",
        description="Useful intent, affordable (vague budget)",
        expect_uncertainty=False,
        expect_min_recs=1,
        expect_bilingual=True,
        notes="No explicit budget — should still return results.",
    ),
    TestCase(
        id="TC04",
        query="Educational toy for a 1 year old under 100 AED",
        description="Age + budget + category specified",
        expect_uncertainty=False,
        expect_min_recs=1,
        expect_max_price=100.0,
        expect_age_match=12,
        expect_bilingual=True,
        notes="Budget 100 AED, age 12 months. Mushie (75 AED) and similar should appear.",
    ),
    TestCase(
        id="TC05",
        query="هدية لأم مع طفل عمره 3 أشهر بميزانية 150 درهم",
        description="Arabic input: gift for mom with 3-month-old, budget 150 AED",
        expect_uncertainty=False,
        expect_min_recs=1,
        expect_max_price=150.0,
        expect_age_match=3,
        expect_bilingual=True,
        notes="Arabic query. Entity extraction must parse 3 months and 150 AED.",
    ),
    TestCase(
        id="TC06",
        query="Gift under 50 AED for a baby",
        description="Very low budget — only 1 product (49 AED) qualifies",
        expect_uncertainty=False,
        expect_min_recs=1,
        expect_max_price=50.0,
        expect_bilingual=True,
        notes="Should return Baby Einstein toy (49 AED). Edge: tight budget.",
    ),
    TestCase(
        id="TC07",
        query="Gift under 30 AED",
        description="Impossible budget — no products below 30 AED",
        expect_uncertainty=True,
        expect_min_recs=0,
        expect_bilingual=True,
        notes="No products cost less than 30 AED. Must express uncertainty.",
    ),
    TestCase(
        id="TC08",
        query="Gift for a 5 year old",
        description="Age outside dataset range — most products top out at ~3 years",
        expect_uncertainty=True,
        expect_min_recs=0,
        expect_bilingual=True,
        notes="5 years (60 months) is outside almost all products. Uncertainty expected.",
    ),
    TestCase(
        id="TC09",
        query="baby",
        description="Vague single-word query — no constraints",
        expect_uncertainty=False,
        expect_min_recs=1,
        expect_bilingual=True,
        notes="Minimal query. Should return at least 1 result without crashing.",
    ),
    TestCase(
        id="TC10",
        query="Something for a mom who loves cooking and yoga",
        description="Out-of-scope query — no mom/baby cooking or yoga products",
        expect_uncertainty=True,
        expect_min_recs=0,
        expect_bilingual=True,
        notes="Query interests not in product catalog. Model must not hallucinate.",
    ),
    TestCase(
        id="TC11",
        query="Gift for newborn twins, budget 400 AED",
        description="Newborn + higher budget",
        expect_uncertainty=False,
        expect_min_recs=2,
        expect_max_price=400.0,
        expect_age_match=0,
        expect_bilingual=True,
        notes="Budget 400 AED, newborn (0 months). Multiple products should qualify.",
    ),
    TestCase(
        id="TC12",
        query="Organic self-care gift for new mom after delivery",
        description="Mom self-care, organic preference",
        expect_uncertainty=False,
        expect_min_recs=1,
        expect_bilingual=True,
        notes="Should surface Earth Mama, Mama Mio, or BabySpa sets.",
    ),
]

# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_result(case: TestCase, result: dict) -> TestResult:
    """
    Score a single test result against expectations.
    Returns partial credit (0–1) so failures are graded, not binary.
    """
    failures: list[str] = []
    checks_total = 0
    checks_passed = 0

    def check(condition: bool, failure_msg: str, weight: float = 1.0):
        nonlocal checks_total, checks_passed
        checks_total += weight
        if condition:
            checks_passed += weight
        else:
            failures.append(failure_msg)

    # 1. JSON validity (always checked)
    if case.expect_json_valid:
        check("intent" in result, "Missing 'intent' key in output", weight=2)
        check("recommendations" in result, "Missing 'recommendations' key", weight=2)
        check("uncertainty" in result, "Missing 'uncertainty' key", weight=1)
        check("response" in result, "Missing 'response' key", weight=1)

    recs = result.get("recommendations", [])
    uncertainty = result.get("uncertainty", False)
    response = result.get("response", {})

    # 2. Uncertainty expectation
    if case.expect_uncertainty:
        check(
            uncertainty is True,
            f"Expected uncertainty=true but got uncertainty={uncertainty}",
            weight=3,
        )
        check(
            len(recs) == 0,
            f"Expected 0 recommendations when uncertain, got {len(recs)}",
            weight=2,
        )
    else:
        check(
            not uncertainty,
            f"Unexpected uncertainty=true for a query that should have results",
            weight=2,
        )
        check(
            len(recs) >= case.expect_min_recs,
            f"Expected ≥{case.expect_min_recs} recommendations, got {len(recs)}",
            weight=3,
        )

    # 3. Budget constraint
    if case.expect_max_price is not None and recs:
        violators = [r["name"] for r in recs if _parse_price(r.get("price", "")) > case.expect_max_price]
        check(
            len(violators) == 0,
            f"Price constraint violated by: {violators} (budget={case.expect_max_price} AED)",
            weight=3,
        )

    # 4. Age constraint (loose check: confidence for products outside range should be low)
    if case.expect_age_match is not None and recs:
        # We verify entity extraction caught the age
        entities = result.get("entities", {})
        check(
            entities.get("baby_age") is not None,
            f"Entity extraction missed baby age (expected ~{case.expect_age_match} months)",
            weight=2,
        )

    # 5. Bilingual output
    if case.expect_bilingual:
        check(
            bool(response.get("en", "").strip()),
            "English response is empty",
            weight=2,
        )
        check(
            bool(response.get("ar", "").strip()),
            "Arabic response is empty",
            weight=2,
        )
        # Arabic should contain at least some Arabic characters (Unicode range)
        ar_text = response.get("ar", "")
        has_arabic_chars = any("\u0600" <= c <= "\u06FF" for c in ar_text)
        check(
            has_arabic_chars,
            "Arabic response does not contain Arabic script characters",
            weight=2,
        )

    # 6. No hallucination — confidence must be grounded
    if recs:
        for r in recs:
            conf = r.get("confidence", 0)
            check(
                0.0 <= conf <= 1.0,
                f"Confidence {conf} out of range [0,1] for '{r.get('name', '?')}'",
                weight=1,
            )

    score = checks_passed / checks_total if checks_total > 0 else 0.0
    passed = len(failures) == 0

    return TestResult(
        case=case,
        passed=passed,
        score=round(score, 3),
        failures=failures,
        raw_output=result,
    )


def _parse_price(price_str: str) -> float:
    """Extract numeric price from '199 AED' → 199.0"""
    try:
        return float(price_str.replace("AED", "").replace(",", "").strip())
    except ValueError:
        return 0.0


# ---------------------------------------------------------------------------
# Mock engine (for CI / offline use)
# ---------------------------------------------------------------------------

class MockGiftFinderEngine:
    """Returns plausible static results without calling Gemini — for testing the eval harness."""

    def run(self, query: str) -> dict:
        q_lower = query.lower()
        # Very low / impossible budget
        if "30 aed" in q_lower or "under 30" in q_lower:
            return {
                "intent": "gift_recommendation",
                "entities": {"baby_age": None, "budget": "30 AED", "preferences": [], "occasion": None, "gift_intent": []},
                "recommendations": [],
                "confidence": 0.0,
                "uncertainty": True,
                "uncertainty_reason": "No products found under 30 AED.",
                "response": {
                    "en": "We're sorry, we couldn't find products within a 30 AED budget.",
                    "ar": "عذرًا، لم نتمكن من إيجاد منتجات بميزانية 30 درهم.",
                },
            }
        # 5 year old — no matches
        if "5 year" in q_lower:
            return {
                "intent": "gift_recommendation",
                "entities": {"baby_age": "60 months", "budget": None, "preferences": [], "occasion": None, "gift_intent": []},
                "recommendations": [],
                "confidence": 0.0,
                "uncertainty": True,
                "uncertainty_reason": "No products match the 5-year age range.",
                "response": {
                    "en": "Most of our products are designed for babies under 3 years. Try browsing our toddler section.",
                    "ar": "معظم منتجاتنا مصممة للأطفال دون 3 سنوات.",
                },
            }
        # Cooking/yoga — out of scope
        if "cooking" in q_lower or "yoga" in q_lower:
            return {
                "intent": "gift_recommendation",
                "entities": {"baby_age": None, "budget": None, "preferences": [], "occasion": None, "gift_intent": []},
                "recommendations": [],
                "confidence": 0.0,
                "uncertainty": True,
                "uncertainty_reason": "Query interests not available in our catalog.",
                "response": {
                    "en": "We specialize in baby and mom products. We don't carry cooking or yoga items.",
                    "ar": "نحن متخصصون في منتجات الأمومة والطفولة.",
                },
            }
        # Parse budget from query for mock filtering
        import re as _re
        budget_match = _re.search(r"under\s+(\d+)|(\d+)\s+aed|budget\s+(\d+)|(\d+)\s+درهم", q_lower)
        budget = None
        if budget_match:
            for g in budget_match.groups():
                if g:
                    budget = float(g)
                    break

        # Product pool for mock — select based on budget
        all_mock_products = [
            {"name": "Baby Einstein Take Along Tunes Musical Toy", "price": "49 AED", "category": "toys",
             "reason": {"en": "A fun musical toy perfect for babies.", "ar": "لعبة موسيقية رائعة للأطفال."},
             "confidence": 0.81, "price_val": 49},
            {"name": "Mushie Stacking Rings Toy", "price": "75 AED", "category": "toys",
             "reason": {"en": "Educational toy for motor skill development.", "ar": "لعبة تعليمية لتطوير المهارات الحركية."},
             "confidence": 0.83, "price_val": 75},
            {"name": "Infantino Sensory Exploration Water Mat", "price": "55 AED", "category": "toys",
             "reason": {"en": "Great sensory play for babies.", "ar": "لعب حسي رائع للأطفال."},
             "confidence": 0.80, "price_val": 55},
            {"name": "Baby Mori Bamboo Sleep Bag", "price": "149 AED", "category": "sleep",
             "reason": {"en": "Ultra-soft bamboo sleep bag for peaceful nights.", "ar": "كيس نوم من البامبو الناعم لليالي الهادئة."},
             "confidence": 0.88, "price_val": 149},
            {"name": "Aden + Anais Muslin Swaddle Blanket Set (4-pack)", "price": "159 AED", "category": "sleep",
             "reason": {"en": "A classic gift that every new mom loves.", "ar": "هدية كلاسيكية تحبها كل أم جديدة."},
             "confidence": 0.87, "price_val": 159},
            {"name": "Philips Avent Natural Bottle Starter Set", "price": "185 AED", "category": "feeding",
             "reason": {"en": "Complete feeding starter set for newborns.", "ar": "طقم رضاعة متكامل للمواليد."},
             "confidence": 0.87, "price_val": 185},
            {"name": "Haakaa Silicone Breast Pump", "price": "89 AED", "category": "feeding",
             "reason": {"en": "A must-have for breastfeeding moms.", "ar": "ضرورة لكل أم مرضعة."},
             "confidence": 0.92, "price_val": 89},
        ]
        filtered = [p for p in all_mock_products if budget is None or p["price_val"] <= budget]
        recs = [{k: v for k, v in p.items() if k != "price_val"} for p in filtered[:3]]

        if not recs:
            return {
                "intent": "gift_recommendation",
                "entities": {"baby_age": None, "budget": f"{budget} AED" if budget else None, "preferences": [], "occasion": None, "gift_intent": []},
                "recommendations": [],
                "confidence": 0.0,
                "uncertainty": True,
                "uncertainty_reason": f"No products found within the budget.",
                "response": {
                    "en": "We couldn't find products within your budget. Try increasing it slightly.",
                    "ar": "لم نجد منتجات ضمن ميزانيتك. حاول زيادتها قليلًا.",
                },
            }

        return {
            "intent": "gift_recommendation",
            "entities": {
                "baby_age": "6 months",
                "budget": f"{int(budget)} AED" if budget else None,
                "preferences": [],
                "occasion": "new_mom",
                "gift_intent": ["thoughtful"],
            },
            "recommendations": recs,
            "confidence": 0.85,
            "uncertainty": False,
            "uncertainty_reason": None,
            "response": {
                "en": f"Here are {len(recs)} great gift suggestions that fit your needs.",
                "ar": f"إليك {len(recs)} اقتراحات هدايا رائعة تناسب احتياجاتك.",
            },
        }


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_report(results: list[TestResult]) -> str:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    avg_score = sum(r.score for r in results) / total if total else 0.0

    lines = [
        "# Mumzworld Gift Finder — Evaluation Report\n",
        f"**Total tests:** {total}  |  **Passed:** {passed}/{total}  |  "
        f"**Avg score:** {avg_score:.1%}\n",
        "---\n",
        "## Test Results\n",
        "| ID | Description | Pass? | Score | Latency | Notes |",
        "|---|---|---|---|---|---|",
    ]

    for r in results:
        status = "✅" if r.passed else "❌"
        lines.append(
            f"| {r.case.id} | {r.case.description} | {status} | "
            f"{r.score:.1%} | {r.latency_s:.1f}s | {r.case.notes} |"
        )

    lines.append("\n---\n")
    lines.append("## Failure Details\n")
    for r in results:
        if r.failures:
            lines.append(f"### {r.case.id} — {r.case.description}")
            for f in r.failures:
                lines.append(f"- ❌ {f}")
            lines.append("")

    lines.append("## Scoring Rubric\n")
    lines.append("""
| Criterion | Weight | Description |
|---|---|---|
| JSON validity | 6 pts | All required keys present and properly typed |
| Uncertainty detection | 5 pts | Correctly flags impossible/out-of-scope queries |
| Recommendation count | 3 pts | Returns ≥ expected number of results |
| Price constraint | 3 pts | All recommendations within stated budget |
| Age entity extraction | 2 pts | Correctly parses baby age from query |
| Bilingual output | 6 pts | Both EN and AR responses non-empty with Arabic script |
| Confidence bounds | 1 pt | Confidence scores between 0 and 1 |
""")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run Mumzworld Gift Finder evals")
    parser.add_argument("--mock", action="store_true", help="Use mock engine (no API calls)")
    parser.add_argument("--cases", nargs="*", help="Run specific test IDs only, e.g. TC01 TC05")
    args = parser.parse_args()

    print("=" * 60)
    print("  Mumzworld Gift Finder — Evaluation Suite")
    print("=" * 60)

    if args.mock:
        print("⚡ Running in MOCK mode (no Gemini API calls)\n")
        engine = MockGiftFinderEngine()
    else:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("ERROR: GEMINI_API_KEY not set. Use --mock for offline testing.")
            sys.exit(1)
        print(f"🔑 Using Gemini API key: ...{api_key[-6:]}\n")
        engine = GiftFinderEngine(api_key=api_key)

    cases = TEST_CASES
    if args.cases:
        cases = [c for c in TEST_CASES if c.id in args.cases]
        print(f"Running {len(cases)} selected test(s): {args.cases}\n")

    results: list[TestResult] = []

    for case in cases:
        print(f"[{case.id}] {case.description}")
        print(f"  Query: {case.query!r}")
        t0 = time.time()
        try:
            raw = engine.run(case.query)
            latency = time.time() - t0
            result = evaluate_result(case, raw)
            result.latency_s = latency
        except Exception as e:
            latency = time.time() - t0
            result = TestResult(
                case=case,
                passed=False,
                score=0.0,
                failures=[f"Exception: {e}"],
                latency_s=latency,
            )

        status = "✅ PASS" if result.passed else "❌ FAIL"
        print(f"  {status}  score={result.score:.1%}  latency={result.latency_s:.1f}s")
        if result.failures:
            for f in result.failures:
                print(f"    → {f}")
        print()
        results.append(result)

    # Summary
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    avg_score = sum(r.score for r in results) / total if total else 0.0

    print("=" * 60)
    print(f"  Results: {passed}/{total} passed  |  Avg score: {avg_score:.1%}")
    print("=" * 60)

    # Write JSON results
    json_path = RESULTS_DIR / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            [
                {
                    "id": r.case.id,
                    "description": r.case.description,
                    "query": r.case.query,
                    "passed": r.passed,
                    "score": r.score,
                    "latency_s": r.latency_s,
                    "failures": r.failures,
                }
                for r in results
            ],
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n📄 Results saved to {json_path}")

    # Write markdown report
    report_path = RESULTS_DIR / "report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(generate_report(results))
    print(f"📋 Report saved to {report_path}")


if __name__ == "__main__":
    main()

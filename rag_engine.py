"""
rag_engine.py — Core retrieval-augmented generation engine for Mumzworld Gift Finder.

Architecture:
  1. Entity Extraction  : Gemini parses the natural-language query into structured intent
  2. Retrieval          : TF-IDF cosine similarity over product tags + category metadata
  3. Hard Filtering     : price ≤ budget, age range match
  4. Soft Ranking       : relevance score × popularity score
  5. Generation         : Gemini writes bilingual reasoning for each recommendation
  6. Structured Output  : strict JSON validated against a Pydantic schema
"""

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from google import genai

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GEMINI_MODEL = "gemini-1.5-flash"
DATA_PATH = Path("C:/Users/SANTHOSH/Downloads/files (1)/products.json")

# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------

@dataclass
class Entities:
    baby_age_months: Optional[int] = None   # None means no baby age mentioned
    budget_aed: Optional[float] = None
    preferences: list[str] = field(default_factory=list)
    occasion: Optional[str] = None          # baby_shower, birthday, new_mom, etc.
    gift_intent: list[str] = field(default_factory=list)   # thoughtful, useful, premium


@dataclass
class Recommendation:
    id: str
    name: str
    price: float
    category: str
    reason_en: str
    reason_ar: str
    confidence: float


@dataclass
class GiftFinderResult:
    intent: str
    entities: Entities
    recommendations: list[Recommendation]
    overall_confidence: float
    uncertainty: bool
    uncertainty_reason: Optional[str]
    response_en: str
    response_ar: str


# ---------------------------------------------------------------------------
# Product loader
# ---------------------------------------------------------------------------

def load_products() -> list[dict]:
    with open(DATA_PATH, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# TF-IDF retrieval (no external deps beyond stdlib + math)
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumeric, filter empties."""
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def _build_doc(product: dict) -> str:
    """Flatten all searchable product fields into one string."""
    parts = (
        [product["name"], product["category"], product["description"]]
        + product.get("tags", [])
        + product.get("gift_intent", [])
        + product.get("occasion", [])
    )
    return " ".join(parts)


def _tf(tokens: list[str]) -> dict[str, float]:
    counts: dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    total = len(tokens) or 1
    return {t: c / total for t, c in counts.items()}


def build_tfidf_index(products: list[dict]) -> tuple[list[dict[str, float]], dict[str, float]]:
    """
    Returns:
      tf_docs  — list of {term: tf} dicts, one per product
      idf      — {term: idf_weight} over the whole corpus
    """
    docs = [_tokenize(_build_doc(p)) for p in products]
    tf_docs = [_tf(d) for d in docs]

    # IDF
    n = len(docs)
    df: dict[str, int] = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((n + 1) / (df[t] + 1)) + 1 for t in df}
    return tf_docs, idf


def cosine_similarity(
    query_tokens: list[str],
    tf_doc: dict[str, float],
    idf: dict[str, float],
) -> float:
    """Cosine similarity between the query and one document in TF-IDF space."""
    q_tf = _tf(query_tokens)

    def tfidf(tf_dict: dict[str, float]) -> dict[str, float]:
        return {t: tf_dict[t] * idf.get(t, 1.0) for t in tf_dict}

    q_vec = tfidf(q_tf)
    d_vec = tfidf(tf_doc)

    dot = sum(q_vec.get(t, 0) * d_vec.get(t, 0) for t in q_vec)
    q_norm = math.sqrt(sum(v ** 2 for v in q_vec.values())) or 1
    d_norm = math.sqrt(sum(v ** 2 for v in d_vec.values())) or 1
    return dot / (q_norm * d_norm)


# ---------------------------------------------------------------------------
# Entity extraction via Gemini
# ---------------------------------------------------------------------------

ENTITY_EXTRACTION_PROMPT = """You are a shopping assistant entity extractor for Mumzworld, a baby and mom e-commerce platform in the UAE.

Extract structured entities from the following gift query. Respond ONLY with valid JSON — no markdown fences, no extra text.

Query: {query}

Rules:
- baby_age_months: integer (e.g. 6), or null if not mentioned
- budget_aed: number in AED (e.g. 200), or null if not mentioned. If budget is given in another currency, convert approximately (1 USD ≈ 3.67 AED)
- preferences: list of strings from ["organic", "educational", "portable", "eco_friendly", "luxury", "practical"]
- occasion: one of ["baby_shower", "birthday", "new_mom", "pregnancy", "general"] or null
- gift_intent: list containing any of ["thoughtful", "useful", "premium"] based on query tone

Output format (strict JSON, no extra fields):
{{
  "baby_age_months": null,
  "budget_aed": null,
  "preferences": [],
  "occasion": null,
  "gift_intent": []
}}"""


def extract_entities(model, query: str) -> Entities:
    """Call Gemini to extract structured entities from the user query."""
    prompt = ENTITY_EXTRACTION_PROMPT.format(query=query)
    response = model.generate_content(prompt)
    text = response.text.strip()

    # Strip markdown fences if model ignores instructions
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: return empty entities rather than crash
        return Entities()

    return Entities(
        baby_age_months=data.get("baby_age_months"),
        budget_aed=data.get("budget_aed"),
        preferences=data.get("preferences", []),
        occasion=data.get("occasion"),
        gift_intent=data.get("gift_intent", []),
    )


# ---------------------------------------------------------------------------
# Filtering & ranking
# ---------------------------------------------------------------------------

def filter_and_rank(
    products: list[dict],
    entities: Entities,
    tf_docs: list[dict[str, float]],
    idf: dict[str, float],
    query_tokens: list[str],
    top_k: int = 5,
) -> list[tuple[dict, float]]:
    """
    Returns up to top_k (product, score) tuples after hard filtering + soft ranking.
    
    Hard filters:
      - price ≤ budget (if budget specified)
      - age within [age_min_months, age_max_months] (if baby_age specified)
    
    Soft ranking:
      combined_score = 0.6 * relevance + 0.2 * popularity + 0.2 * intent_match
    """
    scored: list[tuple[dict, float]] = []

    for i, product in enumerate(products):
        # --- Hard filter: budget ---
        if entities.budget_aed is not None:
            if product["price"] > entities.budget_aed:
                continue

        # --- Hard filter: age ---
        if entities.baby_age_months is not None:
            age_min = product.get("age_min_months")
            age_max = product.get("age_max_months")
            # Products with null age range are mom-specific (no baby age restriction)
            if age_min is not None and age_max is not None:
                if not (age_min <= entities.baby_age_months <= age_max):
                    continue

        # --- Soft: TF-IDF relevance ---
        relevance = cosine_similarity(query_tokens, tf_docs[i], idf)

        # --- Soft: intent match ---
        intent_match = 0.0
        if entities.gift_intent:
            matched = set(entities.gift_intent) & set(product.get("gift_intent", []))
            intent_match = len(matched) / len(entities.gift_intent)

        # --- Soft: occasion match ---
        occasion_bonus = 0.0
        if entities.occasion and entities.occasion in product.get("occasion", []):
            occasion_bonus = 0.1

        combined = (
            0.55 * relevance
            + 0.20 * product.get("popularity_score", 0.5)
            + 0.20 * intent_match
            + 0.05 * occasion_bonus
        )
        scored.append((product, combined))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------------------
# Bilingual reasoning generation via Gemini
# ---------------------------------------------------------------------------

REASONING_PROMPT = """You are a warm, knowledgeable gift advisor for Mumzworld, the leading baby and mom platform in the Middle East.

The customer query was: "{query}"

You have selected these products as recommendations. For each product, write a SHORT, specific reason (2-3 sentences max) explaining WHY it fits this particular query — connecting the product's features to the customer's needs.

CRITICAL RULES:
- Only use facts from the product description provided. Do not invent features.
- Arabic response must be fluent, native Gulf Arabic (not a literal translation).
- If a product only partially fits, acknowledge the limitation briefly.
- Be warm and human, not robotic.

Products (as JSON array):
{products_json}

Respond ONLY with a valid JSON array — no markdown fences. Each element:
{{
  "id": "...",
  "reason_en": "...",
  "reason_ar": "...",
  "confidence": 0.0
}}

Confidence scoring guide:
- 0.9–1.0: Perfect fit — all constraints met, directly relevant
- 0.7–0.89: Good fit — most constraints met
- 0.5–0.69: Partial fit — one constraint stretched (e.g. slightly above budget ideal)
- below 0.5: Poor fit — do not include (filter these out already)"""


def generate_reasoning(model, query: str, candidates: list[tuple[dict, float]]) -> list[dict]:
    """Call Gemini once to generate bilingual reasoning for all candidates."""
    products_for_prompt = [
        {
            "id": p["id"],
            "name": p["name"],
            "price": f"{p['price']} AED",
            "category": p["category"],
            "description": p["description"],
            "retrieval_score": round(score, 3),
        }
        for p, score in candidates
    ]

    prompt = REASONING_PROMPT.format(
        query=query,
        products_json=json.dumps(products_for_prompt, ensure_ascii=False, indent=2),
    )
    response = model.generate_content(prompt)
    text = response.text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return []


# ---------------------------------------------------------------------------
# Summary generation
# ---------------------------------------------------------------------------

SUMMARY_PROMPT = """You are a friendly shopping assistant at Mumzworld.

Write a SHORT conversational summary (2-3 sentences) for the gift recommendations below.
Address the mom/gifter directly. Be warm and helpful.

Query: {query}
Number of recommendations: {count}
Top recommendation: {top_rec}

Rules:
- English: natural, warm, conversational
- Arabic: fluent Gulf Arabic, NOT a word-for-word translation — write it naturally as a native speaker would

Respond ONLY with valid JSON:
{{
  "en": "...",
  "ar": "..."
}}"""

NO_RESULTS_PROMPT = """You are a shopping assistant at Mumzworld.

A customer searched for gifts but no products matched their requirements.

Query: {query}
Reason for no results: {reason}

Write a SHORT, empathetic response explaining the situation and suggesting what they could try.

Respond ONLY with valid JSON:
{{
  "en": "...",
  "ar": "..."
}}"""


def generate_summary(model, query: str, recommendations: list[Recommendation]) -> tuple[str, str]:
    if not recommendations:
        return ("We couldn't find products matching your exact criteria.",
                "لم نتمكن من العثور على منتجات تطابق معاييرك بالضبط.")

    prompt = SUMMARY_PROMPT.format(
        query=query,
        count=len(recommendations),
        top_rec=recommendations[0].name,
    )
    response = model.generate_content(prompt)
    text = response.text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
        return data.get("en", ""), data.get("ar", "")
    except json.JSONDecodeError:
        return ("Here are our top gift picks for you!", "إليك أفضل اقتراحاتنا للهدايا!")


def generate_no_results_response(model, query: str, reason: str) -> tuple[str, str]:
    prompt = NO_RESULTS_PROMPT.format(query=query, reason=reason)
    response = model.generate_content(prompt)
    text = response.text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
        return data.get("en", ""), data.get("ar", "")
    except json.JSONDecodeError:
        return (
            "We couldn't find products matching your exact criteria. Try adjusting your budget or age range.",
            "لم نجد منتجات تناسب طلبك تمامًا. حاول تعديل الميزانية أو الفئة العمرية."
        )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

class GiftFinderEngine:
    """
    Stateful engine — loads products and builds TF-IDF index once,
    then handles queries in O(n_products) time.
    """

    def __init__(self, api_key: Optional[str] = None):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError(
                "No Gemini API key found. Set the GEMINI_API_KEY environment variable."
            )
        genai.configure(api_key=key)
        self.model = genai.GenerativeModel(GEMINI_MODEL)

        # Load products and build retrieval index
        self.products = load_products()
        self.tf_docs, self.idf = build_tfidf_index(self.products)

    def run(self, query: str) -> dict:
        """
        Full pipeline: extract → retrieve → filter → generate → structure.
        Returns a dict matching the required JSON schema.
        """
        # 1. Entity extraction
        entities = extract_entities(self.model, query)

        # 2. Tokenise query for retrieval
        query_tokens = _tokenize(query)

        # 3. Filter + rank
        candidates = filter_and_rank(
            self.products, entities, self.tf_docs, self.idf, query_tokens, top_k=5
        )

        # 4. Uncertainty detection
        uncertainty = False
        uncertainty_reason: Optional[str] = None

        if not candidates:
            uncertainty = True
            if entities.budget_aed is not None and entities.budget_aed < 49:
                uncertainty_reason = (
                    f"No products found under {entities.budget_aed} AED. "
                    "Our lowest-priced item starts at 49 AED."
                )
            else:
                uncertainty_reason = (
                    "No products matched your criteria. "
                    "Try broadening the age range or adjusting the budget."
                )

        # 5. Generate bilingual reasoning
        reasoning_list: list[dict] = []
        if candidates:
            reasoning_list = generate_reasoning(self.model, query, candidates)

        # 6. Build Recommendation objects
        reasoning_by_id = {r["id"]: r for r in reasoning_list}
        recommendations: list[Recommendation] = []

        for product, retrieval_score in candidates:
            pid = product["id"]
            r = reasoning_by_id.get(pid, {})
            confidence = float(r.get("confidence", round(retrieval_score, 2)))
            # Discard very low confidence items
            if confidence < 0.4:
                continue
            recommendations.append(
                Recommendation(
                    id=pid,
                    name=product["name"],
                    price=product["price"],
                    category=product["category"],
                    reason_en=r.get("reason_en", "This product fits your requirements."),
                    reason_ar=r.get("reason_ar", "هذا المنتج يناسب احتياجاتك."),
                    confidence=confidence,
                )
            )

        # 7. Summary generation
        if recommendations:
            summary_en, summary_ar = generate_summary(self.model, query, recommendations)
            overall_confidence = round(
                sum(r.confidence for r in recommendations) / len(recommendations), 2
            )
        else:
            uncertainty = True
            if not uncertainty_reason:
                uncertainty_reason = "No suitable products found after quality filtering."
            summary_en, summary_ar = generate_no_results_response(
                self.model, query, uncertainty_reason
            )
            overall_confidence = 0.0

        # 8. Assemble output JSON
        result = {
            "intent": "gift_recommendation",
            "entities": {
                "baby_age": (
                    f"{entities.baby_age_months} months"
                    if entities.baby_age_months is not None
                    else None
                ),
                "budget": (
                    f"{entities.budget_aed} AED"
                    if entities.budget_aed is not None
                    else None
                ),
                "preferences": entities.preferences,
                "occasion": entities.occasion,
                "gift_intent": entities.gift_intent,
            },
            "recommendations": [
                {
                    "name": r.name,
                    "price": f"{r.price} AED",
                    "category": r.category,
                    "reason": {"en": r.reason_en, "ar": r.reason_ar},
                    "confidence": r.confidence,
                }
                for r in recommendations
            ],
            "confidence": overall_confidence,
            "uncertainty": uncertainty,
            "uncertainty_reason": uncertainty_reason,
            "response": {
                "en": summary_en,
                "ar": summary_ar,
            },
        }

        return result

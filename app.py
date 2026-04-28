"""
app.py — Mumzworld AI Gift Finder · Tidio-style UI
Color: Deep blue #2B6CB0 + sky #4299E1 + white — matches reference image palette.
Bilingual EN/AR suggestions, 8 product cards per search, API key hardcoded.

Run:
    streamlit run app.py
"""

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag_engine import GiftFinderEngine  # noqa: E402

# ---------------------------------------------------------------------------
# Hardcoded API key — replace with your actual key
# ---------------------------------------------------------------------------
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY_HERE"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Mumzworld Gift Finder",
    page_icon="🎁",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# CSS — Tidio blue/white palette matching reference image
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp { background: #EBF8FF; }

.topbar {
    background: #2B6CB0;
    border-radius: 14px 14px 0 0;
    padding: 14px 20px;
    display: flex;
    align-items: center;
    gap: 14px;
}
.topbar-avatar {
    width: 40px; height: 40px;
    background: #4299E1;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    color: white; font-weight: 600; font-size: 14px; flex-shrink: 0;
}
.topbar-title { color: white; font-size: 15px; font-weight: 600; margin: 0; }
.topbar-sub   { color: #BEE3F8; font-size: 11px; margin: 0; }
.online-dot   { display: inline-block; width: 7px; height: 7px; background: #68D391; border-radius: 50%; margin-right: 4px; }
.lang-badge   { margin-left: auto; background: rgba(255,255,255,0.2); color: white; font-size: 11px; font-weight: 500; padding: 4px 12px; border-radius: 20px; }

.bubble-bot {
    background: #EBF8FF;
    border: 1px solid #BEE3F8;
    border-radius: 0 12px 12px 12px;
    padding: 12px 16px;
    font-size: 13px; color: #2C5282; line-height: 1.6;
    display: inline-block; max-width: 90%;
    margin: 12px 0;
}
.bubble-ar { direction: rtl; text-align: right; display: block; margin-top: 6px; color: #4299E1; font-size: 12px; }

.uncertainty-box {
    background: #FFF8E1;
    border-left: 4px solid #F6AD55;
    border-radius: 0 8px 8px 0;
    padding: 10px 14px; font-size: 13px; color: #744210; margin-bottom: 12px;
}

.section-label {
    font-size: 11px; font-weight: 600; color: #4299E1;
    text-transform: uppercase; letter-spacing: 0.6px; margin: 14px 0 8px;
}

.prod-card {
    background: white;
    border: 1px solid #BEE3F8;
    border-radius: 12px;
    padding: 14px; margin-bottom: 10px;
    display: flex; gap: 14px;
}
.prod-thumb {
    width: 72px; height: 72px;
    background: #EBF8FF; border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 30px; flex-shrink: 0;
}
.prod-body { flex: 1; }
.rank-badge {
    display: inline-block;
    background: #2B6CB0; color: white;
    font-size: 10px; font-weight: 600;
    padding: 2px 8px; border-radius: 4px; margin-bottom: 4px;
}
.prod-name    { font-size: 14px; font-weight: 600; color: #1A365D; margin-bottom: 2px; }
.prod-name-ar { font-size: 12px; color: #718096; direction: rtl; text-align: right; margin-bottom: 4px; }
.prod-price   { font-size: 15px; font-weight: 600; color: #2B6CB0; margin-bottom: 7px; }
.conf-row     { display: flex; align-items: center; gap: 8px; margin-bottom: 7px; }
.conf-bg      { flex: 1; height: 4px; background: #EBF8FF; border-radius: 2px; overflow: hidden; }
.conf-fill    { height: 100%; border-radius: 2px; }
.conf-pct     { font-size: 10px; color: #718096; min-width: 26px; text-align: right; }
.reason-en    { font-size: 12px; color: #4A5568; line-height: 1.5; margin-bottom: 3px; }
.reason-ar    { font-size: 12px; color: #718096; direction: rtl; text-align: right; line-height: 1.5;
                border-top: 1px dashed #BEE3F8; padding-top: 5px; margin-top: 3px; }
.order-btn    { display: inline-block; background: #2B6CB0; color: white; font-size: 12px; font-weight: 600;
                padding: 6px 16px; border-radius: 7px; margin-top: 8px; border: none; cursor: pointer; }
.show-more-btn { display: inline-block; background: #EBF8FF; color: #2C5282; font-size: 12px; font-weight: 500;
                 padding: 6px 14px; border-radius: 7px; margin-top: 8px; margin-left: 8px;
                 border: 1px solid #BEE3F8; cursor: pointer; }

.sug-label { font-size: 11px; font-weight: 600; color: #4299E1; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 8px; }

.meta-row    { display: flex; justify-content: space-between; padding: 10px 0 4px; border-top: 1px solid #BEE3F8; margin-top: 8px; }
.meta-text   { font-size: 11px; color: #90CDF4; }
.app-footer  { text-align: center; color: #90CDF4; font-size: 11px; margin-top: 16px; padding-bottom: 20px; }

[data-testid="stTextInput"] > div > div > input {
    border: 1px solid #BEE3F8 !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    padding: 10px 14px !important;
    color: #2D3748 !important;
}
[data-testid="stTextInput"] > div > div > input:focus {
    border-color: #4299E1 !important;
    box-shadow: 0 0 0 3px rgba(66,153,225,0.15) !important;
}
.stButton > button {
    background: #2B6CB0 !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    width: 100% !important;
}
.stButton > button:hover { background: #2C5282 !important; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_engine():
    return GiftFinderEngine(api_key=GEMINI_API_KEY)


# ---------------------------------------------------------------------------
# Top bar
# ---------------------------------------------------------------------------
st.markdown("""
<div class="topbar">
    <div class="topbar-avatar">M</div>
    <div>
        <p class="topbar-title">Mumzworld Gift Finder</p>
        <p class="topbar-sub"><span class="online-dot"></span>AI online · EN | عربي</p>
    </div>
    <div class="lang-badge">EN | عر</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Bilingual suggestion chips — 8 items, EN + AR mixed
# ---------------------------------------------------------------------------
SUGGESTIONS = [
    "Gift for mom · 6mo baby · 200 AED",
    "هدية لأم مع طفل 3 أشهر · 150 درهم",
    "Baby shower gift · no limit",
    "Educational toy · 1yr · 100 AED",
    "لعبة تعليمية · سنة · 100 درهم",
    "Affordable new mom gift · 50 AED",
    "هدية دش مولود · بدون ميزانية",
    "Teething toys · 6 months",
]

with st.container():
    st.markdown('<div class="sug-label">Popular searches · أبحاث شائعة</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    selected_sug = None
    for i, s in enumerate(SUGGESTIONS):
        with cols[i % 4]:
            label = s[:22] + ("…" if len(s) > 22 else "")
            if st.button(label, key=f"s_{i}", use_container_width=True):
                selected_sug = s

# ---------------------------------------------------------------------------
# Query input
# ---------------------------------------------------------------------------
if "query_val" not in st.session_state:
    st.session_state.query_val = ""
if selected_sug:
    st.session_state.query_val = selected_sug

query = st.text_input(
    label="search",
    value=st.session_state.query_val,
    placeholder="Search gifts... ابحث عن هدايا",
    key="qfield",
    label_visibility="collapsed",
)
st.session_state.query_val = query

search_btn = st.button("🔍  Find Gifts · بحث عن هدايا", type="primary")

# ---------------------------------------------------------------------------
# Search & render
# ---------------------------------------------------------------------------
if search_btn and query.strip():
    engine = get_engine()

    with st.spinner("Finding gifts…"):
        try:
            t0 = time.time()
            result = engine.run(query.strip())
            elapsed = time.time() - t0
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    # Bot greeting
    resp = result.get("response", {})
    if resp.get("en"):
        ar_line = f'<span class="bubble-ar">{resp["ar"]}</span>' if resp.get("ar") else ""
        st.markdown(
            f'<div><span class="bubble-bot">{resp["en"]}{ar_line}</span></div>',
            unsafe_allow_html=True,
        )

    # Uncertainty banner
    if result.get("uncertainty"):
        st.markdown(
            f'<div class="uncertainty-box">⚠️ {result.get("uncertainty_reason","No perfect match.")}</div>',
            unsafe_allow_html=True,
        )

    # Recommendations — show up to 8
    recs = result.get("recommendations", [])[:8]
    if recs:
        st.markdown(
            f'<div class="section-label">Top {len(recs)} picks · أفضل {len(recs)} اقتراحات</div>',
            unsafe_allow_html=True,
        )
        for rank, rec in enumerate(recs, 1):
            conf = rec.get("confidence", 0)
            pct = int(conf * 100)
            bar_color = (
                "#48BB78" if conf >= 0.8
                else "#ECC94B" if conf >= 0.6
                else "#FC8181"
            )
            reason = rec.get("reason", {})
            ar_reason = f'<div class="reason-ar">{reason["ar"]}</div>' if reason.get("ar") else ""
            name_ar = f'<div class="prod-name-ar">{rec.get("name_ar","")}</div>' if rec.get("name_ar") else ""

            st.markdown(f"""
            <div class="prod-card">
                <div class="prod-thumb">{rec.get("emoji","🎁")}</div>
                <div class="prod-body">
                    <span class="rank-badge">#{rank}</span>
                    <div class="prod-name">{rec["name"]}</div>
                    {name_ar}
                    <div class="prod-price">{rec["price"]}</div>
                    <div class="conf-row">
                        <div class="conf-bg">
                            <div class="conf-fill" style="width:{pct}%;background:{bar_color};"></div>
                        </div>
                        <span class="conf-pct">{pct}%</span>
                    </div>
                    <div class="reason-en">{reason.get("en","")}</div>
                    {ar_reason}
                    <button class="order-btn">Order now 🛒</button>
                    <button class="show-more-btn">Show more</button>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Meta row
    overall = result.get("confidence", 0)
    st.markdown(f"""
    <div class="meta-row">
        <span class="meta-text">Overall match: {overall:.0%}</span>
        <span class="meta-text">{elapsed:.1f}s · Gemini 1.5 Flash</span>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🔧 Raw JSON", expanded=False):
        st.json(result)

elif search_btn and not query.strip():
    st.warning("Please enter a search query.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("""
<div class="app-footer">
    Mumzworld Gift Finder · Powered by Gemini 1.5 Flash · RAG recommendations
</div>
""", unsafe_allow_html=True)
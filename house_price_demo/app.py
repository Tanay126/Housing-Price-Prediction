from __future__ import annotations

import json
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import pandas as pd
import requests
import streamlit as st

from ml.gemini_service import (
    GEMINI_API_KEY,
    GEMINI_BASE,
    gemini_chat,
    gemini_rough_estimate,
)
from ml.governance_llm import LLMGovernanceConfig, generate_governance_note
from ml.model import (
    coerce_numeric,
    load_model,
    missing_and_extra_columns,
    predict_batch,
    predict_one,
)
from ml.storage import append_jsonl, utc_now_iso

APP_DIR = Path(__file__).parent
DEFAULT_MODEL_PATH = APP_DIR / "models" / "house_price_model.pkl"
PRED_LOG_PATH = APP_DIR / "data" / "prediction_log.jsonl"
FEEDBACK_LOG_PATH = APP_DIR / "data" / "feedback.jsonl"


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line_stripped = line.strip()
            if not line_stripped:
                continue
            try:
                records.append(json.loads(line_stripped))
            except json.JSONDecodeError:
                continue
    if limit is not None and len(records) > limit:
        records = records[-limit:]
    records.sort(key=lambda r: r.get("ts", ""))
    return records


def ollama_health(base_url: str, model_name: str) -> tuple[bool, str | None, bool | None]:
    base = base_url.rstrip("/")
    try:
        v = requests.get(f"{base}/api/version", timeout=1.5)
        v.raise_for_status()
        version = (v.json() or {}).get("version", "unknown")
        if not isinstance(version, str):
            version = "unknown"
    except Exception:
        return False, None, None
    try:
        tags = requests.get(f"{base}/api/tags", timeout=2.5)
        tags.raise_for_status()
        models = (tags.json() or {}).get("models", [])
        names = {m.get("name") for m in models if isinstance(m, dict)}
        model_present = model_name in names
    except Exception:
        model_present = None
    return True, version, model_present


st.set_page_config(
    page_title="House Price Explorer",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Enhanced CSS: modern, interactive feel
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,600;0,9..144,700;1,9..144,400&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', system-ui, sans-serif; }
    .main .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1200px; }
    h1, h2, h3 { font-family: 'Fraunces', Georgia, serif !important; font-weight: 600 !important; }
    header[data-testid="stHeader"] { background: transparent; }
    .stTabs [data-baseweb="tab-list"] { gap: 0.5rem; }
    .stTabs [data-baseweb="tab"] {
        font-family: 'DM Sans', sans-serif;
        font-weight: 500;
        padding: 0.6rem 1.2rem;
        border-radius: 10px;
        background: #e8ddd2 !important;
        border: 1px solid #d9cabc !important;
        color: #2d4a3e !important;
    }
    .stTabs [aria-selected="true"] { background: #2d4a3e !important; color: #f5f0eb !important; }
    .stTabs [data-baseweb="tab"]:hover { background: #dfd1c4 !important; border-color: #cdb9a8 !important; }
    .stButton button[kind="secondary"], .stDownloadButton button {
        background: #e8ddd2 !important; color: #2d4a3e !important;
        border: 1px solid #d9cabc !important; border-radius: 10px !important; font-weight: 600 !important;
    }
    .stButton button[kind="secondary"]:hover, .stDownloadButton button:hover {
        background: #dfd1c4 !important; border-color: #cdb9a8 !important;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2d4a3e 0%, #1e3329 100%);
    }
    div[data-testid="stSidebar"] .stMarkdown { color: #e8e4df; }
    div[data-testid="stSidebar"] label { color: #c9d4ce !important; }
    div[data-testid="stSidebar"] input { background: rgba(255,255,255,0.12) !important; color: #fff !important; border-color: rgba(255,255,255,0.2); }
    div[data-testid="stSidebar"] button[kind="primary"] {
        background: #c17f59 !important; color: #fff !important; border: none; font-weight: 600;
        border-radius: 8px; padding: 0.5rem 1rem;
    }
    .hero-wrap {
        background: linear-gradient(135deg, #faf8f5 0%, #f0ebe3 50%, #e8e0d5 100%);
        border-radius: 20px;
        padding: 2.5rem;
        margin-bottom: 2rem;
        border: 1px solid #e8e0d5;
        box-shadow: 0 8px 32px rgba(45,74,62,0.08);
    }
    .hero-title { font-family: 'Fraunces', serif !important; font-size: 2.25rem !important; color: #2d4a3e !important; margin-bottom: 0.35rem !important; }
    .hero-caption { color: #5a6b62; font-size: 1rem; margin-bottom: 0; }
    .feature-card {
        background: #fff;
        border-radius: 14px;
        border: 1px solid #e8e0d5;
        padding: 1.25rem 1.5rem;
        margin: 0.75rem 0;
        box-shadow: 0 2px 12px rgba(0,0,0,0.04);
        transition: box-shadow 0.2s ease, transform 0.2s ease;
    }
    .feature-card:hover { box-shadow: 0 6px 24px rgba(45,74,62,0.12); }
    .feature-card .title { font-family: 'Fraunces', serif; font-size: 1.1rem; color: #2d4a3e; margin-bottom: 0.25rem; }
    .feature-card .desc { color: #6b6b6b; font-size: 0.9rem; }
    .metric-card {
        background: linear-gradient(145deg, #faf8f5 0%, #f0ebe3 100%);
        border: 1px solid #e8e0d5;
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(45,74,62,0.08);
    }
    .metric-card .label { font-size: 0.85rem; color: #6b6b6b; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.35rem; }
    .metric-card .value { font-family: 'Fraunces', serif; font-size: 1.75rem; font-weight: 700; color: #2d4a3e; }
    .chat-user { background: #2d4a3e; color: #f5f0eb; padding: 0.75rem 1rem; border-radius: 12px; margin: 0.5rem 0; max-width: 85%; margin-left: auto; }
    .chat-bot { background: #e8e0d5; color: #2d4a3e; padding: 0.75rem 1rem; border-radius: 12px; margin: 0.5rem 0; max-width: 85%; margin-right: auto; }
    .section-card { background: #f5f2ed; border-radius: 14px; border: 1px solid #e8e0d5; padding: 1.5rem; margin: 1rem 0; box-shadow: 0 2px 12px rgba(0,0,0,0.04); color: #1a1a1a; }
    .output-text { color: #1a1a1a !important; background: #f5f2ed !important; padding: 1rem; border-radius: 12px; border: 1px solid #e8e0d5; }
    div[data-testid="stExpander"] div[data-testid="stMarkdown"] { color: #1a1a1a !important; }
    div[data-testid="stMarkdown"] p, div[data-testid="stMarkdown"] li, div[data-testid="stMarkdown"] { color: #1a1a1a !important; }
    .main .stMarkdown { color: #1a1a1a !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar: Gemini API key (default) + optional ML model
with st.sidebar:
    st.markdown("### 🔑 API & model")
    # Prefer Streamlit secrets (deployed) or env, then user input
    _default_key = ""
    try:
        _default_key = st.secrets.get("GEMINI_API_KEY", "") or os.environ.get("GEMINI_API_KEY", GEMINI_API_KEY) or ""
    except Exception:
        _default_key = os.environ.get("GEMINI_API_KEY", GEMINI_API_KEY) or ""
    api_key = st.text_input(
        "Gemini API key",
        value=_default_key,
        type="password",
        help="Set GEMINI_API_KEY in secrets (deployed) or .env (local).",
    )
    gemini_ok = bool(api_key and api_key.strip())
    if gemini_ok:
        st.caption("✓ Gemini ready")
    else:
        st.caption("Set API key to use AI features")

    st.divider()
    st.markdown("### 🤖 Optional ML model")
    st.caption("Load a trained .pkl for numeric predictions.")
    model_path = st.text_input("Path to .pkl", value=str(DEFAULT_MODEL_PATH), label_visibility="collapsed")
    load_clicked = st.button("Load model", type="primary")

if "bundle" not in st.session_state:
    st.session_state.bundle = None
if "history" not in st.session_state:
    st.session_state.history = []
if "last_governance_note" not in st.session_state:
    st.session_state.last_governance_note = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

bundle = st.session_state.bundle
if load_clicked or (bundle is None and Path(model_path).exists()):
    try:
        st.session_state.bundle = load_model(model_path)
        bundle = st.session_state.bundle
        st.sidebar.success(f"Loaded model ({len(bundle.feature_names)} features).")
    except Exception as e:
        st.sidebar.error(str(e))
        bundle = None

# Hero
st.markdown(
    '<div class="hero-wrap">'
    '<p class="hero-title">🏠 House Price Explorer</p>'
    '<p class="hero-caption">Get AI-powered price insights and ask anything about the housing market—no ML model required.</p>'
    '</div>',
    unsafe_allow_html=True,
)

tab_explore, tab_estimate, tab_ask, tab_history, tab_extra = st.tabs(
    ["Explore", "Get estimate", "Ask Gemini", "History", "Batch & model"]
)

# --- Explore tab ---
with tab_explore:
    st.subheader("What you can do")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="feature-card">'
            '<div class="title">📊 Get an estimate</div>'
            '<div class="desc">Enter beds, baths, sqft, and location. Get a rough price range from Gemini, or use a loaded ML model for a precise number plus an AI governance note.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="feature-card">'
            '<div class="title">💬 Ask Gemini</div>'
            '<div class="desc">Chat with an AI expert about home values, neighborhoods, what drives prices, and tips for buyers or sellers.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="feature-card">'
            '<div class="title">📁 History & feedback</div>'
            '<div class="desc">Review past estimates and add actual sale prices or notes to track accuracy over time.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    st.markdown("---")
    st.subheader("Sample questions to try in Ask Gemini")
    st.markdown(
        "- What factors most affect home prices in suburban areas?\n"
        "- How does square footage typically relate to price?\n"
        "- What should I look for when comparing two neighborhoods?\n"
        "- Is it better to buy in a hot market or wait?"
    )

# --- Get estimate tab ---
with tab_estimate:
    st.subheader("Price estimate")
    use_ml = bundle is not None and st.checkbox("Use loaded ML model for numeric prediction", value=False, help="If unchecked, only Gemini gives a rough range.")

    beds = st.number_input("Bedrooms", min_value=0, value=3, step=1)
    baths = st.number_input("Bathrooms", min_value=0.0, value=2.0, step=0.5, format="%.1f")
    sqft = st.number_input("Living area (sq ft)", min_value=0.0, value=1800.0, step=50.0, format="%.0f")
    location = st.text_input("Location (city, zip, or area)", value="", placeholder="e.g. Austin TX, 90210")

    run = st.button("Get estimate", type="primary")

    if run:
        if not gemini_ok:
            st.error("Please set your Gemini API key in the sidebar.")
        else:
            try:
                # Always get Gemini insight; optionally also run ML and governance
                if use_ml and bundle is not None:
                    # Build inputs dict to match model's feature_names exactly
                    def _num(s: str) -> float:
                        s = (s or "").strip().replace(" ", "")
                        if s.isdigit():
                            return float(s)
                        return 0.0
                    inputs = {}
                    for name in bundle.feature_names:
                        if name in ("beds", "bedrooms"):
                            inputs[name] = float(beds)
                        elif name in ("baths", "bathrooms"):
                            inputs[name] = float(baths)
                        elif name in ("size", "sqft", "sqft_living"):
                            inputs[name] = float(sqft)
                        elif name == "zip_code":
                            inputs[name] = _num(location)
                        else:
                            inputs[name] = 0.0
                    y = predict_one(bundle, inputs)
                    with st.spinner("Generating governance note with Gemini…"):
                        governance_note = generate_governance_note(
                            config=LLMGovernanceConfig(
                                provider="gemini",
                                api_base_url=GEMINI_BASE,
                                model="gemini-2.5-flash",
                                api_key=api_key.strip(),
                                timeout_s=25.0,
                            ),
                            model_type=type(bundle.model).__name__,
                            feature_values=inputs,
                            predicted_price=y,
                        )
                    st.markdown(
                        f'<div class="metric-card"><div class="label">ML predicted price</div><div class="value">${y:,.0f}</div></div>',
                        unsafe_allow_html=True,
                    )
                    with st.expander("Governance note (Gemini)", expanded=True):
                        st.markdown(governance_note)
                    record = {
                        "ts": utc_now_iso(),
                        "inputs": inputs,
                        "prediction": y,
                        "governance_note": governance_note,
                    }
                    st.session_state.history.insert(0, record)
                    st.session_state.history = st.session_state.history[:25]
                    append_jsonl(PRED_LOG_PATH, record)
                else:
                    with st.spinner("Asking Gemini for a rough estimate…"):
                        gemini_text = gemini_rough_estimate(
                            api_key.strip(), int(beds), float(baths), float(sqft), location or "Unknown"
                        )
                    safe_text = gemini_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
                    st.markdown(f'<div class="section-card">{safe_text}</div>', unsafe_allow_html=True)
                    record = {
                        "ts": utc_now_iso(),
                        "inputs": {"beds": beds, "baths": baths, "sqft": sqft, "location": location or "Unknown"},
                        "gemini_estimate": gemini_text,
                    }
                    st.session_state.history.insert(0, record)
                    st.session_state.history = st.session_state.history[:25]
                    append_jsonl(PRED_LOG_PATH, record)
            except Exception as e:
                st.error(str(e))

# --- Ask Gemini tab ---
with tab_ask:
    st.subheader("Chat with Gemini")
    if not gemini_ok:
        st.info("Set your Gemini API key in the sidebar to use this feature.")
    else:
        if st.button("Clear chat"):
            st.session_state.chat_history = []
            st.rerun()
        prompt = st.chat_input("Ask about home prices, neighborhoods, or the market…")
        if prompt:
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            try:
                reply = gemini_chat(
                    api_key.strip(),
                    prompt,
                    history=st.session_state.chat_history[:-1],
                )
                st.session_state.chat_history.append({"role": "assistant", "content": reply})
            except Exception as e:
                st.session_state.chat_history.append({"role": "assistant", "content": f"Error: {e}"})

        def _escape(s: str) -> str:
            return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-user"><strong>You:</strong> {_escape(msg["content"])}</div>', unsafe_allow_html=True)
            else:
                # Wrap full reply in styled div so text is visible (dark on light)
                escaped = (
                    msg["content"]
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                    .replace("\n", "<br>")
                )
                st.markdown(
                    f'<div class="chat-bot"><strong>Gemini:</strong><br><br><span style="color:#1a1a1a;">{escaped}</span></div>',
                    unsafe_allow_html=True,
                )

# --- History tab ---
with tab_history:
    st.subheader("Recent activity")
    pred_records = read_jsonl(PRED_LOG_PATH, limit=100)
    if not pred_records:
        st.caption("No estimates yet. Use **Get estimate** or **Ask Gemini** to get started.")
    else:
        df_hist = pd.json_normalize(pred_records)
        if "prediction" in df_hist.columns:
            df_hist["prediction"] = pd.to_numeric(df_hist["prediction"], errors="coerce")
        st.dataframe(df_hist.tail(50), use_container_width=True)
        if "ts" in df_hist.columns and "prediction" in df_hist.columns and df_hist["prediction"].notna().any():
            ts_df = df_hist.dropna(subset=["prediction"]).sort_values("ts").set_index("ts")
            st.line_chart(ts_df["prediction"], use_container_width=True)
        csv_hist = df_hist.to_csv(index=False).encode("utf-8")
        st.download_button("Download history as CSV", data=csv_hist, file_name="estimate_history.csv", mime="text/csv")

# --- Batch & model (optional, de-emphasized) ---
with tab_extra:
    st.subheader("Batch predictions & model info")
    if bundle is None:
        st.info("Load a model in the sidebar to run batch predictions.")
    else:
        st.caption("Upload a CSV with columns: " + ", ".join(bundle.feature_names))
        file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
        if file is not None:
            try:
                df = pd.read_csv(file)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
            else:
                missing, extra = missing_and_extra_columns(bundle, df)
                if missing:
                    st.error(f"Missing columns: {missing}")
                else:
                    df = coerce_numeric(df, bundle.feature_names)
                    if st.button("Run batch predictions", type="primary"):
                        try:
                            preds = predict_batch(bundle, df)
                            out = df.copy()
                            out["prediction"] = preds
                            st.dataframe(out.head(200), use_container_width=True)
                            st.download_button("Download results as CSV", data=out.to_csv(index=False).encode("utf-8"), file_name="predictions.csv", mime="text/csv")
                        except Exception as e:
                            st.error(str(e))
                if extra:
                    st.warning(f"Extra columns ignored: {extra}")
    st.divider()
    st.markdown("**Model info**")
    if bundle is not None:
        st.write("Type:", type(bundle.model).__name__, "| Features:", ", ".join(bundle.feature_names))
    else:
        st.caption("No model loaded.")

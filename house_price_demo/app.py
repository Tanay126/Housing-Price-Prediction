from __future__ import annotations

from pathlib import Path
import json
import os

import pandas as pd
import requests
import streamlit as st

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
    """
    Returns: (reachable, version, model_present)
    model_present is None if tags endpoint couldn't be queried.
    """
    base = base_url.rstrip("/")
    try:
        v = requests.get(f"{base}/api/version", timeout=1.5)
        v.raise_for_status()
        version = (v.json() or {}).get("version")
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


st.set_page_config(page_title="House Price ML Demo", layout="wide", initial_sidebar_state="expanded")

# Custom CSS: warm editorial look
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,600;0,9..144,700;1,9..144,400&display=swap');
    html, body, [class*="css"] {
        font-family: 'DM Sans', system-ui, sans-serif;
    }
    .main .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1100px; }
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

    /* Non-primary buttons (download, etc.) */
    .stButton button[kind="secondary"], .stDownloadButton button, .stDownloadButton button[kind="secondary"] {
        background: #e8ddd2 !important;
        color: #2d4a3e !important;
        border: 1px solid #d9cabc !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    .stButton button[kind="secondary"]:hover, .stDownloadButton button:hover {
        background: #dfd1c4 !important;
        border-color: #cdb9a8 !important;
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
    .section-card {
        background: #fff;
        border-radius: 14px;
        border: 1px solid #e8e0d5;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 12px rgba(0,0,0,0.04);
    }
    .hero-title { font-family: 'Fraunces', serif !important; font-size: 2rem !important; color: #2d4a3e !important; margin-bottom: 0.25rem !important; }
    .hero-caption { color: #6b6b6b; font-size: 0.95rem; margin-bottom: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="hero-title">House Price ML Demo</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-caption">Trained model → single & batch predictions → feedback loop. Lightweight and local.</p>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Model")
    st.caption("Load your trained house price model.")
    model_path = st.text_input("Path to .pkl", value=str(DEFAULT_MODEL_PATH), label_visibility="collapsed")
    load_clicked = st.button("Load model", type="primary")
    st.divider()
    st.markdown("### Governance (LLM)")
    st.caption("Required: every prediction must include a governance note (local LLM, no external API).")
    gov_api_base = st.text_input("Local LLM URL", value="http://localhost:11434")
    gov_model = st.text_input("Local model (Ollama)", value="gemma2:2b")
    ok, version, model_present = ollama_health(gov_api_base, gov_model)
    if ok:
        st.success(f"Ollama is running (v{version}).")
        if model_present is True:
            st.caption("Model is installed locally.")
        elif model_present is False:
            st.warning("Model not found locally.")
            st.code(f"ollama pull {gov_model}\nollama run {gov_model}", language="bash")
        else:
            st.caption("Could not verify local models list.")
    else:
        st.error("Ollama is not reachable at that URL.")
        st.code(
            "1) Install Ollama: https://ollama.com\n"
            "2) Start server: ollama serve\n"
            f"3) Pull model: ollama pull {gov_model}\n"
            f"4) Run once: ollama run {gov_model}",
            language="bash",
        )

if "bundle" not in st.session_state:
    st.session_state.bundle = None
if "history" not in st.session_state:
    st.session_state.history = []
if "last_governance_note" not in st.session_state:
    st.session_state.last_governance_note = None

bundle = st.session_state.bundle
if load_clicked or (bundle is None and Path(model_path).exists()):
    try:
        st.session_state.bundle = load_model(model_path)
        bundle = st.session_state.bundle
        st.sidebar.success(f"Loaded model with {len(bundle.feature_names)} features.")
    except Exception as e:
        st.sidebar.error(str(e))
        bundle = None

if bundle is None:
    st.info(
        "Provide a model at `house_price_demo/models/house_price_model.pkl` "
        "or set the path in the sidebar, then click **Load model**."
    )
    st.stop()

tab_predict, tab_batch, tab_history, tab_info = st.tabs(
    ["Single prediction", "Batch CSV", "History & feedback", "Model info"]
)

with tab_predict:
    st.subheader("Single prediction")
    with st.container():
        cols = st.columns(3)
        inputs: dict[str, float] = {}
        for i, name in enumerate(bundle.feature_names):
            with cols[i % 3]:
                is_int = name in {"beds", "baths", "zip_code"} or name.endswith("_id") or name.endswith("_code")
                if is_int:
                    inputs[name] = float(st.number_input(name, min_value=0, value=0, step=1))
                else:
                    inputs[name] = float(st.number_input(name, value=0.0, format="%.6f"))

        run = st.button("Predict", type="primary")

    if run:
        try:
            ok, _, model_present = ollama_health(gov_api_base, gov_model)
            if not ok:
                st.error(
                    f"LLM governance failed: Ollama is not reachable at `{gov_api_base}`. "
                    "Start Ollama (`ollama serve`) and try again."
                )
                st.stop()
            if model_present is False:
                st.error(f"LLM governance failed: model `{gov_model}` is not installed locally.")
                st.stop()

            y = predict_one(bundle, inputs)

            with st.spinner("Generating governance note (local LLM)…"):
                governance_note = generate_governance_note(
                    config=LLMGovernanceConfig(
                        provider="ollama_local",
                        api_base_url=gov_api_base.strip(),
                        model=gov_model.strip(),
                        timeout_s=20.0,
                    ),
                    model_type=type(bundle.model).__name__,
                    feature_values=inputs,
                    predicted_price=y,
                )

            st.markdown(
                f'<div class="metric-card"><div class="label">Predicted price</div><div class="value">${y:,.0f}</div></div>',
                unsafe_allow_html=True,
            )

            record = {
                "ts": utc_now_iso(),
                "inputs": inputs,
                "prediction": y,
                "governance_note": governance_note,
            }
            st.session_state.history.insert(0, record)
            st.session_state.history = st.session_state.history[:25]
            append_jsonl(PRED_LOG_PATH, record)

            st.session_state.last_governance_note = governance_note
        except Exception as e:
            st.error(str(e))

    if st.session_state.last_governance_note:
        with st.expander("Governance note (LLM)", expanded=True):
            st.markdown(st.session_state.last_governance_note)

    st.divider()
    st.subheader("Feedback")
    st.caption("Add actual price and notes to improve the model later.")

    actual = st.number_input("Actual price (optional)", value=0.0, format="%.6f")
    notes = st.text_area("Notes (optional)", placeholder="e.g. 'Prediction was low because the area is premium'")
    submit_feedback = st.button("Submit feedback")

    if submit_feedback:
        last = st.session_state.history[0] if st.session_state.history else None
        if last is None:
            st.warning("Make at least one prediction first.")
        else:
            fb = {
                "ts": utc_now_iso(),
                "inputs": last["inputs"],
                "prediction": last["prediction"],
                "actual": float(actual) if actual != 0.0 else None,
                "notes": notes.strip() or None,
            }
            append_jsonl(FEEDBACK_LOG_PATH, fb)
            st.success("Saved feedback locally.")

    with st.expander("Recent predictions (session)"):
        if not st.session_state.history:
            st.write("No predictions yet.")
        else:
            st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)

with tab_batch:
    st.subheader("Batch predictions")
    st.caption("Upload a CSV with columns: " + ", ".join(bundle.feature_names) + ".")
    file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    if file is not None:
        try:
            df = pd.read_csv(file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            st.stop()

        missing, extra = missing_and_extra_columns(bundle, df)
        if missing:
            st.error(f"Missing columns: {missing}")
        if extra:
            st.warning(f"Extra columns will be ignored: {extra}")

        df = coerce_numeric(df, bundle.feature_names)
        if missing:
            st.stop()

        if st.button("Run batch predictions", type="primary"):
            try:
                preds = predict_batch(bundle, df)
                out = df.copy()
                out["prediction"] = preds
                st.dataframe(out.head(200), use_container_width=True)

                st.download_button(
                    "Download results as CSV",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name="predictions.csv",
                    mime="text/csv",
                )
            except Exception as e:
                st.error(str(e))

with tab_history:
    st.subheader("Prediction & feedback history")
    st.caption("Explore what the model has seen over time across sessions.")

    col_left, col_right = st.columns(2)

    pred_records = read_jsonl(PRED_LOG_PATH, limit=500)
    fb_records = read_jsonl(FEEDBACK_LOG_PATH, limit=500)

    with col_left:
        st.markdown("#### Predictions log")
        if not pred_records:
            st.caption("No predictions have been logged yet.")
        else:
            df_hist = pd.json_normalize(pred_records)
            if "prediction" in df_hist.columns:
                df_hist["prediction"] = pd.to_numeric(df_hist["prediction"], errors="coerce")
                df_hist = df_hist.dropna(subset=["prediction"])

            st.dataframe(
                df_hist.tail(200),
                use_container_width=True,
            )

            if "ts" in df_hist.columns and "prediction" in df_hist.columns:
                ts_df = df_hist.copy()
                ts_df = ts_df.sort_values("ts")
                ts_df = ts_df.set_index("ts")
                st.line_chart(ts_df["prediction"], use_container_width=True)

            csv_hist = df_hist.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download prediction log as CSV",
                data=csv_hist,
                file_name="prediction_log.csv",
                mime="text/csv",
            )

    with col_right:
        st.markdown("#### Feedback quality")
        if not fb_records:
            st.caption("No feedback has been recorded yet.")
        else:
            df_fb = pd.json_normalize(fb_records)
            if "actual" not in df_fb.columns or df_fb["actual"].isna().all():
                st.caption("Feedback exists, but no actual prices have been provided yet.")
            else:
                df_fb = df_fb.dropna(subset=["actual"])
                if "prediction" in df_fb.columns:
                    df_fb["prediction"] = pd.to_numeric(df_fb["prediction"], errors="coerce")
                df_fb["actual"] = pd.to_numeric(df_fb["actual"], errors="coerce")
                df_fb = df_fb.dropna(subset=["prediction", "actual"])

                if df_fb.empty:
                    st.caption("Not enough clean data to compute error metrics yet.")
                else:
                    df_fb["error"] = df_fb["prediction"] - df_fb["actual"]
                    df_fb["abs_error"] = df_fb["error"].abs()
                    mae = float(df_fb["abs_error"].mean())

                    st.markdown(
                        f'<div class="metric-card"><div class="label">Mean absolute error (MAE)</div>'
                        f'<div class="value">${mae:,.0f}</div></div>',
                        unsafe_allow_html=True,
                    )

                    scatter_df = df_fb.rename(columns={"prediction": "Predicted", "actual": "Actual"})
                    st.scatter_chart(
                        scatter_df,
                        x="Actual",
                        y="Predicted",
                        use_container_width=True,
                    )

                    st.dataframe(
                        df_fb[["ts", "prediction", "actual", "error"]].tail(200),
                        use_container_width=True,
                    )

with tab_info:
    st.subheader("Model info")
    st.write("Model type:", type(bundle.model).__name__)
    st.write("Expected features:")
    st.code("\n".join(bundle.feature_names))

    with st.expander("Troubleshooting"):
        st.markdown(
            """
- If loading fails, ensure `scikit-learn` is installed in your environment.
- If the app can’t infer feature names, retrain using a pandas DataFrame or save a dict like:

```python
pickle.dump({"model": model, "feature_names": list(X.columns)}, f)
```
            """.strip()
        )


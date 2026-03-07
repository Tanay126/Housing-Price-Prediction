# House Price Demo (trained model → app)

This is a lightweight demo you can build in Cursor to show a trained ML model being used inside a simple app flow.

## What the demo includes

- **ML inference (real)**: loads a pickled scikit-learn model and runs predictions.
- **Single prediction UI**: auto-generates inputs from the model’s expected feature names.
- **Batch predictions**: upload a CSV, get predictions back + download results.
- **History (lightweight)**: keeps an in-app history and also appends to a local log file.
- **Feedback (lightweight)**: lets you record “actual price” + notes (stored locally).

## Cursor workflow (keep ML real, fake the rest)

- **Bring/Train a model**: drop a `.pkl` in `models/` or run `scripts/train_demo_model.py`.
- **Inspect the schema**: run `python scripts/inspect_model.py` to see expected features.
- **Wire into an app**: `app.py` uses `ml/model.py` to load + align features + predict.
- **Fake “product” features**: history + feedback are just JSONL logs in `data/` so you can iterate quickly without building a database/auth.

## Quickstart (macOS)

From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Provide a model

This demo expects a model at `models/house_price_model.pkl`.

If you already have a model at the workspace root named `house_price_model.pkl`, copy it:

```bash
mkdir -p models
cp ../house_price_model.pkl models/house_price_model.pkl
```

Or generate a demo model (California Housing):

```bash
python scripts/train_demo_model.py
```

### Run the app

```bash
streamlit run app.py
```

## Expected CSV format (batch predictions)

- Upload a CSV with **columns matching the model’s expected features**.
- The app will show which columns are missing/extra and will reorder columns automatically.

## Where data is stored

- `data/prediction_log.jsonl`: append-only predictions log (timestamp + inputs + output)
- `data/feedback.jsonl`: append-only feedback log (timestamp + inputs + predicted + actual + notes)

## Deploy to Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app** → choose repo `Tanay126/Housing-Price-Prediction`, branch `main`.
3. Set **Main file path** to: `house_price_demo/app.py`
4. Click **Advanced settings** → add secret:
   - Name: `GEMINI_API_KEY`
   - Value: your Gemini API key (from [aistudio.google.com/apikey](https://aistudio.google.com/apikey))
5. Click **Deploy**. Your app will be live at `https://<your-app-name>.streamlit.app`


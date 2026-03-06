from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


def main() -> None:
    data = fetch_california_housing(as_frame=True)
    X: pd.DataFrame = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)

    out_dir = Path(__file__).resolve().parents[1] / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "house_price_model.pkl"

    payload = {"model": model, "feature_names": list(X.columns), "r2_test": float(score)}
    out_path.write_bytes(pickle.dumps(payload))

    print(f"Saved: {out_path}")
    print(f"Test R^2: {score:.4f}")


if __name__ == "__main__":
    main()


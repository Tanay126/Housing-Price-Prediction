from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    feature_names: list[str]


def load_model(model_path: str | Path) -> ModelBundle:
    path = Path(model_path)
    obj: Any
    try:
        import joblib  # type: ignore

        obj = joblib.load(path)
    except Exception:
        obj = pickle.loads(path.read_bytes())

    model = obj["model"] if isinstance(obj, dict) and "model" in obj else obj

    feature_names: list[str] = []
    for candidate in (
        getattr(model, "feature_names_in_", None),
        obj.get("feature_names") if isinstance(obj, dict) else None,
        obj.get("columns") if isinstance(obj, dict) else None,
        obj.get("schema") if isinstance(obj, dict) else None,
    ):
        if candidate is None:
            continue
        if isinstance(candidate, (list, tuple, np.ndarray, pd.Index)):
            feature_names = [str(x) for x in list(candidate)]
            break

    if not feature_names:
        raise ValueError(
            "Could not infer feature names from the model. "
            "If this is a scikit-learn model, ensure it was fit on a pandas DataFrame "
            "(so feature_names_in_ is present), or wrap it in a dict with a "
            "feature_names list when saving."
        )

    return ModelBundle(model=model, feature_names=feature_names)


def predict_one(bundle: ModelBundle, features: dict[str, float]) -> float:
    df = pd.DataFrame([features], columns=bundle.feature_names)
    pred = bundle.model.predict(df)
    return float(np.asarray(pred).reshape(-1)[0])


def predict_batch(bundle: ModelBundle, df: pd.DataFrame) -> np.ndarray:
    aligned = df.copy()
    aligned = aligned.reindex(columns=bundle.feature_names)
    return np.asarray(bundle.model.predict(aligned)).reshape(-1)


def missing_and_extra_columns(
    bundle: ModelBundle, df: pd.DataFrame
) -> tuple[list[str], list[str]]:
    expected = set(bundle.feature_names)
    present = set(map(str, df.columns))
    missing = [c for c in bundle.feature_names if c not in present]
    extra = sorted(list(present - expected))
    return missing, extra


def coerce_numeric(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    for c in columns:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


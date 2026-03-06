from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def main() -> None:
    feedback_path = Path(__file__).resolve().parents[1] / "data" / "feedback.jsonl"
    rows = read_jsonl(feedback_path)
    usable = [r for r in rows if r.get("actual") is not None and r.get("prediction") is not None]

    print("Feedback file:", feedback_path)
    print("Total rows:", len(rows))
    print("Rows with actuals:", len(usable))

    if not usable:
        return

    y_true = np.array([float(r["actual"]) for r in usable], dtype=float)
    y_pred = np.array([float(r["prediction"]) for r in usable], dtype=float)

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-9, None))) * 100.0)

    print(f"MAE:  {mae:,.4f}")
    print(f"RMSE: {rmse:,.4f}")
    print(f"MAPE: {mape:,.2f}%")


if __name__ == "__main__":
    main()


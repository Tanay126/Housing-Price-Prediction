from __future__ import annotations

import argparse
from pathlib import Path

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.model import load_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(PROJECT_ROOT / "models" / "house_price_model.pkl"))
    args = ap.parse_args()

    bundle = load_model(args.model)
    print("Model:", type(bundle.model))
    print("Num features:", len(bundle.feature_names))
    print("Features:")
    for f in bundle.feature_names:
        print("-", f)


if __name__ == "__main__":
    main()


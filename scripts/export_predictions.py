"""Adapter for member 2's src.model.predict_risk; never splits or trains data."""
import argparse
import importlib
from pathlib import Path

import pandas as pd

from src.uncertainty import probabilities_1d, labels_1d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--id-column", required=True)
    parser.add_argument("--label-column", required=True)
    parser.add_argument("--model-id", required=True, help="Same frozen model artifact hash/version for all splits")
    parser.add_argument("--split", required=True, choices=["conf_cal", "validation", "test"])
    parser.add_argument("--predict-module", default="src.model")
    args = parser.parse_args()
    frame = pd.read_csv(args.input, dtype={args.id_column: str})
    if args.id_column == args.label_column:
        raise ValueError("ID and label columns must differ")
    if frame.empty or frame[args.id_column].isna().any() or frame[args.id_column].duplicated().any():
        raise ValueError("Input needs nonempty rows with unique, nonmissing sample IDs")
    y = labels_1d(frame[args.label_column], len(frame))
    # Default prediction input excludes protected attributes, ID and target.
    excluded = {args.id_column, args.label_column, "SEX", "AGE", "EDUCATION", "MARRIAGE"}
    x = frame.drop(columns=[c for c in frame.columns if c in excluded])
    predict_risk = importlib.import_module(args.predict_module).predict_risk
    p = probabilities_1d(predict_risk(x, model_name="main"))
    if len(p) != len(frame):
        raise ValueError("Prediction count mismatch")
    out = pd.DataFrame({"sample_id": frame[args.id_column], "y_true": y, "probability": p,
                        "model_id": args.model_id, "split": args.split})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig", lineterminator="\n")
    print(f"Exported {len(out)} {args.split} rows to {args.output}")


if __name__ == "__main__":
    main()

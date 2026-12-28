"""Interactive CLI predictor using the trained Getting Over It ML models.

Loads the saved XGBoost classifier (pickle) and Mamdani Fuzzy Risk scorer,
and predicts on real gameplay states from goi_dataset_enriched.csv (or custom values).

Usage:
    # Predict on 10 random real gameplay states (shows Actual vs Predicted):
    python ml_analysis/predict.py --samples 10

    # Predict on a single custom state:
    python ml_analysis/predict.py --min-ray 6.0 --speed 8.5 --gap 15.0

    # Predict on a specific row index from the dataset:
    python ml_analysis/predict.py --row 42
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fuzzy_risk import evaluate_fuzzy_risk

MODEL_PKL = HERE / "models" / "best_classifier.pkl"
DATA_CSV = HERE / "data" / "goi_dataset_enriched.csv"


def load_bundle():
    if not MODEL_PKL.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PKL}. Run ml_analysis/run_all.py first.")
    with open(MODEL_PKL, "rb") as f:
        return pickle.load(f)


def predict_row(bundle: dict, row: pd.Series) -> dict:
    x = row[bundle["features"]].to_numpy(dtype=np.float32).reshape(1, -1)
    if bundle["needs_std"]:
        x = bundle["scaler"].transform(x)
    prob = float(bundle["model"].predict_proba(x)[0, 1])
    pred = int(prob >= 0.5)
    fz_score, fz_label, _ = evaluate_fuzzy_risk(
        float(row["min_ray"]),
        float(row["pot_speed"]),
        float(row["gap_below_record"]),
    )
    return {
        "grip_prob": prob,
        "grip_pred": "Grip" if pred == 1 else "No Grip",
        "grip_actual": "Grip" if int(row["target_head_grip"]) == 1 else "No Grip",
        "correct": pred == int(row["target_head_grip"]),
        "fuzzy_score": fz_score,
        "fuzzy_label": fz_label,
        "level": str(row.get("level_name", "?")),
        "progress": float(row.get("progress", 0.0)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=10, help="number of random real rows to predict")
    ap.add_argument("--row", type=int, default=None, help="specific dataset row index to predict")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-ray", type=float, default=None, help="custom nearest terrain distance")
    ap.add_argument("--speed", type=float, default=None, help="custom pot speed")
    ap.add_argument("--gap", type=float, default=None, help="custom distance behind record")
    args = ap.parse_args()

    bundle = load_bundle()
    df = pd.read_csv(DATA_CSV)

    if args.min_ray is not None or args.speed is not None or args.gap is not None:
        med = df.median(numeric_only=True)
        row = med.copy()
        row["min_ray"] = args.min_ray if args.min_ray is not None else float(med["min_ray"])
        row["pot_speed"] = args.speed if args.speed is not None else float(med["pot_speed"])
        row["gap_below_record"] = args.gap if args.gap is not None else float(med["gap_below_record"])
        row["target_head_grip"] = 0
        out = predict_row(bundle, row)
        print(f"Custom state: min_ray={row['min_ray']:.2f}, speed={row['pot_speed']:.2f}, gap={row['gap_below_record']:.2f}")
        print(f"  {bundle['model_name']} -> {out['grip_pred']} ({out['grip_prob']*100:.1f}% grip probability)")
        print(f"  Mamdani Fuzzy Risk -> {out['fuzzy_score']:.1f}/100 ({out['fuzzy_label']})")
        return

    if args.row is not None:
        rows = df.iloc[[args.row]]
    else:
        rows = df.sample(n=min(args.samples, len(df)), random_state=args.seed)

    print(f"Model: {bundle['model_name']} | Predictions on {len(rows)} real gameplay state(s):\n")
    print(f"{'Row':>6} | {'Level':<15} | {'Prog':>6} | {'Actual':<7} | {'Pred':<7} | {'Prob':>6} | {'OK?':<4} | {'Fuzzy Risk'}")
    print("-" * 86)
    correct = 0
    for idx, row in rows.iterrows():
        out = predict_row(bundle, row)
        correct += int(out["correct"])
        mark = "YES" if out["correct"] else "NO"
        print(
            f"{idx:>6} | {out['level'][:15]:<15} | {out['progress']:6.1f} | "
            f"{out['grip_actual']:<7} | {out['grip_pred']:<7} | {out['grip_prob']*100:5.1f}% | "
            f"{mark:<4} | {out['fuzzy_score']:5.1f} ({out['fuzzy_label']})"
        )
    print(f"\nBatch accuracy: {correct}/{len(rows)} ({100.0 * correct / len(rows):.1f}%)")


if __name__ == "__main__":
    main()

"""Mamdani Fuzzy Inference System (FIS) for Getting Over It climb-risk scoring.

Implements the full Theory Week 4 & Week 8 Mamdani pipeline in pure NumPy:
  1. Fuzzification (triangular & trapezoidal shoulder membership functions)
  2. Complete 27-rule (3 x 3 x 3) IF-THEN rule base
  3. Min t-norm rule evaluation (AND)
  4. Min implication (clipping)
  5. Max aggregation
  6. Centroid defuzzification -> risk score in [0, 100]

Inputs (crisp):
  - min_ray:        nearest terrain distance from pot [0, 15]
  - pot_speed:      pot speed magnitude [0, 15]
  - gap_below_rec:  how far behind record the pot sits [0, 50]
"""
from __future__ import annotations

import numpy as np


def trapmf(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.zeros_like(x)
    # rising edge
    if b > a:
        idx = (x > a) & (x < b)
        y[idx] = (x[idx] - a) / (b - a)
    # flat top
    y[(x >= b) & (x <= c)] = 1.0
    # falling edge
    if d > c:
        idx = (x > c) & (x < d)
        y[idx] = (d - x[idx]) / (d - c)
    return y


def trimf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return trapmf(x, a, b, b, c)


# Output universe: risk score 0..100
RISK_U = np.linspace(0.0, 100.0, 201)
RISK_MF = {
    "Low": trapmf(RISK_U, 0.0, 0.0, 25.0, 45.0),
    "Medium": trimf(RISK_U, 25.0, 50.0, 75.0),
    "High": trapmf(RISK_U, 55.0, 75.0, 100.0, 100.0),
}


def fuzzify_inputs(min_ray: float, pot_speed: float, gap_below: float) -> dict[str, dict[str, float]]:
    r = float(np.clip(min_ray, 0.0, 15.0))
    s = float(np.clip(pot_speed, 0.0, 15.0))
    g = float(np.clip(gap_below, 0.0, 50.0))

    return {
        "clearance": {
            "Close": float(trapmf(r, 0.0, 0.0, 1.0, 3.0)),
            "Moderate": float(trimf(r, 1.5, 4.0, 7.5)),
            "Open": float(trapmf(r, 5.5, 8.5, 15.0, 15.0)),
        },
        "speed": {
            "Slow": float(trapmf(s, 0.0, 0.0, 1.5, 4.0)),
            "Medium": float(trimf(s, 2.5, 6.0, 9.5)),
            "Fast": float(trapmf(s, 7.5, 11.0, 15.0, 15.0)),
        },
        "gap": {
            "Small": float(trapmf(g, 0.0, 0.0, 2.0, 6.0)),
            "Medium": float(trimf(g, 4.0, 12.0, 22.0)),
            "Large": float(trapmf(g, 16.0, 28.0, 50.0, 50.0)),
        },
    }


def _rule_consequent(clearance: str, speed: str, gap: str) -> str:
    """27-rule intuitive climbing risk table."""
    score = 0
    score += {"Close": 0, "Moderate": 1, "Open": 2}[clearance]
    score += {"Slow": 0, "Medium": 1, "Fast": 2}[speed]
    score += {"Small": 0, "Medium": 1, "Large": 2}[gap]
    if score <= 1:
        return "Low"
    if score <= 3:
        return "Medium"
    return "High"


RULE_BASE = [
    (c, s, g, _rule_consequent(c, s, g))
    for c in ("Close", "Moderate", "Open")
    for s in ("Slow", "Medium", "Fast")
    for g in ("Small", "Medium", "Large")
]


def evaluate_fuzzy_risk(min_ray: float, pot_speed: float, gap_below: float) -> tuple[float, str, np.ndarray]:
    """Return (centroid_risk_0_100, linguistic_label, aggregated_output_mf)."""
    mfs = fuzzify_inputs(min_ray, pot_speed, gap_below)
    agg = np.zeros_like(RISK_U)

    for c, s, g, out_term in RULE_BASE:
        firing = min(mfs["clearance"][c], mfs["speed"][s], mfs["gap"][g])
        if firing > 0.0:
            clipped = np.minimum(firing, RISK_MF[out_term])
            agg = np.maximum(agg, clipped)

    area = float(agg.sum())
    centroid = float((agg * RISK_U).sum() / area) if area > 0.0 else 50.0
    if centroid < 35.0:
        label = "Low"
    elif centroid < 65.0:
        label = "Medium"
    else:
        label = "High"
    return centroid, label, agg


def batch_fuzzy_risk(min_rays: np.ndarray, pot_speeds: np.ndarray, gaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = np.empty(len(min_rays), dtype=np.float32)
    labels = np.empty(len(min_rays), dtype=object)
    for i in range(len(min_rays)):
        sc, lb, _ = evaluate_fuzzy_risk(float(min_rays[i]), float(pot_speeds[i]), float(gaps[i]))
        scores[i] = sc
        labels[i] = lb
    return scores, labels


if __name__ == "__main__":
    score, label, _ = evaluate_fuzzy_risk(min_ray=6.5, pot_speed=9.0, gap_below=18.0)
    print(f"Sample high-risk state -> score={score:.1f}/100 ({label})")
    score2, label2, _ = evaluate_fuzzy_risk(min_ray=0.8, pot_speed=0.5, gap_below=0.5)
    print(f"Sample safe state      -> score={score2:.1f}/100 ({label2})")

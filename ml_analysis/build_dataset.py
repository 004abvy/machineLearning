"""Build a real tabular CSV dataset from existing Getting Over It RL planner rollouts (.npz).

Reads all runs/**/plan_r*.npz files, aligns both 113-dim and 125-dim observation vectors
to named columns using goi_env.layout.OBS_FIELDS, attaches level metadata from scripts/levels.py,
and derives clean, non-leaky classification and regression targets.

Usage:
    python ml_analysis/build_dataset.py
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from goi_env.layout import OBS_FIELDS
from levels import level_for

OUT_DIR = Path(__file__).resolve().parent / "data"
OUT_CSV = OUT_DIR / "goi_dataset.csv"


def _column_names() -> list[str]:
    names = list(OBS_FIELDS)  # 63 fields
    names += [f"ray_{i}" for i in range(32)]  # 32 pot terrain rays
    names += [
        "prop_present", "prop_dx", "prop_dy", "prop_vx", "prop_vy",
        "prop_sin", "prop_cos", "prop_angvel",
    ]  # 8 nearest-prop fields
    names += [
        "prev_ax0", "prev_ay0", "prev_ax1", "prev_ay1",
        "prev_ax2", "prev_ay2", "prev_ax3", "prev_ay3",
    ]  # 4 previous 2D actions
    names += ["stuck_ratio", "gap_below_record"]  # 2 trailing signals
    assert len(names) == 113, f"Expected 113 aligned columns, got {len(names)}"
    return names


def _align_obs(obs: np.ndarray) -> np.ndarray:
    """Align 113-dim or 125-dim (with 12 extra head rays) observations into 113 columns."""
    d = obs.shape[1]
    if d == 113:
        return obs.astype(np.float32, copy=False)
    if d == 125:
        # Layout: 63 OBS_FIELDS + 32 pot rays + 12 head rays + 8 props + 10 tail
        return np.concatenate([obs[:, :95], obs[:, 107:125]], axis=1).astype(np.float32, copy=False)
    # Fallback for any unexpected ray count: first 63 + last 18 padded/sliced safely
    raise ValueError(f"Unsupported observation width: {d}")


def build_dataset() -> pd.DataFrame:
    pattern = str(ROOT / "runs" / "**" / "plan_r*.npz")
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise FileNotFoundError(f"No planner .npz files found matching {pattern}")

    cols = _column_names()
    frames: list[pd.DataFrame] = []

    for fpath in files:
        z = np.load(fpath)
        if "obs" not in z or "actions" not in z:
            continue
        obs = _align_obs(z["obs"])
        actions = z["actions"].astype(np.float32, copy=False)
        n = min(len(obs), len(actions))
        obs = obs[:n]
        actions = actions[:n]

        df = pd.DataFrame(obs, columns=cols)
        df["action_x"] = actions[:, 0]
        df["action_y"] = actions[:, 1]
        df["run_name"] = Path(fpath).parent.name
        df["source_file"] = Path(fpath).name
        df["step_idx"] = np.arange(n, dtype=np.int32)
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)

    # Derived geometric / physics features
    ray_cols = [f"ray_{i}" for i in range(32)]
    ray_vals = full[ray_cols].to_numpy(dtype=np.float32)
    full["min_ray"] = ray_vals.min(axis=1)
    full["mean_ray"] = ray_vals.mean(axis=1)
    full["std_ray"] = ray_vals.std(axis=1)
    full["pot_speed"] = np.sqrt(full["pot_vx"] ** 2 + full["pot_vy"] ** 2)
    full["cursor_dist"] = np.sqrt(full["cursor_dx"] ** 2 + full["cursor_dy"] ** 2)
    full["cursor_head_dist"] = np.sqrt(full["cursor_head_dx"] ** 2 + full["cursor_head_dy"] ** 2)
    full["action_mag"] = np.sqrt(full["action_x"] ** 2 + full["action_y"] ** 2)
    full["ahead10_dist"] = np.sqrt(full["ahead10_dx"] ** 2 + full["ahead10_dy"] ** 2)
    full["ahead20_dist"] = np.sqrt(full["ahead20_dx"] ** 2 + full["ahead20_dy"] ** 2)

    # Level metadata (nominal + ordinal)
    lvl_info = [level_for(float(p)) for p in full["progress"].to_numpy()]
    full["level_id"] = [t[0] for t in lvl_info]
    full["level_name"] = [t[1] for t in lvl_info]

    # Discretised speed bin (Theory W2-W3 binning)
    full["speed_bin"] = pd.qcut(full["pot_speed"], q=3, labels=["Low", "Medium", "High"])

    # Targets:
    # 1) Binary classification: hammer head gripping terrain (head_contact == 1)
    full["target_head_grip"] = (full["head_contact"] >= 0.5).astype(np.int32)

    # 2) Multiclass classification (4 real gameplay phases):
    #    0 = Grounded/Steady, 1 = Climbing Up, 2 = Falling, 3 = Airborne/Swing
    airborne = (full["pot_contact"] < 0.5) & (full["head_contact"] < 0.5)
    falling = (~airborne) & (full["pot_vy"] < -1.0)
    climbing = (~airborne) & (full["pot_vy"] > 1.0)
    phase = np.zeros(len(full), dtype=np.int32)
    phase[climbing] = 1
    phase[falling] = 2
    phase[airborne] = 3
    full["target_phase"] = phase
    phase_names = {0: "Grounded", 1: "Climbing", 2: "Falling", 3: "Airborne"}
    full["phase_name"] = full["target_phase"].map(phase_names)

    # 3) Regression target: continuous mouse action magnitude
    full["target_action_mag"] = full["action_mag"].astype(np.float32)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(full):,} rows x {full.shape[1]} columns from {len(frames)} rollouts -> {OUT_CSV}")
    print("Head-grip class balance:", full["target_head_grip"].value_counts(normalize=True).round(3).to_dict())
    print("Movement phase counts:", full["phase_name"].value_counts().to_dict())
    print("Levels represented:", full["level_name"].nunique())
    return full


if __name__ == "__main__":
    build_dataset()

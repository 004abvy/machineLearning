"""Record clean, accurate full-game rollouts from krzim's pretrained policy (pretrained/policy.npz).

Runs headless inside Getting Over It, plays full episodes using the pure-NumPy pretrained policy,
and saves both raw .npz rollouts and a clean tabular CSV ready for ml_analysis.

Usage:
    python ml_analysis/record_pretrained.py --game-dir "C:\\...\\Getting Over It" --episodes 2 --steps 4500
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from goi_env import GoiEnv
from goi_env.layout import OBS_FIELDS
from levels import level_for
from play_pretrained import DEFAULT_POLICY, make_policy

OUT_DIR = Path(__file__).resolve().parent / "data"
OUT_NPZ = OUT_DIR / "pretrained_rollouts.npz"
OUT_CSV = OUT_DIR / "goi_pretrained_dataset.csv"


def _col_names() -> list[str]:
    names = list(OBS_FIELDS)
    names += [f"ray_{i}" for i in range(32)]
    names += ["prev_ax0", "prev_ay0", "prev_ax1", "prev_ay1",
              "prev_ax2", "prev_ay2", "prev_ax3", "prev_ay3"]
    names += ["stuck_ratio", "gap_below_record"]
    assert len(names) == 105, f"Expected 105 columns for props=False, got {len(names)}"
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", default=os.environ.get("GOI_GAME_DIR"), help="install folder")
    ap.add_argument("--policy", default=str(DEFAULT_POLICY))
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--steps", type=int, default=4500, help="max actions per episode (4500 = 2.5 min at k=4)")
    ap.add_argument("--noise", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.game_dir:
        ap.error("pass --game-dir or set GOI_GAME_DIR")

    act = make_policy(Path(args.policy), noise=args.noise, seed=args.seed)
    env = GoiEnv(args.game_dir, k=4, stall_steps=None, snake_ends=False, props=False,
                 render_mode=None, headless=True)

    all_obs, all_act, all_rew, all_ep, all_step = [], [], [], [], []
    bests = []
    try:
        for ep in range(args.episodes):
            obs, info = env.reset()
            best = info.get("best_progress", 0.0)
            for t in range(args.steps):
                a = act(obs)
                next_obs, rew, terminated, truncated, info = env.step(a)
                all_obs.append(obs.astype(np.float32))
                all_act.append(a.astype(np.float32))
                all_rew.append(float(rew))
                all_ep.append(ep)
                all_step.append(t)
                best = max(best, info.get("best_progress", 0.0))
                obs = next_obs
                if terminated or truncated:
                    break
            bests.append(best)
            print(f"Episode {ep+1}/{args.episodes}: {t+1} steps, best progress = {best:.1f}m ({level_for(best)[1]})")
    finally:
        env.close()

    obs_arr = np.stack(all_obs)
    act_arr = np.stack(all_act)
    rew_arr = np.array(all_rew, dtype=np.float32)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, obs=obs_arr, actions=act_arr, rewards=rew_arr,
                        episode=np.array(all_ep, dtype=np.int32), step=np.array(all_step, dtype=np.int32))

    cols = _col_names()
    df = pd.DataFrame(obs_arr, columns=cols)
    df["action_x"] = act_arr[:, 0]
    df["action_y"] = act_arr[:, 1]
    df["reward"] = rew_arr
    df["episode"] = np.array(all_ep, dtype=np.int32)
    df["step_idx"] = np.array(all_step, dtype=np.int32)
    ray_vals = df[[f"ray_{i}" for i in range(32)]].to_numpy(dtype=np.float32)
    df["min_ray"] = ray_vals.min(axis=1)
    df["mean_ray"] = ray_vals.mean(axis=1)
    df["std_ray"] = ray_vals.std(axis=1)
    df["pot_speed"] = np.sqrt(df["pot_vx"] ** 2 + df["pot_vy"] ** 2)
    df["cursor_dist"] = np.sqrt(df["cursor_dx"] ** 2 + df["cursor_dy"] ** 2)
    df["cursor_head_dist"] = np.sqrt(df["cursor_head_dx"] ** 2 + df["cursor_head_dy"] ** 2)
    df["ahead10_dist"] = np.sqrt(df["ahead10_dx"] ** 2 + df["ahead10_dy"] ** 2)
    df["action_mag"] = np.sqrt(df["action_x"] ** 2 + df["action_y"] ** 2)
    df["target_action_mag"] = df["action_mag"].astype(np.float32)
    lvl = [level_for(float(p)) for p in df["progress"].to_numpy()]
    df["level_id"] = [t[0] for t in lvl]
    df["level_name"] = [t[1] for t in lvl]
    df["speed_bin"] = pd.qcut(df["pot_speed"], q=3, labels=["Low", "Medium", "High"], duplicates="drop")
    df["target_head_grip"] = (df["head_contact"] >= 0.5).astype(np.int32)
    airborne = (df["pot_contact"] < 0.5) & (df["head_contact"] < 0.5)
    falling = (~airborne) & (df["pot_vy"] < -1.0)
    climbing = (~airborne) & (df["pot_vy"] > 1.0)
    phase = np.zeros(len(df), dtype=np.int32)
    phase[climbing] = 1
    phase[falling] = 2
    phase[airborne] = 3
    df["target_phase"] = phase
    df["phase_name"] = df["target_phase"].map({0: "Grounded", 1: "Climbing", 2: "Falling", 3: "Airborne"})
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df):,} clean pretrained rows -> {OUT_CSV} (levels: {df['level_name'].nunique()})")


if __name__ == "__main__":
    main()

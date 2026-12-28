"""Play Getting Over It using krzim's pretrained JAX policy (pretrained/policy.npz) in pure NumPy."""
import argparse
import itertools
import os
from pathlib import Path

import numpy as np
from gymnasium.wrappers import TimeLimit

from evaluate import PROGRESS, EvalUI
from goi_env import GoiEnv

DEFAULT_POLICY = Path(__file__).resolve().parent.parent / "pretrained" / "policy.npz"


def make_policy(npz_path: Path, noise: float = 0.5, seed: int = 0):
    w = np.load(npz_path, allow_pickle=False)
    obs_mean = w["obs_mean"]
    obs_std = np.sqrt(w["obs_var"] + 1e-8)
    pi0_w, pi0_b = w["pi0_w"], w["pi0_b"]
    pi1_w, pi1_b = w["pi1_w"], w["pi1_b"]
    mu_w, mu_b = w["mu_w"], w["mu_b"]
    std = np.exp(w["log_std"])
    rng = np.random.default_rng(seed)

    def act(obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs - obs_mean) / obs_std, -10.0, 10.0)
        h = np.tanh(np.tanh(x @ pi0_w + pi0_b) @ pi1_w + pi1_b)
        mean = np.tanh(h @ mu_w + mu_b)
        if noise > 0:
            action = mean + noise * std * rng.standard_normal(2)
        else:
            action = mean
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    return act


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", default=str(DEFAULT_POLICY), help="path to policy.npz")
    ap.add_argument("--game-dir", default=os.environ.get("GOI_GAME_DIR"), help="install folder (or set GOI_GAME_DIR)")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--steps", type=int, default=9000, help="max actions per episode (9000 = 5 min at k=4)")
    ap.add_argument("--noise", type=float, default=0.5, help="exploration noise scale (0.5 matches eval)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.game_dir:
        ap.error("pass --game-dir or set GOI_GAME_DIR")

    act = make_policy(Path(args.policy), noise=args.noise, seed=args.seed)
    env = TimeLimit(
        GoiEnv(args.game_dir, k=4, stall_steps=None, snake_ends=False, props=False, render_mode="human"),
        args.steps,
    )
    ui = EvalUI(args.episodes, title="GOI Pretrained Eval")
    bests = []
    wins = 0
    try:
        while len(bests) < args.episodes:
            obs, info = env.reset()
            best = info.get("best_progress", 0.0)
            ui.skip = False
            if ui.stop:
                break
            for step in itertools.count():
                obs, _, terminated, truncated, info = env.step(act(obs))
                best = max(best, info.get("best_progress", 0.0))
                elapsed_s = (step + 1) * 4 / 120.0
                ui.update(len(bests) + 1, args.episodes, float(obs[PROGRESS]), best, elapsed_s)
                if ui.skip or ui.stop:
                    ui.record_episode(len(bests) + 1, best, elapsed_s, "skipped" if ui.skip else "stopped")
                    bests.append(best)
                    break
                if terminated or truncated:
                    won = bool(terminated and not info.get("fell_in_lake"))
                    note = "WIN!" if won else ("fell" if terminated else "time")
                    ui.record_episode(len(bests) + 1, best, elapsed_s, note)
                    bests.append(best)
                    if won:
                        wins += 1
                    break
            if ui.stop:
                break
    finally:
        ui.close()
        env.close()

    if bests:
        print("best route progress per episode:", ", ".join(f"{b:.0f}" for b in bests))
        print(f"mean {np.mean(bests):.1f}, median {np.median(bests):.1f} over {len(bests)} episodes (wins: {wins})")


if __name__ == "__main__":
    main()

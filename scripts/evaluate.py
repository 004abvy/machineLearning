"""Evaluate a checkpoint the same way every time: episodes from the bottom with the mean action plus scaled exploration
noise (train.act), no stall cutoff, saved starts or rewinds, just the real game. Prints each episode's best route
progress. One process per game with seeded noise, so a rerun with the same --seed plays the same episodes. With
--then FROM:CHECKPOINT, a specialist takes over from that route progress on (train.chain)."""
import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from gymnasium.wrappers import TimeLimit

from goi_env import OBS_FIELDS, GoiEnv
from goi_env.env import MOUSE
from levels import LEVELS, format_eval_levels, level_for
from train import STALL_SECONDS, chain, parse_then

PROGRESS = OBS_FIELDS.index("progress")


class EvalUI:
    """Compact always-on-top speedrun split timer with per-level splits, cumulative time, and episode history."""

    def __init__(self, total_episodes, title="GOI Eval"):
        import tkinter as tk
        self.skip = False
        self.stop = False
        self.root = tk.Tk()
        self.root.title(title)
        self.root.attributes("-topmost", True)
        self.root.resizable(False, False)
        self.root.geometry("+20+20")

        top = tk.Frame(self.root)
        top.pack(fill=tk.X, padx=8, pady=(6, 4))
        self.label = tk.Label(top, text=f"Ep 1/{total_episodes}  |  Total: 0.0s  |  Lv1 {LEVELS[0][2]}  |  Best: 0.0m",
                              font=("Segoe UI", 10, "bold"), anchor="w")
        self.label.pack(side=tk.LEFT, padx=(0, 10))
        tk.Button(top, text="Next Episode >>", command=lambda: setattr(self, "skip", True),
                  bg="#2563eb", fg="white", font=("Segoe UI", 9, "bold"), padx=10, pady=3).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(top, text="Stop", command=lambda: setattr(self, "stop", True), padx=8, pady=3).pack(side=tk.LEFT)

        self.splits_label = tk.Label(self.root, text="", font=("Consolas", 9), justify=tk.LEFT, anchor="w", fg="#111827")
        self.splits_label.pack(fill=tk.X, padx=10, pady=(0, 4))

        self.history = tk.Label(self.root, text="", font=("Consolas", 9), justify=tk.LEFT, anchor="w", fg="#4b5563")
        self.history.pack(fill=tk.X, padx=10, pady=(0, 6))

        self._ep = 0
        self._lvl_idx = 0
        self._lvl_start_s = 0.0
        self._splits = []
        self._past = []
        self.root.protocol("WM_DELETE_WINDOW", lambda: setattr(self, "stop", True))
        self.root.update()

    def _reset_ep(self, ep):
        self._ep = ep
        self._lvl_idx = 0
        self._lvl_start_s = 0.0
        self._splits = []

    def update(self, ep, total, cur_prog, best_prog, elapsed_s):
        if ep != self._ep:
            self._reset_ep(ep)
        while self._lvl_idx < len(LEVELS) and cur_prog >= LEVELS[self._lvl_idx][1]:
            _, _, lname = LEVELS[self._lvl_idx]
            split_s = elapsed_s - self._lvl_start_s
            self._splits.append((self._lvl_idx + 1, lname, split_s, elapsed_s))
            self._lvl_start_s = elapsed_s
            self._lvl_idx += 1

        clvl, cname = level_for(cur_prog)
        blvl, bname = level_for(best_prog)
        self.label.config(
            text=f"Ep {ep}/{total}  |  Total: {elapsed_s:5.1f}s  |  Now: {cur_prog:5.1f}m (Lv{clvl} {cname})  |  Best: {best_prog:5.1f}m (Lv{blvl})"
        )
        lines = [f"  Lv{n:<2d} {name:<26s}: {sp:5.1f}s  (cum: {cum:5.1f}s)" for n, name, sp, cum in self._splits]
        if self._lvl_idx < len(LEVELS):
            _, _, cur_name = LEVELS[self._lvl_idx]
            cur_sp = elapsed_s - self._lvl_start_s
            lines.append(f"> Lv{self._lvl_idx + 1:<2d} {cur_name:<26s}: {cur_sp:5.1f}s  (cum: {elapsed_s:5.1f}s)")
        lines.append(f"  -- Cumulative Ep {ep}: {elapsed_s:5.1f}s  (Best: {best_prog:5.1f}m)")
        self.splits_label.config(text="\n".join(lines))
        self.root.update()

    def record_episode(self, ep, best_prog, elapsed_s, note=""):
        blvl, bname = level_for(best_prog)
        splits = {n: sp for n, _, sp, _ in self._splits}
        self._past.append((ep, best_prog, f"Lv{blvl} {bname}", elapsed_s, note, splits))
        recent = self._past[-6:]
        max_lvl = max([max(row[5].keys(), default=1) for row in recent] + [1])
        cols = list(range(1, max_lvl + 1))
        hdr = f"{'Ep':<4s} | {'Best':>6s} | {'Level':<22s} | {'Total':>6s} | " + " | ".join(f"{'Lv' + str(c):>6s}" for c in cols)
        sep = "-" * len(hdr)
        rows = [hdr, sep]
        for e_num, b, lvl_txt, tot, nt, sp_map in recent:
            lv_cells = " | ".join(f"{sp_map[c]:5.1f}s" if c in sp_map else f"{'-':>6s}" for c in cols)
            rows.append(f"#{e_num:<3d} | {b:5.1f}m | {lvl_txt[:22]:<22s} | {tot:5.1f}s | {lv_cells}")
        self.history.config(text="\n".join(rows))
        self.root.update()

    def close(self):
        try:
            self.root.destroy()
        except Exception:
            pass


def play(checkpoint, game_dir, k, steps, episodes, seed, noise=0.5, then=(), render=False, smooth=0.0, mouse=None):
    """One game plays `episodes` episodes; returns each one's best progress."""
    torch.set_num_threads(1)
    player = chain(checkpoint, then, noise)
    head_rays = max(0, player.inputs - 113)
    if mouse is None:
        meta_path = Path(checkpoint).resolve().parent.parent / "meta.json"
        if meta_path.exists():
            mouse = float(json.loads(meta_path.read_text(encoding="utf-8")).get("mouse", MOUSE))
        else:
            mouse = MOUSE
    env = TimeLimit(GoiEnv(game_dir, k=k, stall_steps=int(STALL_SECONDS * 120 / k), stall_ends=False,
                           head_rays=head_rays, mouse=mouse, render_mode="human" if render else None), steps)
    torch.manual_seed(seed)
    bests = []
    ui = EvalUI(episodes) if render else None
    try:
        while len(bests) < episodes:
            obs, info = env.reset()
            best = info.get("best_progress", 0.0)
            if ui:
                ui.skip = False
                if ui.stop:
                    break
            prev_action = None
            for step in itertools.count():
                action = player(obs, step)
                if smooth > 0.0:
                    action = action if prev_action is None else (1.0 - smooth) * action + smooth * prev_action
                    prev_action = action
                obs, _, terminated, truncated, info = env.step(action)
                best = max(best, info.get("best_progress", 0.0))
                elapsed_s = (step + 1) * k / 120.0
                if ui:
                    ui.update(len(bests) + 1, episodes, float(obs[PROGRESS]), best, elapsed_s)
                    if ui.skip or ui.stop:
                        ui.record_episode(len(bests) + 1, best, elapsed_s, "skipped" if ui.skip else "stopped")
                        bests.append(best)
                        break
                if terminated or truncated:
                    if ui:
                        note = "WIN!" if (terminated and not info.get("fell_in_lake")) else ("fell" if terminated else "time")
                        ui.record_episode(len(bests) + 1, best, elapsed_s, note)
                    bests.append(best)
                    break
            if ui and ui.stop:
                break
    finally:
        if ui:
            ui.close()
        env.close()
    return bests


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", help="a checkpoint .zip from runs/<name>/checkpoints")
    ap.add_argument("--game-dir", default=os.environ.get("GOI_GAME_DIR"), help="install folder (or set GOI_GAME_DIR)")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--games", type=int, default=5, help="games in parallel (at most 5 per install)")
    ap.add_argument("--seconds", type=float, default=100, help="game time per episode")
    ap.add_argument("--k", type=int, default=4, help="physics steps per action; must match training")
    ap.add_argument("--noise", type=float, default=0.5, help="exploration noise scale: 1 as in training, 0 the mean action")
    ap.add_argument("--seed", type=int, default=0, help="first game's seed (games use seed, seed + 1, ...)")
    ap.add_argument("--then", nargs="*", default=[], metavar="FROM:CHECKPOINT",
                    help="specialists that take over from a route progress on")
    ap.add_argument("--render", action="store_true", help="show the game window at real speed")
    ap.add_argument("--smooth", type=float, default=0.0, help="action smoothing factor (0 = off, 0.4-0.7 = smoother swings)")
    ap.add_argument("--mouse", type=float, default=None, help="mouse scale (defaults to run meta.json or 12.0)")
    args = ap.parse_args()
    if not args.game_dir:
        ap.error("pass --game-dir or set GOI_GAME_DIR")

    games = min(args.games, args.episodes)
    shares = [args.episodes // games + (i < args.episodes % games) for i in range(games)]
    steps = int(args.seconds * 120 / args.k)
    with ProcessPoolExecutor(games) as ex:
        runs = ex.map(play, [args.checkpoint] * games, [args.game_dir] * games, [args.k] * games, [steps] * games,
                      shares, range(args.seed, args.seed + games), [args.noise] * games,
                      [parse_then(args.then)] * games, [args.render] * games, [args.smooth] * games, [args.mouse] * games)
        bests = sorted((b for run in runs for b in run), reverse=True)
    print("best route progress per episode:", ", ".join(f"{b:.0f}" for b in bests))
    print(f"mean {np.mean(bests):.1f}, median {np.median(bests):.1f} over {len(bests)} episodes of {args.seconds:.0f} s")
    summary = format_eval_levels(bests)
    if summary:
        print(summary)


if __name__ == "__main__":
    main()

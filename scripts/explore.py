"""Go-Explore (Ecoffet et al., 2021) for a stretch where no policy ever succeeds: no network, just random held mouse
strokes from an archive of the game's exact states, always returning to the most promising ones. Small lucky gains
(from the playground, 4% of random 15 s tries gain 5 where the trained specialist gains 0) chain up the stretch.

Each game explores on its own from a placed start (--start, --start + 0.5, ... per game). A cell is 1 unit of route
progress x 2 of height; it keeps the state first reached there (or reached in fewer steps). Cells are chosen by
1/sqrt(1 + times chosen) x exp((cell progress - furthest) / --focus). A path to the goal becomes a demo: the placement,
its actions, and where the explorer loaded a saved state (a load rebuilds the physics world, so a replay loads at the
same steps; train.demo_steps). Touching the Snake or the lake throws the segment away.

With --policy, a trained policy plays the segments (its exploration noise scaled by --noise) instead of random strokes.
Random-stroke paths proved impossible to learn from (imitating 42 garden demos: 1/320; PPO starting along them: 0/320),
while self-imitation of a policy's own successes lifted the girder launch from 4% to 27%: a policy's paths are in its
own style, so imitate.py can learn them.

    python scripts/explore.py --start 290 --goal 335 --out runs/demos/playground.npz
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from goi_env import OBS_FIELDS, GoiEnv

PROGRESS, POT_Y, POT, HEAD, HCOS, HSIN = (
    OBS_FIELDS.index(f) for f in ("progress", "pot_y", "pot_contact", "head_contact", "hammer_cos", "hammer_sin")
)


def cell(obs):
    quad = int(((np.arctan2(obs[HSIN], obs[HCOS]) + np.pi) / (2.0 * np.pi)) * 4.0) % 4
    return int(obs[PROGRESS]), int(obs[POT_Y] // 2), quad, int(obs[POT] > 0.5)


def strokes(rng, n):
    """n steps of random mouse strokes, each held 8-24 steps; one in ten a still mouse (the hammer goes loose)."""
    out = []
    while len(out) < n:
        a = np.zeros(2) if rng.random() < 0.1 else rng.uniform(-1, 1, 2)
        a *= rng.uniform(0.3, 1.0) / max(np.abs(a).max(), 1e-6) if a.any() else 1
        out += [a] * int(rng.integers(8, 25))
    return np.array(out[:n], np.float32)


def go_explore(game, rng, obs, goal, budget, segment=120, focus=4.0, player=None, info=None,
               log_prefix=None, log_every_s=30.0, save_best=False):
    """Go-Explore from the game's current state (its observation `obs`) for up to `budget` steps. Yields each path
    that reaches `goal`, as its segments (action arrays, each played after loading a saved state), with the game left
    where the path ends. `info` (a dict) gets the furthest progress and the number of cells."""
    info = {} if info is None else info
    start_p = float(obs[PROGRESS])
    archive = {}  # cell -> [state id, path (list of action arrays), steps, times chosen, progress]
    archive[cell(obs)] = [game.save_state(), [], 0, 0, start_p]
    info["furthest"], info["cells"], spent = start_p, 1, 0
    best_held_p, best_path, yielded = start_p, None, 0
    last_log = time.monotonic()
    try:
        while spent < budget:
            cells = list(archive)
            prog = np.array([archive[c][4] for c in cells])
            w = np.exp((prog - prog.max()) / focus) / np.sqrt(1 + np.array([archive[c][3] for c in cells]))
            c = cells[rng.choice(len(cells), p=w / w.sum())]
            state, path, steps, _, _ = archive[c]
            archive[c][3] += 1
            obs = game.load_state(state)
            moves = strokes(rng, segment) if player is None else None
            taken = []
            for t in range(segment):
                a = moves[t] if player is None else np.asarray(player(obs, t), np.float32)
                taken.append(a)
                obs, _, terminated, _, _ = game.step(a)
                spent += 1
                if terminated:  # the lake, the Snake (or the win: then the goal is past it anyway)
                    break
                p, k = float(obs[PROGRESS]), cell(obs)
                if k not in archive or steps + t + 1 < archive[k][2]:
                    if k in archive:
                        game.drop_state(archive[k][0])
                    archive[k] = [game.save_state(), path + [np.array(taken)], steps + t + 1, 0, p]
                info["furthest"], info["cells"] = max(info["furthest"], p), len(archive)
                if (obs[POT] or obs[HEAD]) and p > best_held_p:
                    best_held_p = p
                    best_path = path + [np.array(taken)]
                if p >= goal and (obs[POT] or obs[HEAD]):  # held there: a mid-air peak falls back
                    if log_prefix:
                        print(f"[{log_prefix}] DEMO FOUND at {p:.1f}m ({spent:,}/{budget:,} steps, {len(archive)} cells)", flush=True)
                    yielded += 1
                    yield path + [np.array(taken)]
                    break
            if log_prefix and time.monotonic() - last_log >= log_every_s:
                last_log = time.monotonic()
                print(f"[{log_prefix}] {spent:,}/{budget:,} steps | {len(archive)} cells | furthest {info['furthest']:.1f}m / {goal:.1f}m", flush=True)
        if save_best and yielded == 0 and best_path is not None and best_held_p >= start_p + 8.0:
            if log_prefix:
                print(f"[{log_prefix}] saving best stepping-stone path to {best_held_p:.1f}m (+{best_held_p - start_p:.1f}m)", flush=True)
            yield best_path
    finally:
        for entry in archive.values():
            game.drop_state(entry[0])


def explore(seed, args):
    """One game's Go-Explore; returns its demos [(place, actions, cuts, reached)] and the furthest progress."""
    rng = np.random.default_rng(seed)
    place = (args.start + 0.5 * seed, args.dx)
    player = None
    k, head_rays, mouse = args.k, args.head_rays, args.mouse
    if args.policy:
        import json
        from pathlib import Path
        import torch
        from goi_env.env import MOUSE
        from train import Player
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        ckpt_path = args.policy.partition("@")[0]
        player = Player(ckpt_path, args.noise)
        head_rays = max(head_rays, max(0, player.inputs - 113))
        meta_path = Path(ckpt_path).resolve().parent.parent / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            k = int(meta.get("k", k))
            if mouse is None:
                mouse = float(meta.get("mouse", MOUSE))
    if mouse is None:
        from goi_env.env import MOUSE
        mouse = MOUSE
    game = GoiEnv(args.game_dir, k=k, head_rays=head_rays, mouse=mouse, snake_ends=True,
                  headless=True if args.headless else None)
    demos, info = [], {"cells": 1}
    try:
        obs, _ = game.reset(options={"place": place[0], "dx": place[1]})
        for path in go_explore(game, rng, obs, args.goal, args.steps, args.segment, args.focus, player, info,
                               log_prefix=f"game {seed}", save_best=args.save_best):
            actions = np.concatenate(path)
            cuts = np.cumsum([0] + [len(s) for s in path[:-1]])
            demos.append((np.array(place, np.float32), actions, cuts, len(actions) - 1))
            if len(demos) >= args.demos:
                break
    finally:
        game.close()
    return demos, info["furthest"], info["cells"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game-dir", default=os.environ.get("GOI_GAME_DIR"), help="install folder (or set GOI_GAME_DIR)")
    ap.add_argument("--start", type=float, required=True, help="route distance to place the climber at (+0.5 per game)")
    ap.add_argument("--dx", type=float, default=0.0, help="placement's sideways offset from the route")
    ap.add_argument("--goal", type=float, required=True, help="route progress that makes a path a demo")
    ap.add_argument("--out", required=True, help=".npz of demos (train.py --demos, imitate.py)")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--steps", type=int, default=300_000, help="game steps each game may explore for")
    ap.add_argument("--demos", type=int, default=3, help="demos each game stops after")
    ap.add_argument("--segment", type=int, default=120, help="steps of random strokes per return (4 s)")
    ap.add_argument("--focus", type=float, default=4.0, help="how strongly cells near the furthest are chosen")
    ap.add_argument("--policy", help="a checkpoint that plays the segments instead of random strokes")
    ap.add_argument("--noise", type=float, default=1.0, help="with --policy: its exploration noise scale")
    ap.add_argument("--k", type=int, default=4, help="physics steps per action (auto-detected from meta.json)")
    ap.add_argument("--head-rays", type=int, default=0, help="hammer-head rays (auto-detected from --policy)")
    ap.add_argument("--mouse", type=float, default=None, help="mouse scale (defaults to meta.json or 12.0)")
    ap.add_argument("--headless", action="store_true", help="launch headless games")
    ap.add_argument("--save-best", action="store_true",
                    help="if goal is not reached, save the furthest held path (+8m+) as a stepping-stone demo")
    args = ap.parse_args()
    if not args.game_dir:
        ap.error("pass --game-dir or set GOI_GAME_DIR")

    print(f"Go-Explore: {args.games} game(s), start={args.start:.1f}m -> goal={args.goal:.1f}m "
          f"(budget={args.steps:,} steps/game, demos={args.demos})...", flush=True)
    results = []
    with ProcessPoolExecutor(args.games) as ex:
        future_to_g = {ex.submit(explore, g, args): g for g in range(args.games)}
        for future in as_completed(future_to_g):
            g = future_to_g[future]
            try:  # one game that failed to start or crashed costs only its own demos
                results.append(future.result())
                part, furthest, cells = results[-1]
                print(f"game {g}: {cells} cells, furthest {furthest:.1f}, demos {len(part)}", flush=True)
            except Exception as e:
                print(f"game {g}: failed ({type(e).__name__}: {e})", flush=True)
    demos = [d for part, _, _ in results for d in part]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    arrays = {}
    for j, (place, actions, cuts, reached) in enumerate(demos):
        arrays.update({f"place{j}": place, f"try{j}": actions, f"cuts{j}": cuts})
    np.savez(args.out, reached=np.array([r for *_, r in demos]), goal=args.goal, **arrays)
    print(f"{len(demos)} demos -> {args.out}")


if __name__ == "__main__":
    main()

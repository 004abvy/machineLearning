"""A receding-horizon planner that uses the game itself as its simulator (exact save/load makes failed tries free), the
expert for expert iteration (Anthony et al., 2017; POLO, Lowrey et al., 2019): it finds moves, a network learns them.

From the current state it plays --candidates futures of --horizon steps and scores each by the route progress it holds
at the end (the lake or the Snake rules a future out). Each future is the policy's own mean action plus a held random
offset of a random size (0 for one of them), and a few are pure random mouse strokes: the plans stay close to how the
policy moves, so it can learn them (random-stroke paths, like explore.py's, proved unlearnable). The best future's first
--commit steps are played for real, then it plans again. The committed steps (observation, action) are the labels.

Robust moves (--robust, --sigma): the game is chaotic, and the best of many futures is mostly the luckiest one. Paths the
explorer found through the garden all reached the goal replayed exactly, and none did with N(0, 0.01) added to each
action: no network can repeat moves that precisely. So the --robust-top best futures are played --robust more times with
N(0, --sigma) added to each action (the policy reacting to it), and a future scores the mean of its plays (the lake or
the Snake in any of them rules it out). The committed steps are played with that noise too (DART, Laskey et al., 2017:
the labels, without noise, then cover the states a slightly-off policy reaches, and show how to recover from them).

DAgger (Ross et al., 2011): with --beta below 1, a decision plays the planner's move only with that chance, else the
policy's own mean actions; then only the decision state is labeled (with the planner's first action). A policy
trained on the planner's states alone drifts into states the planner never visited and can't recover there.

    python scripts/plan.py --policy runs/x/checkpoints/ppo_1_steps.zip --place 256 --goal 300 --out runs/plans/garden.npz
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from explore import strokes
from goi_env import OBS_FIELDS, GoiEnv
from goi_env.env import MOUSE
from train import Player, narrow

PROGRESS = OBS_FIELDS.index("progress")
POT, HEAD = OBS_FIELDS.index("pot_contact"), OBS_FIELDS.index("head_contact")


def make_fast_actor(player: Player):
    """Wrap a deterministic Player (noise=0) for fast per-step planning without SB3 Distribution overhead."""
    pol = player.model.policy
    pol.set_training_mode(False)
    rms = player.norm.obs_rms
    mean = rms.mean.astype(np.float32)
    inv_std = (1.0 / np.sqrt(rms.var + player.norm.epsilon)).astype(np.float32)
    clip_obs = float(player.norm.clip_obs)
    norm_obs = bool(player.norm.norm_obs)
    inputs = player.inputs
    has_ext = hasattr(pol, "pi_features_extractor")

    def fast_call(obs, _step=0):
        x = narrow(obs, len(obs) - inputs) if len(obs) > inputs else obs
        if norm_obs:
            x = np.clip((x - mean) * inv_std, -clip_obs, clip_obs)
        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
            feat = pol.extract_features(t, pol.pi_features_extractor) if has_ext else pol.extract_features(t)
            act = pol.action_net(pol.mlp_extractor.forward_actor(feat)).squeeze(0)
            return np.clip(act.numpy(), -1.0, 1.0)

    fast_call.inputs = inputs
    return fast_call


def future(game, state, policy, offsets, horizon, goal=None, speed_weight=3.0):
    """Play one candidate from `state`: returns (score, actions). Offsets None: pure random strokes.

    Scores by held end progress (or lowest progress passed if mid-air), with a consistency/speed reward for reaching
    progress faster and finishing early once `goal` is held for 2 steps instead of wasting the remaining horizon.
    """
    obs, actions, low = game.load_state(state), [], np.inf
    best_held_p, best_held_t, goal_hold = -np.inf, 0, 0
    for t in range(horizon):
        a = offsets[t] if policy is None else np.clip(policy(obs, t) + offsets[t], -1, 1)
        actions.append(np.asarray(a, np.float32))
        obs, _, terminated, _, _ = game.step(actions[-1])
        if terminated and (obs[OBS_FIELDS.index("won")] < 0.5):
            return -np.inf, actions  # the lake or the Snake
        p = float(obs[PROGRESS])
        held = bool(obs[POT] or obs[HEAD])
        low = min(low, p)
        if held and p > best_held_p + 0.05:
            best_held_p, best_held_t = p, t + 1
        if goal is not None and held and p >= goal:
            goal_hold += 1
            if goal_hold >= 2:
                return p + speed_weight * (horizon - (t + 1)) / max(1, horizon), actions
        else:
            goal_hold = 0
    held = bool(obs[POT] or obs[HEAD])
    base = float(obs[PROGRESS]) if held else low
    pace = 0.6 * (horizon - best_held_t) / max(1, horizon) if best_held_t > 0 else 0.0
    return base + pace, actions


def decide(game, state, policy, rng, args):
    """The best future from `state`: optimizes progress, consistency across noisy replays, and speed."""
    tries = []
    for k in range(args.candidates):
        who = None if k < args.random else policy
        size = 1.0 if who is None else 0.0 if k == args.random else rng.uniform(0, args.spread)
        offsets = size * strokes(rng, args.horizon)
        tries.append([*future(game, state, who, offsets, args.horizon, args.goal, args.speed_weight), who, offsets])
    tries.sort(key=lambda t: -t[0])
    if args.robust:
        tries = tries[:args.robust_top]
        for t in tries:
            plays = [future(game, state, t[2], t[3] + args.sigma * rng.standard_normal(t[3].shape),
                            args.horizon, args.goal, args.speed_weight)[0]
                     for _ in range(args.robust)]
            all_s = np.array([t[0], *plays], np.float64)
            finite = all_s[np.isfinite(all_s)]
            if len(finite) == 0:
                t[0] = -np.inf
            elif len(finite) < len(all_s):
                # Prefer higher survival rate; penalize each crash heavily so safe routes win without freezing on -inf ties
                t[0] = float(finite.min() - 25.0 * (len(all_s) - len(finite)))
            else:
                t[0] = float(0.55 * finite.mean() + 0.45 * finite.min() - 0.25 * finite.std())
        tries.sort(key=lambda t: -t[0])
    if tries[0][0] == -np.inf:
        return None, np.zeros((args.horizon, 2), np.float32), None
    return tries[0][2], tries[0][3], tries[0][1]


def plan_run(seed, args):
    """One game: plan from a placed start until the goal or time budget. Returns clean climbing labels & timeline."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    player = Player(args.policy, 0.0)
    head_rays = max(args.head_rays, max(0, player.inputs - 113))
    policy = make_fast_actor(player)
    k = args.k
    mouse = args.mouse
    meta_path = Path(args.policy).resolve().parent.parent / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        k = int(meta.get("k", k))
        if mouse is None:
            mouse = float(meta.get("mouse", MOUSE))
    if mouse is None:
        mouse = MOUSE
    game = GoiEnv(args.game_dir, k=k, head_rays=head_rays, mouse=mouse, stall_steps=int(10 * 120 / k),
                  stall_ends=False, snake_ends=True, headless=args.headless)
    X, A, timeline = [], [], []
    best_p, best_len, reached_goal = -np.inf, 0, False
    try:
        try:
            obs, _ = game.reset(options={"place": args.place + args.step * seed, "dx": args.dx})
        except ValueError:
            return (np.empty((0, game.observation_space.shape[0]), np.float32),
                    np.empty((0, 2), np.float32), np.empty((0,), np.float32), False)
        start_p = best_p = float(obs[PROGRESS])
        steps_per_sec = int(120 / k)
        no_gain = 0
        for decision in range(int(args.seconds * steps_per_sec / args.commit)):
            prev_best = best_p
            state = game.save_state()
            who, offsets, _ = decide(game, state, policy, rng, args)
            obs = game.load_state(state)
            game.drop_state(state)
            planner = rng.random() < args.beta
            for t in range(args.commit):
                move = np.clip(offsets[t] if who is None else who(obs, t) + offsets[t], -1, 1).astype(np.float32)
                if planner or t == 0:
                    X.append(obs)
                    A.append(move)
                a = move if planner else np.asarray(policy(obs, t), np.float32)
                noise = args.sigma * rng.standard_normal(2) if args.robust else 0.0
                obs, _, terminated, _, _ = game.step(np.clip(a + noise, -1, 1).astype(np.float32))
                held = bool(obs[POT] or obs[HEAD])
                p = float(obs[PROGRESS])
                if held and p > best_p + 0.1:
                    best_p, best_len = p, len(X)
                if held and p >= args.goal:
                    reached_goal = True
                    best_p, best_len = p, len(X)
                if terminated or reached_goal:
                    break
            timeline.append(float(obs[PROGRESS]))
            no_gain = 0 if best_p > prev_best + 0.3 else (no_gain + 1)
            # Stop stalled tries early so one stuck start doesn't block all parallel workers
            if reached_goal or obs[PROGRESS] >= args.goal or terminated or no_gain >= 10:
                break
        if best_p < start_p + 2.0 or best_len == 0:
            X, A = [], []
        else:
            X, A = X[:best_len], A[:best_len]
    finally:
        game.close()
    obs_dim = game.observation_space.shape[0]
    x_arr = np.array(X, np.float32) if X else np.empty((0, obs_dim), np.float32)
    a_arr = np.array(A, np.float32) if A else np.empty((0, 2), np.float32)
    return x_arr, a_arr, np.array(timeline, np.float32), reached_goal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="the checkpoint the plans stay close to")
    ap.add_argument("--place", type=float, required=True, help="route distance to start at (+step per game)")
    ap.add_argument("--step", type=float, default=0.5, help="route spacing between parallel game starts")
    ap.add_argument("--dx", type=float, default=0.0)
    ap.add_argument("--goal", type=float, required=True)
    ap.add_argument("--seconds", type=float, default=60, help="game time each game may take")
    ap.add_argument("--candidates", type=int, default=32)
    ap.add_argument("--random", type=int, default=4, help="candidates that are pure random strokes")
    ap.add_argument("--spread", type=float, default=1.5, help="largest held offset added to the policy's action")
    ap.add_argument("--horizon", type=int, default=60, help="steps each candidate plays (60: 2 s)")
    ap.add_argument("--commit", type=int, default=15, help="steps of the best candidate played before planning again")
    ap.add_argument("--robust", type=int, default=0, help="noisy plays that score each of the best futures (0: off)")
    ap.add_argument("--robust-top", type=int, default=8, help="how many of the best futures get the noisy plays")
    ap.add_argument("--sigma", type=float, default=0.10, help="action noise of the noisy plays and the committed steps")
    ap.add_argument("--speed-weight", type=float, default=3.0, help="speed bonus weight (m) for finishing faster")
    ap.add_argument("--beta", type=float, default=1.0, help="chance a decision plays the planner's move (DAgger)")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--k", type=int, default=4, help="physics steps per action (auto-read from meta.json)")
    ap.add_argument("--head-rays", type=int, default=0, help="hammer-head rays (auto-detected from --policy)")
    ap.add_argument("--mouse", type=float, default=None, help="mouse scale (defaults to meta.json or 12.0)")
    ap.add_argument("--headless", action="store_true", help="run games headless")
    ap.add_argument("--out", help=".npz of the labels (observations, actions) and each game's progress timeline")
    ap.add_argument("--game-dir", default=os.environ.get("GOI_GAME_DIR"), help="install folder (or set GOI_GAME_DIR)")
    args = ap.parse_args()
    if not args.game_dir:
        ap.error("pass --game-dir or set GOI_GAME_DIR")

    runs = [None] * args.games
    goals = 0
    goal_times = []
    with ProcessPoolExecutor(args.games) as ex:
        fut_map = {ex.submit(plan_run, g, args): g for g in range(args.games)}
        for fut in as_completed(fut_map):
            g = fut_map[fut]
            res = fut.result()
            runs[g] = res
            _, _, tl, rg = res
            if len(tl) == 0:
                print(f"game {g}: placement invalid", flush=True)
                continue
            reached = np.argmax(tl >= args.goal) if (rg and (tl >= args.goal).any()) else (len(tl) - 1 if rg else None)
            goals += int(reached is not None)
            if reached is not None:
                t_s = (reached + 1) * args.commit / 30
                goal_times.append(t_s)
            print(f"game {g}: start {tl[0]:.1f}, best {tl.max():.1f}, end {tl[-1]:.1f}; goal "
                  + (f"at {goal_times[-1]:.1f} s" if reached is not None else "not reached"), flush=True)
    if args.out:
        # Prefer verified goal-reaching paths once >=2 games succeed so failing/slow dead-ends aren't distilled
        chosen = [r for r in runs if len(r[0]) > 0 and (goals < 2 or r[3])]
        if chosen:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            np.savez(args.out, obs=np.concatenate([r[0] for r in chosen]), actions=np.concatenate([r[1] for r in chosen]),
                     goals=np.array(goals), **{f"timeline{g}": r[2] for g, r in enumerate(runs)})
            avg_txt = f", avg {np.mean(goal_times):.1f}s" if goal_times else ""
            print(f"saved {sum(len(r[0]) for r in chosen)} planner labels ({goals}/{args.games} reached {args.goal:.0f}m{avg_txt}) -> {args.out}")
        else:
            print("plan.py: 0 climbing labels collected.")


if __name__ == "__main__":
    main()

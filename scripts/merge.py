"""Merge multiple level-specialist PPO checkpoints into one unified model and exported-state dataset.

For each stage ``(from_m, checkpoint)`` ordered by progress:
  1. Plays headless chained runs from the bottom (0m) AND placed probe runs across each specialist's zone so
     every level's climbing skills are captured even when an earlier specialist stops below the next level's start.
  2. Uses DAgger-style state coverage (clean deterministic runs + noisy recovery runs labeled with the teacher's
     deterministic mean action), keeping only climbing transitions up to held peaks so dead stalls are excluded.
  3. Fits a unified VecNormalize across all merged zones and distills the combined policy (policy head only,
     preserving exploration std) into ``runs/<name>/checkpoints/ppo_0_steps.zip`` plus ``merged_states.npz`` for
     immediate continued RL training.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from goi_env import OBS_FIELDS, GoiEnv
from goi_env.env import MOUSE
from levels import LEVELS, level_for
import policy as goi_policy  # noqa: F401 - register custom SB3 policy classes for PPO.load
from train import STALL_SECONDS, Player, load_norm, parse_then, vecnormalize_path, warm_start

PROGRESS, POT, HEAD = (OBS_FIELDS.index(f) for f in ("progress", "pot_contact", "head_contact"))


class _StubEnv(gym.Env):
    """Minimal Gymnasium env providing observation/action shapes without spawning a game process."""

    def __init__(self, obs_dim: int):
        super().__init__()
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, np.float32), 0.0, True, False, {}


def read_run_meta(checkpoint: str) -> dict:
    """Read k, head_rays, mouse, and stop_at saved beside a run's checkpoints, falling back cleanly."""
    meta_path = Path(checkpoint).resolve().parent.parent / "meta.json"
    meta = {"k": 4, "head_rays": 0, "mouse": MOUSE, "stop_at": None}
    if meta_path.exists():
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["k"] = int(raw.get("k", 4))
            meta["head_rays"] = int(raw.get("head_rays", 0))
            meta["mouse"] = float(raw.get("mouse", MOUSE))
            meta["stop_at"] = raw.get("stop_at")
        except (OSError, ValueError, TypeError):
            pass
    return meta


def _rollout_climb(env, obs0, pick_teacher, run_noise, rng, max_steps, stall_limit, state_step=3.5, min_target=None):
    """Roll out from `obs0`, collecting (obs, deterministic teacher mean action, zone_idx) and held progress states.

    Only transitions up to `best_t + 3` from tries that reach at least `min_target` (default `start_p + 5.0`) while
    holding a surface are returned, discarding dead stalls and failed crux attempts.
    """
    start_p = float(obs0[PROGRESS])
    best_p, best_t = start_p, -1
    last_export_bin = int(start_p // state_step)
    obs = obs0
    xs, acts, zones, exported = [], [], [], []

    for t in range(max_steps):
        zone_idx, mean_a = pick_teacher(obs, t)
        step_a = np.clip(mean_a + run_noise * rng.standard_normal(2), -1.0, 1.0) if run_noise > 0 else mean_a
        xs.append(obs.copy())
        acts.append(mean_a.astype(np.float32))
        zones.append(zone_idx)

        obs, _, terminated, truncated, _ = env.step(step_a)
        p = float(obs[PROGRESS])
        held = bool(obs[POT] or obs[HEAD])
        if held and p > best_p + 0.1:
            best_p, best_t = p, t
        if held and int(p // state_step) > last_export_bin:
            last_export_bin = int(p // state_step)
            sid = env.save_state()
            exported.append((p, env.export_state(sid)))
            env.drop_state(sid)
        if terminated or truncated or (t - max(best_t, 0) >= stall_limit):
            break

    need_p = (start_p + 5.0) if min_target is None else float(min_target)
    if best_p < need_p or best_t < 0:
        return [], [], [], []
    keep = min(len(xs), best_t + 3)
    # Keep exported states reached at or below the best climbing frontier
    exported = [(p, b) for p, b in exported if p <= best_p + 0.5]
    return xs[:keep], acts[:keep], zones[:keep], exported


def _collect_worker(job):
    """Collect bottom chained trajectories and per-zone placed climbs inside one headless game instance."""
    (seed, stages, metas, k, head_rays, mouse_out, bottom_eps, zone_tries,
     probe_bins, run_noise, games, game_dir) = job

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    players = [Player(ckpt, noise=0.0) for _, ckpt in stages]
    scales = [float(m["mouse"]) / float(mouse_out) for m in metas]

    def teacher_action(idx, obs, step):
        return np.clip(players[idx](obs, step) * scales[idx], -1.0, 1.0)

    stall_steps = int(STALL_SECONDS * 120 / k)
    env = GoiEnv(
        game_dir, k=k, stall_steps=stall_steps, stall_ends=True, snake_ends=True,
        head_rays=head_rays, mouse=mouse_out, headless=True,
    )
    xs_by_zone = [[] for _ in stages]
    acts_by_zone = [[] for _ in stages]
    exported_states = []
    max_prog = [0.0 for _ in stages]
    margin = 2.0

    def record(xs, acts, zones, exps):
        for x, a, z in zip(xs, acts, zones):
            xs_by_zone[z].append(x)
            acts_by_zone[z].append(a)
            p = float(x[PROGRESS])
            if p > max_prog[z]:
                max_prog[z] = p
        exported_states.extend(exps)

    try:
        # Phase 1: Full chained runs from the bottom (handles Stage 0 + boundary handoffs)
        for ep in range(bottom_eps):
            noise_ep = 0.0 if ep % 2 == 0 else run_noise
            obs, _ = env.reset()
            cur = [0]

            def chain_pick(o, step):
                p = float(o[PROGRESS])
                up = max(i for i, (f, _) in enumerate(stages) if p >= f)
                if step == 0:
                    cur[0] = up
                down = max(i for i, (f, _) in enumerate(stages) if p >= f - margin)
                cur[0] = min(max(cur[0], up), down)
                return cur[0], teacher_action(cur[0], o, step)

            xs, acts, zones, exps = _rollout_climb(
                env, obs, chain_pick, noise_ep, rng,
                max_steps=int(75 * 120 / k), stall_limit=int(4.0 * 120 / k), min_target=20.0,
            )
            if xs:
                ep_peak = max(float(x[PROGRESS]) for x in xs)
                # For intermediate bounded stages (e.g. a Lv3 bridge), drop Phase 1 steps if the run failed before its handoff
                filt = [
                    (x, a, z) for x, a, z in zip(xs, acts, zones)
                    if (z == 0) or (z + 1 == len(stages)) or (ep_peak >= stages[z + 1][0] - 2.0)
                ]
                if filt:
                    f_x, f_a, f_z = zip(*filt)
                    record(f_x, f_a, f_z, exps)

        # Phase 2: Placed zone probes so higher specialists contribute cleanly without dead-zone hallucinations
        top_dead_bins = 0
        for spot_idx, (zone_idx, along) in enumerate(probe_bins):
            if spot_idx % games != seed:
                continue
            is_top = zone_idx == len(stages) - 1
            if is_top and top_dead_bins >= 3 and along > max(max_prog[zone_idx], stages[zone_idx][0] + 15.0):
                continue
            zone_lo = stages[zone_idx][0]
            zone_hi = stages[zone_idx + 1][0] if zone_idx + 1 < len(stages) else float("inf")
            bin_hits = 0
            placed_tries = 0
            for t_i in range(zone_tries):
                noise_try = 0.0 if t_i == 0 else (0.5 * run_noise if t_i == 1 else run_noise)
                try:
                    obs, _ = env.reset(options={"place": float(along), "dx": 0.0})
                except ValueError:
                    continue
                if not (obs[POT] or obs[HEAD]):
                    continue
                placed_tries += 1
                sid0 = env.save_state()
                blob0 = env.export_state(sid0)
                env.drop_state(sid0)
                start_p = float(obs[PROGRESS])
                if zone_hi < float("inf"):
                    dist_to_hi = max(0.0, zone_hi - start_p)
                    step_req = max(6.0, 0.70 * dist_to_hi) if dist_to_hi <= 35.0 else 10.0
                    min_target = min(zone_hi - 1.0, start_p + step_req)
                else:
                    min_target = start_p + 6.0

                def zone_pick(o, step, zi=zone_idx):
                    return zi, teacher_action(zi, o, step)

                xs, acts, zones, exps = _rollout_climb(
                    env, obs, zone_pick, noise_try, rng,
                    max_steps=int(24 * 120 / k), stall_limit=int(3.5 * 120 / k), min_target=min_target,
                )
                if xs:
                    # Keep only steps inside [zone_lo - margin, zone_hi + margin] to avoid conflicting labels
                    filt = [(x, a, z) for x, a, z in zip(xs, acts, zones)
                            if (zone_lo - margin) <= float(x[PROGRESS]) <= (zone_hi + margin)]
                    if filt:
                        bin_hits += 1
                        f_x, f_a, f_z = zip(*filt)
                        record(f_x, f_a, f_z, [(start_p, blob0), *exps])
            if is_top and placed_tries > 0:
                top_dead_bins = 0 if bin_hits > 0 else (top_dead_bins + 1)
    finally:
        env.close()

    return (
        [np.array(z, np.float32) if z else np.empty((0, env.observation_space.shape[0]), np.float32) for z in xs_by_zone],
        [np.array(z, np.float32) if z else np.empty((0, 2), np.float32) for z in acts_by_zone],
        exported_states,
        max_prog,
    )


def _save_merged_states(states_list, out_path: Path):
    """Deduplicate exported states across 2.5m progress bins and write marathon-compatible .npz."""
    bins: dict[int, list[tuple[float, bytes]]] = {}
    for p, blob in states_list:
        b = int(p // 2.5)
        bucket = bins.setdefault(b, [])
        if len(bucket) < 2:
            bucket.append((float(p), blob))
    kept = sorted((item for bucket in bins.values() for item in bucket), key=lambda t: t[0])
    payload = {
        "exported": np.array(1),
        "progress": np.array([p for p, _ in kept], np.float32),
        "step": np.arange(len(kept), dtype=np.int64),
    }
    for i, (_, blob) in enumerate(kept):
        payload[f"s{i}"] = np.frombuffer(blob, dtype=np.uint8)
    np.savez(out_path, **payload)
    return len(kept), (kept[0][0] if kept else 0.0), (kept[-1][0] if kept else 0.0)


def _distill_student(stages, metas, x_zones, a_zones, args, out_ckpt: Path, obs_dim: int, k: int, mouse_out: float):
    """Fit balanced VecNormalize stats and distill specialist actions into one unified PPO checkpoint."""
    rng = np.random.default_rng(0)
    train_x, train_a, val_x, val_a = [], [], [], []
    for z, (xz, az) in enumerate(zip(x_zones, a_zones)):
        if len(xz) < 10:
            train_x.append(np.empty((0, obs_dim), np.float32))
            train_a.append(np.empty((0, 2), np.float32))
            val_x.append(np.empty((0, obs_dim), np.float32))
            val_a.append(np.empty((0, 2), np.float32))
            continue
        perm = rng.permutation(len(xz))
        if len(perm) > 30_000:
            perm = perm[:30_000]
        n_val = max(1, len(perm) // 10)
        vi, ti = perm[:n_val], perm[n_val:]
        train_x.append(xz[ti])
        train_a.append(az[ti])
        val_x.append(xz[vi])
        val_a.append(az[vi])

    active_lens = [len(tx) for tx in train_x if len(tx) > 0]
    if not active_lens:
        raise RuntimeError("No climbing trajectories were collected from any selected specialist.")

    # Build zone-balanced observation pool to compute unified VecNormalize statistics
    bal_cap = min(max(active_lens), max(4000, 3 * min(active_lens)))
    bal_obs = []
    for tx in train_x:
        if len(tx) == 0:
            continue
        idx = rng.choice(len(tx), size=bal_cap, replace=len(tx) < bal_cap)
        bal_obs.append(tx[idx])
    x_for_norm = np.concatenate(bal_obs, axis=0)

    stub = DummyVecEnv([lambda: _StubEnv(obs_dim)])
    base_ckpt = stages[0][1]
    norm = load_norm(base_ckpt, stub)
    norm.obs_rms.mean = x_for_norm.mean(axis=0).astype(np.float64)
    norm.obs_rms.var = np.maximum(x_for_norm.var(axis=0), 1e-4).astype(np.float64)
    # Keep count high so post-merge RL doesn't violently shift normalization during the first 100k steps
    norm.obs_rms.count = float(max(500_000, len(x_for_norm)))

    base_model = PPO.load(base_ckpt, device="cpu")
    if args.net == "big":
        policy_cls = goi_policy.BigPolicy
        policy_kwargs = {"width": 512, "blocks": 2}
    else:
        policy_cls = type(base_model.policy)
        policy_kwargs = dict(base_model.policy_kwargs)
    student = PPO(
        policy_cls, norm, learning_rate=1.5e-4, target_kl=0.015, gamma=norm.gamma,
        use_sde=bool(base_model.use_sde), policy_kwargs=policy_kwargs, device=args.device,
    )
    warm_start(student, base_ckpt)
    if hasattr(student.policy, "log_std"):
        with torch.no_grad():
            student.policy.log_std.clamp_(min=float(np.log(0.15)))

    norm_tx = [torch.as_tensor(norm.normalize_obs(tx), device=args.device) if len(tx) else None for tx in train_x]
    t_ta = [torch.as_tensor(ta, device=args.device) if len(ta) else None for ta in train_a]
    norm_vx = [torch.as_tensor(norm.normalize_obs(vx), device=args.device) if len(vx) else None for vx in val_x]
    t_va = [torch.as_tensor(va, device=args.device) if len(va) else None for va in val_a]

    policy = student.policy
    policy.set_training_mode(True)
    actor_params = [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters()]
    opt = torch.optim.Adam(actor_params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.1)
    mean_fn = lambda x: policy.get_distribution(x).distribution.mean

    def eval_mse(vx_list, va_list):
        policy.set_training_mode(False)
        out = []
        with torch.no_grad():
            for vx, va in zip(vx_list, va_list):
                if vx is None:
                    out.append(None)
                else:
                    out.append(float(((mean_fn(vx) - va) ** 2).mean().item()))
        policy.set_training_mode(True)
        return out

    before_mse = eval_mse(norm_vx, t_va)
    best_score = float("inf")
    best_state = {k: v.detach().clone() for k, v in policy.state_dict().items()}

    for epoch in range(args.epochs):
        ep_x, ep_a = [], []
        for tx, ta in zip(norm_tx, t_ta):
            if tx is None:
                continue
            if len(tx) < bal_cap:
                idx = torch.randint(0, len(tx), (bal_cap,), device=args.device)
            else:
                idx = torch.randperm(len(tx), device=args.device)[:bal_cap]
            ep_x.append(tx[idx])
            ep_a.append(ta[idx])
        all_x = torch.cat(ep_x, dim=0)
        all_a = torch.cat(ep_a, dim=0)
        perm = torch.randperm(len(all_x), device=args.device)
        for batch in perm.split(128):
            loss = ((mean_fn(all_x[batch]) - all_a[batch]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
        sched.step()
        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            cur_vals = [v for v in eval_mse(norm_vx, t_va) if v is not None]
            cur_mean = float(np.mean(cur_vals)) if cur_vals else float("inf")
            if cur_mean < best_score:
                best_score = cur_mean
                best_state = {k: v.detach().clone() for k, v in policy.state_dict().items()}

    policy.load_state_dict(best_state)
    after_mse = eval_mse(norm_vx, t_va)
    policy.set_training_mode(False)

    os.makedirs(out_ckpt.parent, exist_ok=True)
    student.save(str(out_ckpt))
    norm.save(vecnormalize_path(str(out_ckpt)))
    stub.close()
    return before_mse, after_mse


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="Stage 0 checkpoint (from 0m)")
    ap.add_argument("--then", nargs="+", required=True, metavar="FROM:CHECKPOINT",
                    help="Higher-level specialist checkpoints sorted by handoff progress")
    ap.add_argument("--name", required=True, help="Output run name under runs/<name>/")
    ap.add_argument("--game-dir", default=os.environ.get("GOI_GAME_DIR"), help="Install folder (or set GOI_GAME_DIR)")
    ap.add_argument("--games", type=int, default=5, help="Parallel headless games for data collection")
    ap.add_argument("--episodes", type=int, default=10, help="Bottom chained episodes across all games")
    ap.add_argument("--zone-tries", type=int, default=3, help="Probe tries per placed route bin")
    ap.add_argument("--epochs", type=int, default=120, help="Distillation epochs")
    ap.add_argument("--lr", type=float, default=8e-4, help="Distillation Adam learning rate")
    ap.add_argument("--noise", type=float, default=0.15, help="DAgger exploration noise during collection")
    ap.add_argument("--net", choices=("auto", "small", "big"), default="auto", help="Merged student network size")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--mouse", type=float, default=None, help="Override student mouse scale (defaults to Stage 0)")
    ap.add_argument("--stop-at", type=float, default=None, help="Target progress to save in meta.json")
    ap.add_argument("--max-progress", type=float, default=None, help="Upper route progress limit for top-stage placed probes")
    args = ap.parse_args()
    if not args.game_dir:
        ap.error("pass --game-dir or set GOI_GAME_DIR")

    stages = [(0.0, args.base)] + sorted([(t[0], t[1]) for t in parse_then(args.then)], key=lambda t: t[0])
    metas = [read_run_meta(ckpt) for _, ckpt in stages]
    ks = {m["k"] for m in metas}
    if len(ks) > 1:
        raise ValueError(f"Checkpoints use mismatched k values: {ks}")
    k = next(iter(ks))
    mouse_out = float(args.mouse if args.mouse is not None else metas[0]["mouse"])

    # Determine required obs width (head_rays) across all chosen models
    inputs = [PPO.load(ckpt, device="cpu").observation_space.shape[0] for _, ckpt in stages]
    obs_dim = max(inputs)
    head_rays = max(0, obs_dim - 113)

    # Plan placed probe bins across every specialist's assigned range
    probe_bins = []
    for idx, (lo, _) in enumerate(stages):
        if idx + 1 < len(stages):
            hi = stages[idx + 1][0]
            step = 7.0 if idx == 0 else 3.5
            start_a = max(18.0, lo) if idx == 0 else max(4.0, lo - 4.0)
        else:
            last_stop = metas[idx]["stop_at"]
            hi = float(last_stop) if last_stop is not None else lo + 70.0
            if args.max_progress is not None:
                hi = min(hi, float(args.max_progress))
            step = 3.5
            start_a = max(4.0, lo - 4.0)
        for along in np.arange(start_a, max(start_a + step, hi), step):
            probe_bins.append((idx, float(along)))

    print(f"\n  Merging {len(stages)} specialist(s) into runs\\{args.name} "
          f"(obs={obs_dim}, head_rays={head_rays}, mouse={mouse_out}):")
    for idx, (lo, ckpt) in enumerate(stages):
        if idx + 1 < len(stages):
            hi_txt = f"{stages[idx + 1][0]:.0f}m"
        elif args.max_progress is not None:
            hi_txt = f"{args.max_progress:.0f}m"
        elif metas[idx]["stop_at"]:
            hi_txt = f"{metas[idx]['stop_at']:.0f}m"
        else:
            hi_txt = "frontier"
        print(f"    Stage {idx}: [{lo:.0f}m -> {hi_txt}]  {ckpt}")
    print(f"\n  Collecting teacher climbs across {args.games} headless game(s)...", flush=True)

    per_game_eps = [args.episodes // args.games + (i < args.episodes % args.games) for i in range(args.games)]
    jobs = [
        (seed, stages, metas, k, head_rays, mouse_out, per_game_eps[seed], args.zone_tries,
         probe_bins, args.noise, args.games, args.game_dir)
        for seed in range(args.games)
    ]

    x_zones = [[] for _ in stages]
    a_zones = [[] for _ in stages]
    exported_states = []
    max_prog = [0.0 for _ in stages]

    with ProcessPoolExecutor(args.games) as ex:
        for res_x, res_a, res_states, res_max in ex.map(_collect_worker, jobs):
            for z in range(len(stages)):
                if len(res_x[z]):
                    x_zones[z].append(res_x[z])
                    a_zones[z].append(res_a[z])
                max_prog[z] = max(max_prog[z], res_max[z])
            exported_states.extend(res_states)

    x_merged = [np.concatenate(xs, axis=0) if xs else np.empty((0, obs_dim), np.float32) for xs in x_zones]
    a_merged = [np.concatenate(as_, axis=0) if as_ else np.empty((0, 2), np.float32) for as_ in a_zones]

    print("\n  Collected teacher data:")
    for idx, (xm, mp) in enumerate(zip(x_merged, max_prog)):
        lvl, lname = level_for(mp)
        print(f"    Stage {idx}: {len(xm):6d} samples  (peak reached: {mp:.1f}m Lv{lvl} {lname})")

    run_dir = Path("runs") / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = run_dir / "checkpoints" / "ppo_0_steps.zip"
    states_path = run_dir / "merged_states.npz"

    before_mse, after_mse = _distill_student(stages, metas, x_merged, a_merged, args, out_ckpt, obs_dim, k, mouse_out)
    n_states, lo_s, hi_s = _save_merged_states(exported_states, states_path)

    stop_at = args.stop_at
    if stop_at is None:
        stops = [m["stop_at"] for m in metas if m["stop_at"] is not None]
        if stops:
            stop_at = float(max(stops))
    meta_out = {
        "k": k, "head_rays": head_rays, "mouse": mouse_out, "stop_at": stop_at,
        "demos": str(states_path).replace("\\", "/"),
        "merged_from": [{"from": lo, "checkpoint": ckpt} for lo, ckpt in stages],
    }
    (run_dir / "meta.json").write_text(json.dumps(meta_out), encoding="utf-8")

    print(f"\n  Distillation held-out MSE ({args.epochs} epochs):")
    for idx, (b, a) in enumerate(zip(before_mse, after_mse)):
        if b is None:
            print(f"    Stage {idx}: no validation samples")
        else:
            print(f"    Stage {idx}: {b:.4f} -> {a:.4f}")
    print(f"\n  Saved unified checkpoint : {out_ckpt}")
    print(f"  Saved {n_states} zone states : {states_path}  ({lo_s:.1f}m -> {hi_s:.1f}m)")


if __name__ == "__main__":
    main()

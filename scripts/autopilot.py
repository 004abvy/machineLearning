"""Autonomous self-healing PPO trainer for Getting Over It.

Runs continuous climbing training with ``--auto-adapt`` (automatic LR backoff on KL limits and gentle boost on
low-KL plateaus) while monitoring ``live_status.json``. Whenever progress stalls or a level bottleneck stays below
``--min-pass``, Auto-Pilot:
  1. Stops the main run cleanly and spawns a focused warm-start bridge specialist on the bottleneck stretch
     (with bold initial std, rewinds, frontier sampling, and trap retries).
  2. If the RL bridge still cannot solve the bottleneck within ``--bridge-steps``, launches Go-Explore
     (``explore.py --policy``) from just below the stuck point to find winning paths and trains a curriculum
     bridge over those demonstrations.
  3. Merges the main model and the solved bridge specialist back into ONE unified brain (``merge.py``) and
     automatically resumes full climbing training without losing previously mastered levels.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from levels import LEVELS, LEVEL_PAR_S, level_for
from train import vecnormalize_path

ROOT = Path(__file__).resolve().parent.parent


def _ckpt_steps(path: Path) -> int:
    m = re.search(r"ppo_(\d+)_steps\.zip$", path.name)
    return int(m.group(1)) if m else 0


def _newest_ckpt(run_dir: Path) -> Path | None:
    cdir = run_dir / "checkpoints"
    if not cdir.exists():
        return None
    zips = list(cdir.glob("*.zip"))
    return max(zips, key=lambda p: (_ckpt_steps(p), p.stat().st_mtime)) if zips else None


def _read_status(run_dir: Path) -> dict:
    p = run_dir / "live_status.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _read_meta(run_dir: Path) -> dict:
    p = run_dir / "meta.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _copy_ckpt_pair(src_zip: Path, dst_zip: Path) -> None:
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_zip, dst_zip)
    src_pkl = Path(vecnormalize_path(str(src_zip)))
    dst_pkl = Path(vecnormalize_path(str(dst_zip)))
    if src_pkl.exists():
        shutil.copy2(src_pkl, dst_pkl)


def _stop_child(proc: subprocess.Popen, run_dir: Path, timeout: float = 90.0) -> None:
    if proc.poll() is not None:
        return
    flag = run_dir / "stop.flag"
    try:
        flag.write_text("stop", encoding="utf-8")
    except OSError:
        pass
    deadline = time.monotonic() + timeout
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.5)
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    try:
        flag.unlink(missing_ok=True)
    except OSError:
        pass


def _launch_train(cmd: list[str], run_dir: Path, headless: bool) -> subprocess.Popen:
    for name in ("live_status.json", "stop.flag"):
        try:
            (run_dir / name).unlink(missing_ok=True)
        except OSError:
            pass
    env = os.environ.copy()
    if headless:
        env["GOI_HEADLESS"] = "1"
    else:
        env.pop("GOI_HEADLESS", None)
    print("\n" + "-" * 68)
    print("  [Auto-Pilot] Running:", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    print("-" * 68, flush=True)
    return subprocess.Popen(cmd, cwd=ROOT, env=env)


def _effective_level_stats(status: dict) -> dict:
    """Prefer real bottom non-rewind level_stats when >=10 real attempts exist, matching evaluate.py."""
    base = dict(status.get("level_stats") or {})
    for k_str, st in (status.get("real_level_stats") or {}).items():
        if int(st.get("attempts", 0)) >= 10:
            base[k_str] = st
    return base


def _all_levels_mastered(status: dict, target_level: int, min_pass: float, min_att: int = 10,
                         speed_target: bool = False) -> bool:
    """True once EVERY level 1..target_level has >= min_att attempts, >= 75% clears, and MEAN pct >= min_pass."""
    lvl_stats = _effective_level_stats(status)
    pcts = []
    for lvl in range(1, target_level + 1):
        st = lvl_stats.get(str(lvl)) or {}
        pct = float(st.get("pct") or 0.0)
        if int(st.get("attempts", 0)) < min_att or pct < min(75.0, float(min_pass)):
            return False
        if speed_target:
            avg_s = st.get("avg_s")
            if avg_s is None or float(avg_s) > LEVEL_PAR_S[lvl - 1]:
                return False
        pcts.append(pct)
    return bool(pcts) and (sum(pcts) / len(pcts)) >= float(min_pass)


def _real_ceiling(status: dict, fallback: float = 0.0) -> float:
    """Highest route progress genuinely reached (bottom_record + cleared levels), ignoring random placed flukes."""
    b_rec = float(status.get("bottom_record") or 0.0)
    cleared_hi = 0.0
    for k_str, st in _effective_level_stats(status).items():
        if int(st.get("clears", 0)) > 0:
            lvl = int(k_str)
            if 1 <= lvl <= len(LEVELS):
                cleared_hi = max(cleared_hi, float(LEVELS[lvl - 1][1]))
    return max(b_rec, cleared_hi, float(fallback))


def _find_bottleneck(status: dict, min_pass: float, target_level: int, level_gate: float = 85.0,
                     push_forward: bool = False, speed_target: bool = False) -> tuple[int, float, float] | None:
    """Return (level_idx, frontier_m, cur_pct): keep earlier levels' MEAN >= level_gate before pushing blocked levels."""
    lvl_stats = _effective_level_stats(status)
    frontier = float(status.get("bottom_record") or status.get("record") or 0.0)
    if push_forward:
        for lvl in range(1, target_level + 1):
            st = lvl_stats.get(str(lvl)) or {}
            att = int(st.get("attempts", 0))
            clears = int(st.get("clears", 0))
            pct = float(st.get("pct") or 0.0)
            if (att >= 5 and pct < min_pass) or (att > 0 and clears == 0):
                lo, hi, _ = LEVELS[lvl - 1]
                return lvl, max(lo, min(hi - 4.0, frontier if frontier >= lo else lo + 10.0)), pct
        if frontier > 0.0:
            lvl, _ = level_for(frontier)
            lvl = min(lvl, target_level)
            st = lvl_stats.get(str(lvl)) or {}
            return lvl, frontier, float(st.get("pct") or 0.0)
        return None
    gate = min(float(level_gate), float(min_pass))
    floor = min(75.0, gate)
    attempted = {}
    for k_str, st in lvl_stats.items():
        lvl = int(k_str)
        if lvl > target_level:
            continue
        att = int(st.get("attempts", 0))
        pct = st.get("pct")
        if att >= 10 and pct is not None:
            attempted[lvl] = float(pct)

    frontier = float(status.get("bottom_record") or status.get("record") or 0.0)
    chosen = []
    running = []
    for lvl in sorted(attempted):
        p = attempted[lvl]
        if p < floor:
            # Before tackling a blocked level, ensure earlier levels' running mean already meets `gate`
            if running and (sum(rp for _, rp in running) / len(running)) < gate:
                chosen = [min(running, key=lambda t: (t[1], t[0]))]
            else:
                chosen = [(lvl, p)]
            break
        running.append((lvl, p))
    else:
        if running and (sum(rp for _, rp in running) / len(running)) < gate:
            chosen = [min(running, key=lambda t: (t[1], t[0]))]
        else:
            chosen = sorted(((lvl, p) for lvl, p in attempted.items() if p < min_pass), key=lambda t: (t[1], t[0]))
    if chosen:
        lvl, cur_pct = chosen[0]
        lo, hi, _ = LEVELS[lvl - 1]
        return lvl, max(lo, min(hi - 4.0, frontier if frontier >= lo else lo + 10.0)), cur_pct
    if speed_target and attempted:
        slow = []
        for lvl, p in attempted.items():
            avg_s = (lvl_stats.get(str(lvl)) or {}).get("avg_s")
            if avg_s is not None and float(avg_s) > LEVEL_PAR_S[lvl - 1]:
                slow.append((float(avg_s) - LEVEL_PAR_S[lvl - 1], lvl, p))
        if slow:
            _, lvl, cur_pct = max(slow)
            lo, hi, _ = LEVELS[lvl - 1]
            return lvl, max(lo, min(hi - 4.0, frontier if frontier >= lo else lo + 10.0)), cur_pct
    if frontier > 0.0:
        lvl, _ = level_for(frontier)
        if lvl <= target_level:
            st = lvl_stats.get(str(lvl)) or {}
            return lvl, frontier, float(st.get("pct") or 0.0)
    return None


def _base_train_cmd(args, run_name: str, steps: int, head_rays: int, mouse: float) -> list[str]:
    cmd = [
        sys.executable, "scripts/train.py",
        "--name", run_name,
        "--envs", str(args.envs),
        "--steps", str(steps),
        "--game-dir", args.game_dir,
        "--save-every", "50000",
        "--net", args.net,
        "--device", args.device,
        "--auto-adapt",
    ]
    if args.envs > 1:
        cmd += ["--collector", "async"]
    if args.net == "small":
        cmd.append("--bounded-mean")
    if head_rays:
        cmd += ["--head-rays", str(head_rays)]
    spd = float(getattr(args, "speed_bonus", 0.0))
    acost = "0.0" if spd >= 0.5 else "0.003"
    cmd += ["--speed-bonus", str(spd if spd > 0.0 else 0.25), "--action-cost", acost]
    if spd >= 0.5:
        cmd += ["--air-penalty", "0.004"]
    if mouse != 12.0:
        cmd += ["--mouse", str(mouse)]
    if args.watch_one and not args.headless:
        cmd.append("--watch-one")
    return cmd


def _plan_and_regress(args, round_idx: int, master_ckpt: Path, bridge_dir: Path,
                      lvl: int, start_m: float, goal_m: float, frontier: float, mouse: float,
                      step_m: float = 0.5, horizon: int = 45, speed_weight: float = 3.0,
                      sigma: float = 0.14, candidates: int = 20, random_c: int = 5,
                      commit: int = 15) -> Path | None:
    """Simulate thousands of physics futures (plan.py) and regress fast, consistent moves into a warm-start brain."""
    plan_npz = ROOT / "runs" / args.name / f"plan_r{round_idx}.npz"
    planned_ckpt = bridge_dir / "planned" / "ppo_0_steps.zip"
    games = min(args.envs, 4)
    max_dec = int(15 * 30 / commit)
    print(f"\n  [Auto-Pilot] Round {round_idx} FUTURE PLANNER (horizon={horizon}, commit={commit}, speed_w={speed_weight:.1f}): "
          f"searching ~{games * (candidates + 4 * 1) * max_dec:,} rollouts ({start_m:.0f}m -> {goal_m:.0f}m)...",
          flush=True)
    plan_cmd = [
        sys.executable, "scripts/plan.py",
        "--policy", str(master_ckpt),
        "--place", str(start_m),
        "--step", str(step_m),
        "--goal", str(goal_m),
        "--seconds", "15",
        "--candidates", str(candidates),
        "--random", str(random_c),
        "--horizon", str(horizon),
        "--commit", str(commit),
        "--robust", "1",
        "--robust-top", "4",
        "--sigma", str(sigma),
        "--speed-weight", str(speed_weight),
        "--beta", "0.90",
        "--spread", "1.5",
        "--games", str(games),
        "--mouse", str(mouse),
        "--headless",
        "--out", str(plan_npz),
        "--game-dir", args.game_dir,
    ]
    subprocess.run(plan_cmd, cwd=ROOT)
    if not plan_npz.exists():
        return None
    import numpy as np
    z = np.load(plan_npz)
    goals = int(z["goals"]) if "goals" in z else 0
    max_tl = max((float(z[k].max()) for k in z.files if k.startswith("timeline") and len(z[k])), default=0.0)
    if len(z["obs"]) < 20 or (goals == 0 and max_tl < frontier + 3.0):
        print(f"  [Auto-Pilot] Planner best={max_tl:.1f}m (goals={goals}); continuing straight with RL/Go-Explore bridge.",
              flush=True)
        return None
    print(f"  [Auto-Pilot] Regressing policy onto {len(z['obs'])} best-future labels (best={max_tl:.1f}m, goals={goals})...",
          flush=True)
    distill_cmd = [
        sys.executable, "scripts/distill.py",
        str(master_ckpt), str(plan_npz),
        "--out", str(planned_ckpt),
        "--epochs", "50",
        "--lr", "5e-4",
        "--min-std", "0.25",
    ]
    res = subprocess.run(distill_cmd, cwd=ROOT)
    return planned_ckpt if (res.returncode == 0 and planned_ckpt.exists()) else None


def _run_bridge(args, round_idx: int, master_ckpt: Path, lvl: int, frontier: float, cur_pct: float,
                head_rays: int, mouse: float) -> Path | None:
    """Focus-train a warm-started bridge/polish specialist (with future planner regression & Go-Explore fallback)."""
    lo, hi, lname = LEVELS[lvl - 1]
    polish = cur_pct >= 50.0
    spd_mode = float(getattr(args, "speed_bonus", 0.0)) >= 0.5
    w_lo = max(0.0, lo - 10.0)
    # Keep window tight above hi so --frontier stays inside the target level instead of piling past hi
    w_hi = min(864.0, hi + 2.0)
    if polish and spd_mode:
        p_lo = max(0.0, lo - 2.0) if lvl > 1 else 0.0
        p_hi = min(hi - 4.0, lo + 6.0) if lvl > 1 else 4.0
        b_stop = min(864.0, hi + 2.0)
    else:
        p_lo = max(4.0, min(frontier - 14.0, lo + 4.0)) if lvl > 1 else None
        p_hi = min(hi - 4.0, max((p_lo or 0.0) + 12.0, frontier + 6.0)) if p_lo is not None else None
        b_stop = min(864.0, hi + 8.0)
    bridge_name = f"{args.name}_bridge_r{round_idx}"
    bridge_dir = ROOT / "runs" / bridge_name
    if bridge_dir.exists():
        shutil.rmtree(bridge_dir, ignore_errors=True)

    warm_from = master_ckpt
    init_std = "0.28" if polish else "0.85"
    if args.use_planner:
        games = min(args.envs, 4)
        if polish:
            plan_lo = max(4.0, lo + 2.0) if lvl > 1 else 2.0
            plan_hi = max(plan_lo + 4.0, min(hi - 4.0, lo + 0.65 * (hi - lo)))
            plan_step = round((plan_hi - plan_lo) / max(1, games - 1), 2)
            spd_mode = float(getattr(args, "speed_bonus", 0.0)) >= 0.5
            planned = _plan_and_regress(args, round_idx, master_ckpt, bridge_dir, lvl,
                                        plan_lo, min(864.0, hi + 4.0), frontier, mouse,
                                        step_m=plan_step, horizon=45,
                                        speed_weight=12.0 if spd_mode else 6.0,
                                        sigma=0.18 if spd_mode else 0.10,
                                        candidates=30 if spd_mode else 20,
                                        random_c=10 if spd_mode else 5,
                                        commit=10 if spd_mode else 15)
            if planned is not None:
                warm_from = planned
                init_std = "0.25"
        else:
            plan_lo = max(lo + 4.0, min(hi - 8.0, frontier - 8.0)) if lvl > 1 else max(4.0, min(hi - 8.0, frontier - 8.0))
            plan_hi = min(hi - 4.0, max(plan_lo + 3.0, frontier + 2.0))
            plan_step = round((plan_hi - plan_lo) / max(1, games - 1), 2)
            planned = _plan_and_regress(args, round_idx, master_ckpt, bridge_dir, lvl,
                                        plan_lo, min(864.0, hi + 6.0), frontier, mouse,
                                        step_m=plan_step, horizon=80, speed_weight=3.0, sigma=0.14)
            if planned is not None:
                warm_from = planned
                init_std = "0.45"

    mode_lbl = "POLISH" if polish else "BRIDGE"
    print(f"\n  [Auto-Pilot] Round {round_idx} {mode_lbl} on Lv{lvl} {lname} ({lo:.0f}->{hi:.0f}m, now={cur_pct:.0f}%, goal={args.min_pass:.0f}%)",
          flush=True)
    saved_share = "0.15" if (polish and spd_mode) else ("0.25" if lvl == 1 else ("0.80" if polish else "0.85"))
    frontier_bins = "0" if polish else "12"
    cmd = _base_train_cmd(args, bridge_name, args.bridge_steps, head_rays, mouse)
    cmd += [
        "--warm-start", str(warm_from),
        "--init-std", init_std,
        "--min-std", "0.08" if polish else "0.15",
        "--lr", "6e-5" if polish else "1.5e-4",
        "--lr-end", "2e-5" if polish else "5e-5",
        "--ent-coef", "0.0015" if polish else "0.005",
        "--saved-starts", saved_share,
        "--frontier", frontier_bins,
        "--window", str(w_lo), str(w_hi),
        "--stop-at", str(b_stop),
        "--rewinds", "0.3" if polish else "0.5",
        "--traps", "0.10" if polish else "0.15",
    ]
    if polish:
        if float(getattr(args, "speed_bonus", 0.0)) >= 0.5:
            cmd += ["--speed-bonus", "1.5", "--action-cost", "0.0", "--stall-seconds", "6.0"]
        else:
            cmd += ["--speed-bonus", "0.40", "--action-cost", "0.005", "--stall-seconds", "8.0"]
    else:
        cmd += ["--recovery", "0.25", "--regress", "0.25"]
    if p_lo is not None and p_hi is not None:
        cmd += ["--place", str(p_lo), str(p_hi)]

    solved = False
    proc = _launch_train(cmd, bridge_dir, args.headless)
    try:
        while proc.poll() is None:
            time.sleep(5)
            st = _read_status(bridge_dir)
            if not st:
                continue
            l_st = (st.get("level_stats") or {}).get(str(lvl), {})
            att = int(l_st.get("attempts", 0))
            clears = int(l_st.get("clears", 0))
            pct = float(l_st.get("pct") or 0.0)
            if att >= 25 and pct >= args.min_pass:
                print(f"\n  [Auto-Pilot] {mode_lbl} MASTERED Lv{lvl} {lname}: {clears}/{att} ({pct:.0f}%)!", flush=True)
                solved = True
                _stop_child(proc, bridge_dir)
                break
            b_steps = int(st.get("steps", 0))
            b_rec = float(st.get("record") or 0.0)
            if not polish and b_steps >= 450_000 and clears == 0 and b_rec < hi:
                print(f"\n  [Auto-Pilot] BRIDGE stuck at 0 clears after {b_steps:,} steps (record={b_rec:.1f}m < {hi:.0f}m) -> switching early to all-env Go-Explore!",
                      flush=True)
                _stop_child(proc, bridge_dir)
                break
    except KeyboardInterrupt:
        _stop_child(proc, bridge_dir)
        raise

    bridge_ckpt = _newest_ckpt(bridge_dir)
    if solved or bridge_ckpt is None:
        return bridge_ckpt

    # Keep partial improvement if meaningful; skip Go-Explore rescue during POLISH (level already >=50%)
    st = _read_status(bridge_dir)
    l_st = (st.get("level_stats") or {}).get(str(lvl), {})
    end_clears = int(l_st.get("clears", 0))
    end_pct = float(l_st.get("pct") or 0.0)
    improved = (end_pct >= cur_pct + 2.0) if polish else (end_clears >= 5 and end_pct >= max(20.0, cur_pct + 10.0))
    if end_clears >= 5 and improved:
        print(f"\n  [Auto-Pilot] {mode_lbl} improved Lv{lvl} to {end_pct:.0f}% ({end_clears} clears); merging gain.", flush=True)
        return bridge_ckpt
    if polish:
        print(f"\n  [Auto-Pilot] POLISH ended at {end_pct:.0f}% (master was {cur_pct:.0f}%); keeping master.", flush=True)
        return None

    print(f"\n  [Auto-Pilot] Bridge stayed at {l_st.get('clears', 0)} clears -> enforcing all {args.envs} envs on Go-Explore rescue!", flush=True)
    rescue_npz = ROOT / "runs" / args.name / f"rescue_r{round_idx}.npz"
    exp_start = max(4.0, lo + 4.0, min(hi - 8.0, frontier - 10.0)) if lvl > 1 else 4.0
    exp_goal = min(864.0, hi + 5.0, max(frontier + 14.0, exp_start + 18.0))
    for exp_noise in ("1.0", "1.6", None):
        exp_cmd = [
            sys.executable, "scripts/explore.py",
            "--game-dir", args.game_dir,
            "--start", str(exp_start),
            "--goal", f"{exp_goal:.1f}",
            "--games", str(args.envs),
            "--steps", "120000",
            "--demos", "4",
            "--mouse", str(mouse),
            "--head-rays", str(head_rays),
            "--save-best",
            "--out", str(rescue_npz),
            "--headless",
        ]
        if exp_noise is not None:
            exp_cmd += ["--policy", f"{bridge_ckpt}@{exp_noise}"]
        else:
            exp_cmd += ["--segment", "150"]
        subprocess.run(exp_cmd, cwd=ROOT)
        if rescue_npz.exists():
            import numpy as np
            if len(np.load(rescue_npz)["reached"]) > 0:
                break
    if not rescue_npz.exists():
        return bridge_ckpt

    import numpy as np
    if len(np.load(rescue_npz)["reached"]) == 0:
        print("  [Auto-Pilot] Go-Explore found 0 paths; keeping best RL bridge checkpoint.", flush=True)
        return bridge_ckpt

    # Resume bridge with ALL envs focused on curriculum backward learning over Go-Explore winning paths
    rescue_cmd = _base_train_cmd(args, bridge_name, 900_000, head_rays, mouse)
    rescue_cmd += [
        "--resume", str(bridge_ckpt),
        "--init-std", "0.55",
        "--min-std", "0.15",
        "--ent-coef", "0.003",
        "--demos", str(rescue_npz),
        "--demo-window", str(w_lo), str(w_hi),
        "--demo-curriculum",
        "--demo-share", "0.80",
        "--saved-starts", "0.15",
        "--window", str(w_lo), str(w_hi),
        "--stop-at", str(b_stop),
        "--rewinds", "0.4",
    ]
    proc2 = _launch_train(rescue_cmd, bridge_dir, args.headless)
    try:
        while proc2.poll() is None:
            time.sleep(5)
            st2 = _read_status(bridge_dir)
            l2 = (st2.get("level_stats") or {}).get(str(lvl), {})
            if int(l2.get("attempts", 0)) >= 25 and float(l2.get("pct") or 0.0) >= args.min_pass:
                print(f"\n  [Auto-Pilot] Go-Explore bridge MASTERED Lv{lvl}!", flush=True)
                _stop_child(proc2, bridge_dir)
                break
    except KeyboardInterrupt:
        _stop_child(proc2, bridge_dir)
        raise

    return _newest_ckpt(bridge_dir) or bridge_ckpt


def _archive_and_promote(run_dir: Path, round_idx: int, src_ckpt: Path, states_file: Path | None = None) -> Path:
    """Archive previous round's checkpoints and promote `src_ckpt` to clean ppo_0_steps.zip for next round."""
    cdir = run_dir / "checkpoints"
    if cdir.exists() and any(cdir.iterdir()):
        arch = run_dir / f"archive_r{round_idx}"
        arch.mkdir(parents=True, exist_ok=True)
        for item in cdir.iterdir():
            shutil.move(str(item), str(arch / item.name))
    promoted = cdir / "ppo_0_steps.zip"
    _copy_ckpt_pair(src_ckpt, promoted)
    if states_file is not None and states_file.exists():
        shutil.copy2(states_file, run_dir / "merged_states.npz")
    return promoted


def _merge_bridge_into_master(args, round_idx: int, master_ckpt: Path, bridge_ckpt: Path,
                              lvl: int, prev_real_hi: float) -> Path:
    """Distill master + bridge (+ upper master slice if any) back into runs/<name>/."""
    lo, hi, _ = LEVELS[lvl - 1]
    run_dir = ROOT / "runs" / args.name
    handoff_hi = min(860.0, hi + 4.0)

    if lvl == 1:
        if prev_real_hi < hi + 10.0:
            return _archive_and_promote(run_dir, round_idx, bridge_ckpt)
        # Preserve Lv2+ from master while using polished Lv1 bridge at the bottom
        base_for_merge, then_specs = bridge_ckpt, [f"{handoff_hi:.0f}:{master_ckpt}"]
    else:
        base_for_merge = master_ckpt
        handoff_lo = max(15.0, min(lo + 6.0, max(lo - 10.0, 20.0)))
        then_specs = [f"{handoff_lo:.0f}:{bridge_ckpt}"]
        if prev_real_hi > handoff_hi + 8.0:
            then_specs.append(f"{handoff_hi:.0f}:{master_ckpt}")

    merge_name = f"{args.name}_merge_r{round_idx}"
    merge_dir = ROOT / "runs" / merge_name
    if merge_dir.exists():
        shutil.rmtree(merge_dir, ignore_errors=True)

    probe_ceiling = min(float(args.stop_at), max(prev_real_hi, handoff_hi) + 15.0)
    merge_cmd = [
        sys.executable, "scripts/merge.py", str(base_for_merge),
        "--then", *then_specs,
        "--name", merge_name,
        "--games", str(args.games_merge),
        "--epochs", "120",
        "--noise", "0.15",
        "--max-progress", f"{probe_ceiling:.1f}",
        "--mouse", str(args.mouse),
        "--stop-at", str(args.stop_at),
        "--game-dir", args.game_dir,
    ]
    env = os.environ.copy()
    env["GOI_HEADLESS"] = "1"
    print(f"\n  [Auto-Pilot] Merging bridge Lv{lvl} back into unified brain...", flush=True)
    res = subprocess.run(merge_cmd, cwd=ROOT, env=env)
    merged_ckpt = _newest_ckpt(merge_dir)
    if res.returncode != 0 or merged_ckpt is None:
        print("  [Auto-Pilot] Merge step failed; keeping previous master checkpoint.", flush=True)
        return master_ckpt

    promoted = _archive_and_promote(run_dir, round_idx, merged_ckpt, merge_dir / "merged_states.npz")
    shutil.rmtree(merge_dir, ignore_errors=True)
    return promoted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="Starting checkpoint .zip (optional: resume existing runs/<name> if omitted)")
    ap.add_argument("--name", required=True, help="Master run name under runs/<name>/")
    ap.add_argument("--game-dir", default=os.environ.get("GOI_GAME_DIR"), help="Install folder")
    ap.add_argument("--envs", type=int, default=8, help="Parallel game instances")
    ap.add_argument("--target-level", type=int, default=len(LEVELS),
                    help=f"Stop once this level clears cleanly (1-{len(LEVELS)})")
    ap.add_argument("--stop-at", type=float, default=None, help="Target progress meters (defaults to target level end)")
    ap.add_argument("--patience-steps", type=int, default=350_000, help="Steps without gain before spawning a bridge")
    ap.add_argument("--warmup-steps", type=int, default=120_000, help="Minimum steps per round before checking stuck")
    ap.add_argument("--bridge-steps", type=int, default=1_500_000, help="Max PPO steps per bridge attempt")
    ap.add_argument("--min-pass", type=float, default=95.0, help="Target pass percent on every level up to target-level")
    ap.add_argument("--level-gate", type=float, default=85.0, help="Minimum pass %% required on a level before advancing higher")
    ap.add_argument("--games-merge", type=int, default=5, help="Parallel headless games for merge.py")
    ap.add_argument("--net", choices=("small", "big"), default="small")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--head-rays", type=int, default=12)
    ap.add_argument("--mouse", type=float, default=12.0, help="mouse scale (12.0 matches policy.npz full flick speed)")
    ap.add_argument("--speed-bonus", type=float, default=0.0, help="extra RL reward weight for fast progress")
    ap.add_argument("--no-planner", action="store_false", dest="use_planner",
                    help="disable future-search regression (plan.py + distill.py) on stuck bridges")
    ap.add_argument("--push-forward", action="store_true",
                    help="focus on clearing stuck frontier levels first (start near frontier, polish later)")
    ap.add_argument("--watch-one", action="store_true", help="Show 1 live game window during main climbing")
    ap.add_argument("--headless", action="store_true", help="Run all games headless (fastest)")
    ap.add_argument("--keep-bridges", action="store_true", help="Keep temporary runs/<name>_bridge_r* folders")
    args = ap.parse_args()
    if not args.game_dir:
        ap.error("pass --game-dir or set GOI_GAME_DIR")
    args.target_level = max(1, min(args.target_level, len(LEVELS)))
    if args.stop_at is None:
        args.stop_at = 864.0 if args.target_level == len(LEVELS) else min(864.0, float(LEVELS[args.target_level - 1][1] + 20.0))

    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    existing = _newest_ckpt(run_dir)
    warm_source = None
    scratch_start = False
    if existing is None and args.base:
        base_path = Path(args.base)
        base_meta = _read_meta(base_path.parent.parent)
        mouse = float(args.mouse)
        if base_meta:
            head_rays = int(base_meta.get("head_rays", args.head_rays))
        else:
            import pickle
            pkl = Path(vecnormalize_path(str(base_path)))
            in_dim = pickle.load(pkl.open("rb")).observation_space.shape[0] if pkl.exists() else (113 + args.head_rays)
            head_rays = max(0, in_dim - 113)
        master_ckpt = run_dir / "checkpoints" / "ppo_0_steps.zip"
        _copy_ckpt_pair(base_path, master_ckpt)
        # Keep original base_path for Round 1 --warm-start so source meta.json (e.g. mouse=8 -> 12 scaling) is read intact
        warm_source = base_path
        base_states = base_path.parent.parent / "merged_states.npz"
        if base_states.exists():
            shutil.copy2(base_states, run_dir / "merged_states.npz")
        (run_dir / "meta.json").write_text(
            json.dumps({"k": 4, "head_rays": head_rays, "mouse": mouse, "stop_at": args.stop_at}), encoding="utf-8"
        )
        just_merged = True
    elif existing is None:
        head_rays = int(args.head_rays)
        mouse = float(args.mouse)
        master_ckpt = None
        (run_dir / "meta.json").write_text(
            json.dumps({"k": 4, "head_rays": head_rays, "mouse": mouse, "stop_at": args.stop_at}), encoding="utf-8"
        )
        just_merged = False
        scratch_start = True
    else:
        meta = _read_meta(run_dir)
        head_rays = int(meta.get("head_rays", args.head_rays))
        mouse = float(meta.get("mouse", args.mouse))
        master_ckpt = existing
        just_merged = (_ckpt_steps(master_ckpt) == 0)

    round_idx = 0
    while True:
        round_idx += 1
        src_lbl = master_ckpt.name if master_ckpt else "fresh scratch brain"
        print(f"\n====================================================================")
        print(f"  [Auto-Pilot] Round {round_idx}: CLIMBING with {src_lbl}")
        print(f"====================================================================", flush=True)

        cmd = _base_train_cmd(args, args.name, 5_000_000, head_rays, mouse)
        merged_states = run_dir / "merged_states.npz"
        if scratch_start:
            scratch_start = False
            cmd += ["--init-std", "1.0", "--target-kl", "0.02", "--lr", "1.5e-4", "--lr-end", "5e-5",
                    "--min-std", "0.12", "--ent-coef", "0.003", "--stop-at", str(args.stop_at),
                    "--saved-starts", "0.25", "--frontier", "0", "--rewinds", "0.25", "--traps", "0.10"]
        else:
            if just_merged:
                warm_arg = warm_source if warm_source is not None else master_ckpt
                warm_source = None
                cmd += ["--warm-start", str(warm_arg), "--init-std", "0.22", "--target-kl", "0.010",
                        "--lr", "5e-5", "--lr-end", "2e-5"]
            else:
                cmd += ["--resume", str(master_ckpt), "--target-kl", "0.010", "--lr", "5e-5", "--lr-end", "2e-5"]
            cmd += ["--min-std", "0.10", "--ent-coef", "0.002", "--stop-at", str(args.stop_at), "--rewinds", "0.15"]
            if args.push_forward:
                cmd += ["--saved-starts", "0.70", "--frontier", "8"]
                if merged_states.exists():
                    cmd += ["--demos", str(merged_states), "--demo-share", "0.20"]
            elif merged_states.exists():
                cmd += ["--demos", str(merged_states), "--demo-share", "0.20", "--saved-starts", "0.10"]
            else:
                cmd += ["--saved-starts", "0.25"]

        st0 = _read_status(run_dir)
        start_steps = _ckpt_steps(master_ckpt) if master_ckpt else 0
        best_frontier = 0.0
        last_gain_steps = start_steps
        last_weak_lvl, last_weak_pct = None, -1.0
        triggered_stuck = False

        proc = _launch_train(cmd, run_dir, args.headless)
        try:
            while proc.poll() is None:
                time.sleep(5)
                st = _read_status(run_dir)
                if not st:
                    continue
                cur_steps = int(st.get("steps", start_steps))
                elapsed = cur_steps - start_steps
                b_rec = float(st.get("bottom_record") or 0.0)
                rec = float(st.get("record") or b_rec)

                if _all_levels_mastered(st, args.target_level, args.min_pass, min_att=10,
                                        speed_target=(args.speed_bonus >= 0.5)):
                    lv_pcts = [float((st.get("level_stats") or {}).get(str(i), {}).get("pct") or 0.0)
                               for i in range(1, args.target_level + 1)]
                    mean_p = sum(lv_pcts) / max(1, len(lv_pcts))
                    print(f"\n  [Auto-Pilot] ALL LEVELS 1..{args.target_level} MASTERED (mean={mean_p:.1f}% >= {args.min_pass:.0f}%)! bottom_record={b_rec:.1f}m",
                          flush=True)
                    _stop_child(proc, run_dir)
                    return

                eff_warmup = 80_000 if (not just_merged and start_steps > 0) else args.warmup_steps
                if elapsed < eff_warmup:
                    if b_rec > best_frontier:
                        best_frontier = b_rec
                    last_gain_steps = cur_steps
                    continue

                bn = _find_bottleneck(st, args.min_pass, args.target_level, args.level_gate,
                                      args.push_forward, speed_target=(args.speed_bonus >= 0.5))
                bn_lvl, bn_pct = (bn[0], bn[2]) if bn else (None, 0.0)
                if b_rec >= best_frontier + 2.0:
                    best_frontier = b_rec
                    last_gain_steps = cur_steps
                elif bn_lvl is not None and (
                    last_weak_lvl is None or bn_lvl > last_weak_lvl or bn_pct >= last_weak_pct + 8.0
                ):
                    last_weak_lvl, last_weak_pct = bn_lvl, bn_pct
                    last_gain_steps = cur_steps

                if cur_steps - last_gain_steps >= args.patience_steps and bn is not None:
                    lvl, frontier, bn_pct = bn
                    lo, hi, lname = LEVELS[lvl - 1]
                    print(
                        f"\n  [Auto-Pilot] STUCK/BELOW-GOAL after {cur_steps - last_gain_steps:,} steps without gain: "
                        f"Lv{lvl} {lname} ({lo:.0f}->{hi:.0f}m), frontier={frontier:.1f}m, pass={bn_pct:.0f}% < {args.min_pass:.0f}%",
                        flush=True,
                    )
                    _stop_child(proc, run_dir)
                    triggered_stuck = True
                    break
        except KeyboardInterrupt:
            print("\n  [Auto-Pilot] Stopping cleanly on Ctrl+C...", flush=True)
            _stop_child(proc, run_dir)
            return

        master_ckpt = _newest_ckpt(run_dir) or master_ckpt
        if not triggered_stuck:
            # Main training finished its step budget cleanly -> loop if target not hit
            just_merged = False
            continue

        bn = _find_bottleneck(_read_status(run_dir) or st0, args.min_pass, args.target_level,
                              args.level_gate, args.push_forward, speed_target=(args.speed_bonus >= 0.5))
        if bn is None or master_ckpt is None:
            just_merged = False
            continue
        lvl, frontier, cur_pct = bn
        cur_status = _read_status(run_dir) or st0
        prev_real_hi = _real_ceiling(cur_status, frontier)
        bridge_ckpt = _run_bridge(args, round_idx, master_ckpt, lvl, frontier, cur_pct, head_rays, mouse)
        if bridge_ckpt is not None:
            new_ckpt = _merge_bridge_into_master(args, round_idx, master_ckpt, bridge_ckpt, lvl, prev_real_hi)
            just_merged = (new_ckpt != master_ckpt)
            master_ckpt = new_ckpt
            if not args.keep_bridges:
                shutil.rmtree(ROOT / "runs" / f"{args.name}_bridge_r{round_idx}", ignore_errors=True)
        else:
            just_merged = False


if __name__ == "__main__":
    main()

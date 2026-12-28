"""Interactive Terminal UI for Getting Over It RL."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from levels import LEVELS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GAME_DIR = ROOT.parent / "Getting.Over.It.with.Bennett.Foddy.v1.7"
PRETRAINED_SB3 = ROOT / "pretrained" / "ppo_0_steps.zip"
RUNS_DIR = ROOT / "runs"
PRETRAINED_RUNS_DIR = ROOT / "runs" / "pretrained"


def detect_game_dir() -> str:
    env_dir = os.environ.get("GOI_GAME_DIR")
    if env_dir and (Path(env_dir) / "GettingOverIt.exe").exists():
        return env_dir
    props = ROOT / "plugin" / "GameDir.props"
    if props.exists():
        m = re.search(r"<GameDir>(.*?)</GameDir>", props.read_text(encoding="utf-8", errors="ignore"))
        if m and (Path(m.group(1).strip()) / "GettingOverIt.exe").exists():
            return m.group(1).strip()
    if (DEFAULT_GAME_DIR / "GettingOverIt.exe").exists():
        return str(DEFAULT_GAME_DIR)
    return ""


def list_runs(scope: str = "all") -> list[Path]:
    """Return run directories. scope: 'trained' (runs/* excluding pretrained), 'pretrained' (runs/pretrained/*), or 'all'."""
    out: list[Path] = []
    if scope in ("trained", "all") and RUNS_DIR.exists():
        out.extend(p for p in RUNS_DIR.iterdir() if p.is_dir() and p.name != "pretrained")
    if scope in ("pretrained", "all") and PRETRAINED_RUNS_DIR.exists():
        out.extend(p for p in PRETRAINED_RUNS_DIR.iterdir() if p.is_dir())
    return sorted(out, key=lambda p: p.stat().st_mtime, reverse=True)


def list_checkpoints(run_dir: Path | None = None, scope: str = "all") -> list[Path]:
    if run_dir is not None:
        cdir = run_dir / "checkpoints"
        if not cdir.exists():
            return []
        return sorted(cdir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    ckpts: list[Path] = []
    for r in list_runs(scope):
        cdir = r / "checkpoints"
        if cdir.exists():
            ckpts.extend(cdir.glob("*.zip"))
    return sorted(ckpts, key=lambda p: p.stat().st_mtime, reverse=True)


def banner(game_dir: str):
    os.system("cls" if os.name == "nt" else "clear")
    t_runs = len(list_runs("trained"))
    p_runs = len(list_runs("pretrained"))
    print("=" * 68)
    print("        GETTING OVER IT  -  RL STUDIO & LAUNCHER")
    print("=" * 68)
    print(f"  Game            : {game_dir or '(not set)'}")
    print(f"  Trained runs    : {t_runs} run(s)  ({len(list_checkpoints(scope='trained'))} checkpoints)")
    print(f"  Pretrained runs : {p_runs} run(s)  ({len(list_checkpoints(scope='pretrained'))} checkpoints)")
    print("-" * 68)


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    val = input(f"  {prompt}{suffix}: ").strip()
    return val if val else default


def ask_int(prompt: str, default: int, lo: int = 1, hi: int = 500_000_000) -> int:
    while True:
        raw = ask(prompt, str(default))
        try:
            v = int(raw.replace("_", "").replace(",", ""))
            if lo <= v <= hi:
                return v
        except ValueError:
            pass
        print(f"  Please enter a number between {lo} and {hi}.")


def ask_choice(prompt: str, options: list[tuple[str, str]], default: int = 1) -> str:
    print(f"\n  {prompt}")
    for i, (_, label) in enumerate(options, 1):
        mark = " (default)" if i == default else ""
        print(f"    [{i}] {label}{mark}")
    while True:
        raw = ask("Choose", str(default))
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1][0]
        print("  Invalid choice, try again.")


def pick_run(scope: str = "all") -> Path | None:
    runs = [r for r in list_runs(scope) if list_checkpoints(r)]
    if not runs:
        label = "pretrained" if scope == "pretrained" else "trained"
        print(f"\n  No {label} runs with checkpoints found.")
        input("  Press Enter to go back...")
        return None
    print("\n  Select a run folder (newest first):")
    for i, r in enumerate(runs, 1):
        ckpts = list_checkpoints(r)
        tag = "[pretrained] " if r.parent.name == "pretrained" else ""
        print(f"    [{i}] {tag}{r.name}  ({len(ckpts)} checkpoints)")
    print("    [0] Cancel")
    while True:
        raw = ask("Select run", "1")
        if raw == "0":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(runs):
            return runs[int(raw) - 1]
        print("  Invalid choice.")


def pick_checkpoint(scope: str = "all", include_archives: bool = False) -> Path | None:
    run_dir = pick_run(scope)
    if not run_dir:
        return None
    ckpts = list_checkpoints(run_dir)
    archives = (
        sorted(run_dir.glob("archive_r*/*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        if include_archives else []
    )
    all_ckpts = ckpts + archives
    print(f"\n  Checkpoints in {run_dir.relative_to(ROOT)}\\checkpoints\\ (newest first):")
    for i, p in enumerate(all_ckpts, 1):
        size_kb = p.stat().st_size // 1024
        tag = f"[{p.parent.name}] " if p.parent.name != "checkpoints" else ""
        print(f"    [{i}] {tag}{p.name} ({size_kb} KB)")
    print("    [0] Cancel")
    while True:
        raw = ask("Select checkpoint", "1")
        if raw == "0":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(all_ckpts):
            return all_ckpts[int(raw) - 1]
        print("  Invalid choice.")


def run_cmd(cmd: list[str], env_overrides: dict[str, str | None] | None = None):
    env = os.environ.copy()
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    print("\n" + "-" * 68)
    print("  Running:", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    print("  Press Ctrl+C to stop.")
    print("-" * 68 + "\n")
    try:
        subprocess.run(cmd, cwd=ROOT, env=env)
    except KeyboardInterrupt:
        print("\n  Stopped by user.")
    input("\n  Done. Press Enter to return to menu...")


def _run_arg_for(run_dir: Path) -> str:
    return f"pretrained/{run_dir.name}" if run_dir.parent.name == "pretrained" else run_dir.name


def _read_meta(run_dir: Path) -> dict:
    meta_path = run_dir / "meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _next_run_name(prefix: str) -> str:
    n = 1
    while (RUNS_DIR / f"{prefix}-{n}").exists():
        n += 1
    return f"{prefix}-{n}"


def train_flow(game_dir: str, resume_ckpt: Path | None = None, warm_ckpt: Path | None = None,
               from_pretrained: bool = False, merged_run: str | None = None):
    merged_meta: dict = {}
    demos_file: Path | None = None
    if resume_ckpt:
        run_dir = resume_ckpt.parent.parent
        name = _run_arg_for(run_dir)
        print(f"\n  Resuming run '{name}' from {resume_ckpt.relative_to(ROOT)}")
        if (run_dir / "merged_states.npz").exists():
            demos_file = run_dir / "merged_states.npz"
    elif from_pretrained:
        if not PRETRAINED_SB3.exists():
            print("\n  Pretrained SB3 checkpoint not found; converting policy.npz...")
            subprocess.run([sys.executable, "scripts/import_pretrained.py"], cwd=ROOT, check=True)
        warm_ckpt = PRETRAINED_SB3
        print("\n  Training from Pretrained Winning Model (saved under runs\\pretrained\\)")
        raw_name = ask("New run name", "pt-run1")
        name = f"pretrained/{raw_name}"
    elif merged_run and warm_ckpt:
        name = merged_run
        run_dir = ROOT / "runs" / merged_run
        merged_meta = _read_meta(run_dir)
        if (run_dir / "merged_states.npz").exists():
            demos_file = run_dir / "merged_states.npz"
        print(f"\n  Continuing RL training on merged run '{name}' ({warm_ckpt.relative_to(ROOT)})")
    elif warm_ckpt:
        run_dir = warm_ckpt.parent.parent
        is_pt = run_dir.parent.name == "pretrained"
        print(f"\n  Warm-starting from {warm_ckpt.relative_to(ROOT)}")
        raw_name = ask("New run name", f"{run_dir.name}-v2")
        name = f"pretrained/{raw_name}" if is_pt else raw_name
        if (run_dir / "merged_states.npz").exists():
            demos_file = run_dir / "merged_states.npz"
    else:
        name = ask("Run name", "my-run")

    envs = ask_int("How many parallel game instances?", 8 if (resume_ckpt or warm_ckpt) else 5, 1, 64)

    mode = ask_choice(
        "Display mode:",
        [
            ("watch_one", "1 live window + rest headless (watch 1 climber train live at high FPS)"),
            ("headless", "Headless (no windows, fastest)"),
            ("visible", "All windows visible (slower FPS)"),
            ("minimized", "Minimized blank windows (fast)"),
        ],
        default=1 if envs == 1 else 2,
    )

    steps = ask_int("Total training steps", 10_000_000, 1000, 500_000_000)
    cmd = [sys.executable, "scripts/train.py", "--name", name, "--envs", str(envs), "--steps", str(steps), "--game-dir", game_dir]

    save_every = ask_int("Save checkpoint every N steps", 50_000, 5_000, 10_000_000)
    cmd += ["--save-every", str(save_every)]

    if envs > 1:
        collector = ask_choice("Collector mode:", [("async", "Async (faster for multiple envs, recommended)"), ("lockstep", "Lockstep")], default=1)
        cmd += ["--collector", collector]

    if resume_ckpt:
        cmd += ["--resume", str(resume_ckpt)]
    else:
        if warm_ckpt:
            cmd += ["--warm-start", str(warm_ckpt)]
            if merged_run:
                init_std = ask("Initial exploration std (--init-std)? (0.25 = keeps merged skills smooth)", "0.25")
                if init_std not in ("", "keep"):
                    cmd += ["--init-std", init_std]
            else:
                default_fresh = "n" if from_pretrained else "y"
                fresh = ask("Reset exploration noise (--fresh-noise)? (y/n)", default_fresh).lower()
                if fresh.startswith("y"):
                    cmd.append("--fresh-noise")
        net = "small" if from_pretrained else ask_choice("Policy network size:", [("small", "Small (2x256 MLP, fast on CPU)"), ("big", "Big (residual network)")], default=1)
        device = ask_choice("Compute device:", [("cpu", "CPU (recommended for small net)"), ("cuda", "CUDA GPU (if available)")], default=1)
        cmd += ["--net", net, "--device", device]

        if net == "small":
            bm = "y" if from_pretrained else ask("Use bounded-mean actions (tanh, recommended)? (y/n)", "y").lower()
            if bm.startswith("y"):
                cmd.append("--bounded-mean")

        gsde = ask("Use gSDE exploration? (n = full 1.0 swing exploration like policy.npz, y = smooth)", "n").lower()
        if gsde.startswith("y"):
            cmd.append("--gsde")

        lr = ask("Learning rate? (1.5e-4 = scratch, 1e-4 = merged, 5e-5 = fine-tune pretrained)",
                 "5e-5" if from_pretrained else ("1e-4" if merged_run else "1.5e-4"))
        lr_end = ask("End learning rate decay? (Enter = off)", "1e-5" if from_pretrained else "5e-5")
        cmd += ["--lr", lr]
        if lr_end:
            cmd += ["--lr-end", lr_end]
        if merged_run:
            cmd += ["--target-kl", "0.015"]

    opt_style = ask_choice(
        "Optimization focus:",
        [
            ("balanced", "Balanced (reliable climbing: ent=0.002, speed=0.0, air=0.0)"),
            ("speedrun", "Speedrun / Bold (hunts faster 4s routes: speed=1.0, air=0.5, ent=0.005)"),
            ("custom", "Custom (choose exact speed, air, entropy, and action-cost)"),
        ],
        default=1,
    )
    default_min_std = "0.15" if opt_style == "speedrun" else "0.10"
    min_std = ask(f"Minimum exploration std? ({default_min_std} prevents freezing)", default_min_std)
    cmd += ["--min-std", min_std]

    if opt_style == "speedrun":
        cmd += ["--speed-bonus", "1.0", "--air-bonus", "0.5", "--ent-coef", "0.005"]
    elif opt_style == "balanced":
        if not from_pretrained:
            cmd += ["--ent-coef", "0.002"]
    else:
        ent_coef = ask("Entropy bonus? (0.002 = tries both directions, 0.005 = bold exploration)", "0.0" if from_pretrained else "0.002")
        if ent_coef not in ("0", "0.0", ""):
            cmd += ["--ent-coef", ent_coef]
        speed_bonus = ask("Speed bonus? (0.0 = off, 1.0 = strongly reward fast climbing)", "0.0")
        if speed_bonus not in ("0", "0.0", ""):
            cmd += ["--speed-bonus", speed_bonus]
        air_bonus = ask("Air bonus? (0.0 = off, 0.5 = reward big airborne launches)", "0.0")
        if air_bonus not in ("0", "0.0", ""):
            cmd += ["--air-bonus", air_bonus]
        action_cost = ask("Action cost? (0.0 = off, 0.002 = gentler swings)", "0.0")
        if action_cost not in ("0", "0.0", ""):
            cmd += ["--action-cost", action_cost]

    prog_mode = ask_choice(
        "Training progression:",
        [
            ("curriculum", f"Level-by-Level Auto Curriculum (starts Level 1 {LEVELS[0][2]} -> Level {len(LEVELS)} {LEVELS[-1][2]})"),
            ("single_level", f"Practice ONE specific level (choose from the {len(LEVELS)} named levels)"),
            ("standard", "Whole game / custom settings"),
        ],
        default=3 if (from_pretrained or merged_run or demos_file) else 1,
    )

    if prog_mode == "curriculum":
        print("\n  Levels:")
        for i, (lo, hi, lname) in enumerate(LEVELS, 1):
            print(f"    [{i:2d}] {lname:<28s} ({lo:.0f}m -> {hi:.0f}m)")
        start_lvl = ask_int("Start at level", 1, 1, len(LEVELS))
        cmd += ["--curriculum", "--start-level", str(start_lvl)]
        saved_starts = ask("Saved starts share on current level? (0.5 = 50% bottom / 50% level)", "0.5")
        cmd += ["--saved-starts", saved_starts]
    elif prog_mode == "single_level":
        print("\n  Pick a level to practice:")
        for i, (lo, hi, lname) in enumerate(LEVELS, 1):
            print(f"    [{i:2d}] {lname:<28s} ({lo:.0f}m -> {hi:.0f}m)")
        lvl = ask_int("Level number", 1, 1, len(LEVELS))
        lo, hi, _ = LEVELS[lvl - 1]
        saved_starts = ask("Saved starts share at this level? (0.5 = 50% bottom / 50% level)", "0.5")
        cmd += ["--saved-starts", saved_starts, "--window", str(max(0.0, lo - 6.0)), str(hi)]
        if lo > 0:
            cmd += ["--place", str(max(0.0, lo - 8.0)), str(min(lo + 10.0, hi))]
        default_stop = str(min(864, int(hi + 30)))
        stop_at = ask(f"Restart episode once it reaches meters? ({default_stop} = drill this level, 0 = off)", default_stop)
        if stop_at not in ("0", "0.0", ""):
            cmd += ["--stop-at", stop_at]
    else:
        if demos_file:
            demo_share = ask("Merged zone states share (--demo-share)? (0.4 = drill all merged levels, 0 = off)", "0.4")
            if demo_share not in ("0", "0.0", ""):
                cmd += ["--demos", str(demos_file), "--demo-share", demo_share]
        saved_default = "0.3" if (merged_run or not resume_ckpt) else "0.0"
        saved_starts = ask("Saved starts share? (0.0 = always from bottom, 0.5 = half from saved progress)", saved_default)
        cmd += ["--saved-starts", saved_starts]

        frontier = ask("Focus saved starts near furthest progress? (0 = off, 10 = frontier)", "0")
        if frontier not in ("0", "0.0", ""):
            cmd += ["--frontier", frontier]

        window = ask("Focus saved starts on a specific route range? (e.g. 160 205 for Chimney, Enter = off)", "")
        if window:
            parts = window.split()
            if len(parts) == 2:
                cmd += ["--window", parts[0], parts[1]]

        place = ask("Seed starts by placing climber along route? (e.g. 140 180, Enter = off)", "")
        if place:
            parts = place.split()
            if len(parts) == 2:
                cmd += ["--place", parts[0], parts[1]]

        default_stop = ""
        if merged_meta.get("stop_at"):
            default_stop = str(min(864, int(float(merged_meta["stop_at"]) + 40)))
        stop_at = ask("Restart episode once it reaches meters? (e.g. 270, Enter = full game)", default_stop)
        if stop_at not in ("0", "0.0", ""):
            cmd += ["--stop-at", stop_at]

    rewinds = ask("Rewind on falls? (0 = off, 0.5 = half of episodes)", "0.0")
    if rewinds not in ("0", "0.0", ""):
        cmd += ["--rewinds", rewinds]

    if not resume_ckpt:
        def_rays = int(merged_meta["head_rays"]) if merged_run and "head_rays" in merged_meta else (0 if from_pretrained else 12)
        head_rays = ask_int("Hammer-head terrain rays? (0 = pot only, 12 = full 360 hammer territory scan)", def_rays, 0, 32)
        if head_rays:
            cmd += ["--head-rays", str(head_rays)]

        def_mouse = str(merged_meta["mouse"]) if merged_run and "mouse" in merged_meta else "12.0"
        mouse_scale = ask("Hammer mouse speed/control? (12.0 = full flicks/policy.npz, 8.0 = slower)", def_mouse)
        if mouse_scale not in ("12", "12.0", ""):
            cmd += ["--mouse", mouse_scale]

        dir_fb = ask("Directional push/pull feedback (--recovery 0.2 --regress 0.2)? (y/n)", "n").lower()
        if dir_fb.startswith("y"):
            cmd += ["--recovery", "0.2", "--regress", "0.2"]

        held = ask("Require surface contact to score (--held-records, prevents late-cliff flinging)? (y/n)", "n").lower()
        if held.startswith("y"):
            cmd.append("--held-records")

    stall = ask("Stall timeout in seconds before reset? (10 = matches policy.npz)", "10")
    if stall not in ("10", "10.0", ""):
        cmd += ["--stall-seconds", stall]

    auto_adapt = ask("Enable Auto-KL & plateau adaptation (--auto-adapt)? (y/n)", "y").lower()
    if auto_adapt.startswith("y"):
        cmd.append("--auto-adapt")

    env_overrides: dict[str, str | None] = {"GOI_HEADLESS": None}
    if mode == "watch_one":
        cmd.append("--watch-one")
    elif mode == "visible":
        cmd.append("--render")
    elif mode == "headless":
        env_overrides["GOI_HEADLESS"] = "1"

    run_cmd(cmd, env_overrides)


def evaluate_flow(game_dir: str, scope: str = "trained"):
    ckpt = pick_checkpoint(scope)
    if not ckpt:
        return
    then_specs = []
    if scope == "trained":
        while ask("Chain a higher-level specialist checkpoint (--then FROM:CKPT)? (y/n)", "n").lower().startswith("y"):
            from_m = ask("Hand off at what progress meters? (e.g. 120 for Lv3, 176 for Lv4)", "120")
            sp_ckpt = pick_checkpoint(scope)
            if sp_ckpt:
                then_specs.append(f"{from_m}:{sp_ckpt}")
    episodes = ask_int("How many episodes to watch?", 3, 1, 100)
    seconds = ask_int("Max seconds per episode? (120 = multi-level, 100 = quick)", 120, 20, 1200)
    noise = ask("Exploration noise scale? (0.5 = best default, 1.0 = full training noise, 0.0 = none)", "0.5")
    smooth = ask("Action smoothing? (0.0 = raw/strongest jumps, 0.2-0.4 = softer)", "0.0")
    cmd = [sys.executable, "scripts/evaluate.py", str(ckpt), "--episodes", str(episodes), "--seconds", str(seconds),
           "--games", "1", "--render", "--noise", noise, "--smooth", smooth, "--game-dir", game_dir]
    if then_specs:
        cmd += ["--then", *then_specs]
    run_cmd(cmd, {"GOI_HEADLESS": None})


def _suggest_handoff(prev_ckpt: Path, prev_from: float) -> str:
    stop = _read_meta(prev_ckpt.parent.parent).get("stop_at")
    if stop is not None:
        return str(max(int(prev_from + 20), min(int(float(stop)) - 15, 70 if float(stop) <= 100 else int(float(stop)) - 40)))
    return str(int(prev_from + 70))


def merge_flow(game_dir: str):
    print("\n  --- MERGE & TRAIN LEVEL SPECIALISTS ---")
    print("  Combine 2+ trained checkpoints into ONE unified model, then keep training it.")
    print("  Example: Level 1-2 run (0m+) -> hand off at 140m -> Level 3-4 run (140m+).")

    print("\n  Step 1: Pick the FIRST checkpoint (starts from 0m bottom):")
    base_ckpt = pick_checkpoint("all")
    if not base_ckpt:
        return

    then_specs: list[str] = []
    prev_ckpt, prev_from = base_ckpt, 0.0
    while True:
        default_m = _suggest_handoff(prev_ckpt, prev_from)
        from_m = ask(f"Hand off to next specialist at what meters? (prev starts at {prev_from:.0f}m)", default_m)
        print("\n  Pick the next higher-level specialist checkpoint:")
        sp_ckpt = pick_checkpoint("all")
        if not sp_ckpt:
            if not then_specs:
                return
            break
        then_specs.append(f"{from_m}:{sp_ckpt}")
        prev_ckpt = sp_ckpt
        try:
            prev_from = float(from_m)
        except ValueError:
            prev_from += 60.0
        if not ask("Add another higher-level specialist? (y/n)", "n").lower().startswith("y"):
            break

    out_name = ask("Merged run name", _next_run_name("merged"))
    games = ask_int("Parallel headless games to collect teacher climbs?", 5, 1, 16)
    epochs = ask_int("Distillation epochs (fit student brain to specialists)?", 120, 10, 300)

    cmd = [
        sys.executable, "scripts/merge.py", str(base_ckpt), "--then", *then_specs,
        "--name", out_name, "--games", str(games), "--epochs", str(epochs), "--game-dir", game_dir,
    ]
    env = os.environ.copy()
    env["GOI_HEADLESS"] = "1"
    print("\n" + "-" * 68)
    print("  Running:", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    print("-" * 68 + "\n")
    res = subprocess.run(cmd, cwd=ROOT, env=env)
    merged_ckpt = ROOT / "runs" / out_name / "checkpoints" / "ppo_0_steps.zip"
    if res.returncode != 0 or not merged_ckpt.exists():
        print("\n  Merge did not complete cleanly.")
        input("  Press Enter to return to menu...")
        return

    nxt = ask_choice(
        f"Merged model ready at runs\\{out_name}\\checkpoints\\ppo_0_steps.zip! What next?",
        [
            ("train", "Continue RL training on this merged model now (bridges seams & pushes higher)"),
            ("watch", "Watch / Evaluate the merged model live right now first"),
            ("menu", "Return to main menu"),
        ],
        default=1,
    )
    if nxt == "watch":
        run_cmd([sys.executable, "scripts/evaluate.py", str(merged_ckpt), "--episodes", "5", "--seconds", "120",
                 "--games", "1", "--render", "--noise", "0.5", "--game-dir", game_dir], {"GOI_HEADLESS": None})
        if ask("Start RL training on this merged model now? (y/n)", "y").lower().startswith("y"):
            train_flow(game_dir, warm_ckpt=merged_ckpt, merged_run=out_name)
    elif nxt == "train":
        train_flow(game_dir, warm_ckpt=merged_ckpt, merged_run=out_name)


def autopilot_flow(game_dir: str):
    print("\n  --- AUTO-PILOT SELF-HEALING TRAINER ---")
    print("  Plans fast, consistent futures (plan.py), regresses best moves (distill.py),")
    print("  adapts RL (--auto-adapt, mouse=12.0), and merges until every level hits target %.")
    print("  Tip: Enter an existing Auto-Pilot run name (e.g. auto-1) to resume it.")
    start_opts = [
        ("scratch", "Start FRESH from 0m scratch (brand-new brain, native mouse=12.0)"),
        ("ckpt", "Start from or resume an existing checkpoint"),
    ]
    if PRETRAINED_SB3.exists():
        start_opts.append(("pretrained", "Start from the base PRETRAINED winning model (pretrained/ppo_0_steps.zip)"))
    start_mode = ask_choice("Starting brain:", start_opts, default=1)
    if start_mode == "ckpt":
        base_ckpt = pick_checkpoint("all", include_archives=True)
        if not base_ckpt:
            return
    elif start_mode == "pretrained":
        base_ckpt = PRETRAINED_SB3
    else:
        base_ckpt = None
    name = ask("Auto-Pilot run name", _next_run_name("auto"))
    target_lvl = ask_int(f"Target level to reach/clear (1-{len(LEVELS)}, {len(LEVELS)} = Space/Win)",
                         len(LEVELS), 1, len(LEVELS))
    goal_mode = ask_choice(
        "Training focus:",
        [
            ("push", "Clear levels first (spawn at stuck frontier, accuracy later)"),
            ("master", "Full mastery (polish every level to 95% accuracy)"),
        ],
        default=1,
    )
    if goal_mode == "push":
        min_pass, level_gate, def_patience = "25", "15", 150_000
    else:
        min_pass = ask("Required MEAN pass accuracy % across all levels before stopping", "95")
        level_gate = ask("Minimum MEAN accuracy % before advancing higher", "85")
        def_patience = 350_000
    speed_bonus = ask_choice(
        "Speed vs Accuracy focus:",
        [
            ("0.0", "Balanced + Fast (95% pass accuracy first + planner speed bonus)"),
            ("0.5", "Speedrun + Accurate (also adds RL speed-bonus 0.5 for faster times)"),
        ],
        default=1,
    )
    envs = ask_int("Parallel game instances?", 8, 1, 64)
    mode = ask_choice(
        "Display mode:",
        [("watch_one", "1 live window + rest headless"), ("headless", "Headless (no windows, fastest)")],
        default=2,
    )
    net = ask_choice("Policy network size:", [("small", "Small (2x256 MLP, fast on CPU)"), ("big", "Big (residual network)")], default=1)
    use_planner = ask("Simulate physics futures & regress best moves when stuck (--use-planner)? (y/n)", "y").lower()
    patience = ask_int("Steps without gain before auto-bridging stuck level", def_patience, 50_000, 5_000_000)

    cmd = [
        sys.executable, "scripts/autopilot.py",
        *(["--base", str(base_ckpt)] if base_ckpt is not None else []),
        "--name", name,
        "--game-dir", game_dir,
        "--envs", str(envs),
        "--target-level", str(target_lvl),
        "--min-pass", min_pass,
        "--level-gate", level_gate,
        *(["--push-forward"] if goal_mode == "push" else []),
        "--speed-bonus", speed_bonus,
        "--mouse", "16.0" if float(speed_bonus) >= 0.5 else "12.0",
        "--patience-steps", str(patience),
        "--net", net,
    ]
    if not use_planner.startswith("y"):
        cmd.append("--no-planner")
    if mode == "watch_one":
        cmd.append("--watch-one")
    else:
        cmd.append("--headless")
    run_cmd(cmd, {"GOI_HEADLESS": "1" if mode == "headless" else None})


def pretrained_eval_flow(game_dir: str):
    p_runs = [r for r in list_runs("pretrained") if list_checkpoints(r)]
    if p_runs:
        choice = ask_choice(
            "Which Pretrained model to watch/evaluate?",
            [
                ("base", "Base Pretrained Winning Model (policy.npz, 85% win rate)"),
                ("custom", f"A fine-tuned Pretrained checkpoint ({len(p_runs)} run(s) in runs\\pretrained\\)"),
            ],
            default=1,
        )
        if choice == "custom":
            evaluate_flow(game_dir, scope="pretrained")
            return
    episodes = ask_int("How many episodes to watch?", 3, 1, 100)
    noise = ask("Exploration noise scale? (0.5 = default, 0.0 = pure mean)", "0.5")
    steps = ask_int("Max steps per episode (9000 = 5 min)", 9000, 300, 36000)
    cmd = [sys.executable, "scripts/play_pretrained.py", "--episodes", str(episodes), "--noise", noise, "--steps", str(steps), "--game-dir", game_dir]
    run_cmd(cmd, {"GOI_HEADLESS": None})


def manage_runs_flow():
    while True:
        runs = list_runs("all")
        print("\n  --- MANAGE RUNS & CHECKPOINTS ---")
        if not runs:
            print("  No runs found under runs\\.")
            input("  Press Enter to go back...")
            return
        for i, r in enumerate(runs, 1):
            ckpts = list_checkpoints(r)
            tag = "[pretrained] " if r.parent.name == "pretrained" else "[trained]    "
            mb = sum(f.stat().st_size for f in r.rglob("*") if f.is_file()) / (1024 * 1024)
            print(f"    [{i}] {tag}{r.name}  ({len(ckpts)} checkpoints, {mb:.1f} MB)")
        print("\n  Actions:")
        print("    [d] Delete a specific run")
        print("    [t] Trim old checkpoints (keep only newest in each run)")
        print("    [a] Delete ALL runs & checkpoints")
        print("    [0] Back")
        act = ask("Choose", "0").lower()
        if act == "0":
            return
        elif act == "d":
            idx = ask("Enter run number to delete", "")
            if idx.isdigit() and 1 <= int(idx) <= len(runs):
                target = runs[int(idx) - 1]
                if ask(f"Delete '{target.name}'? (y/n)", "n").lower().startswith("y"):
                    shutil.rmtree(target, ignore_errors=True)
                    print(f"  Deleted {target.name}.")
        elif act == "t":
            removed = 0
            for r in runs:
                ckpts = list_checkpoints(r)
                for old in ckpts[1:]:
                    pkl = old.with_name(re.sub(r"(ppo|sac)_(\d+)_steps\.zip$", r"\1_vecnormalize_\2_steps.pkl", old.name))
                    old.unlink(missing_ok=True)
                    if pkl.exists():
                        pkl.unlink(missing_ok=True)
                    removed += 1
            print(f"  Removed {removed} old checkpoint(s), kept newest in each run.")
            input("  Press Enter to continue...")
        elif act == "a":
            if ask("Delete ALL runs and checkpoints? Type 'yes' to confirm", "no").lower() == "yes":
                for r in runs:
                    shutil.rmtree(r, ignore_errors=True)
                if PRETRAINED_RUNS_DIR.exists():
                    shutil.rmtree(PRETRAINED_RUNS_DIR, ignore_errors=True)
                print("  All runs deleted.")
                input("  Press Enter to continue...")
                return


def record_flow(game_dir: str):
    ckpt = pick_checkpoint("all")
    if not ckpt:
        return
    cmd = [sys.executable, "scripts/record.py", str(ckpt), "--game-dir", game_dir]
    run_cmd(cmd, {"GOI_HEADLESS": None})


def tensorboard_flow():
    print("\n  Starting TensorBoard on http://localhost:6006 ...")
    run_cmd([sys.executable, "-m", "tensorboard.main", "--logdir", "runs"])


def smoke_test_flow(game_dir: str):
    run_cmd([sys.executable, "-m", "goi_env.client", "--game-dir", game_dir], {"GOI_HEADLESS": None})


def main():
    game_dir = detect_game_dir()
    while True:
        banner(game_dir)
        print("  TRAINING")
        print("    [1] Train a new model (runs\\<name>\\checkpoints)")
        print("    [2] Resume training from a checkpoint")
        print("    [3] Warm-start from a checkpoint (keep brain, new settings)")
        print("    [4] Train from Pretrained Model (runs\\pretrained\\<name>\\checkpoints)")
        print("    [5] Merge & train level specialists (combine runs into 1 model)")
        print("    [6] Auto-Pilot Trainer (auto-unstick, bridge, Go-Explore & merge)")
        print("\n  WATCH & EVALUATE (separate)")
        print("    [7] Watch / Evaluate YOUR trained models")
        print("    [8] Watch / Evaluate PRETRAINED models (base or fine-tuned)")
        print("    [9] Record video of a checkpoint")
        print("\n  TOOLS & CLEANUP")
        print("   [10] Manage / Delete runs & checkpoints")
        print("   [11] Open TensorBoard (training graphs)")
        print("   [12] Run game bridge smoke test")
        print("   [13] Change game folder path")
        print("    [0] Exit")
        print()
        choice = ask("Select an option", "1")

        if choice == "0":
            break
        elif choice == "10":
            manage_runs_flow()
            continue
        elif choice == "13":
            new_dir = ask("Enter path to folder containing GettingOverIt.exe", game_dir)
            if (Path(new_dir) / "GettingOverIt.exe").exists():
                game_dir = new_dir
            else:
                print("  Could not find GettingOverIt.exe in that folder.")
                input("  Press Enter to continue...")
            continue

        if not game_dir:
            print("  Game folder not found! Choose [13] to set it.")
            input("  Press Enter to continue...")
            continue

        if choice == "1":
            train_flow(game_dir)
        elif choice == "2":
            ckpt = pick_checkpoint("all")
            if ckpt:
                train_flow(game_dir, resume_ckpt=ckpt)
        elif choice == "3":
            ckpt = pick_checkpoint("all", include_archives=True)
            if ckpt:
                train_flow(game_dir, warm_ckpt=ckpt)
        elif choice == "4":
            train_flow(game_dir, from_pretrained=True)
        elif choice == "5":
            merge_flow(game_dir)
        elif choice == "6":
            autopilot_flow(game_dir)
        elif choice == "7":
            evaluate_flow(game_dir, scope="trained")
        elif choice == "8":
            pretrained_eval_flow(game_dir)
        elif choice == "9":
            record_flow(game_dir)
        elif choice == "11":
            tensorboard_flow()
        elif choice == "12":
            smoke_test_flow(game_dir)


if __name__ == "__main__":
    main()

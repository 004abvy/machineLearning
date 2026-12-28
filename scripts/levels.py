"""Named levels along the Getting Over It route and level-by-level curriculum tracker."""
import json
import math
import os
from pathlib import Path

LEVELS = [
    (0.0, 176.0, "Tutorial"),
    (176.0, 204.0, "Devils Chimney"),
    (204.0, 310.0, "Slide Skip"),
    (310.0, 385.0, "Furniture Land"),
    (385.0, 525.0, "Orange Hell"),
    (525.0, 630.0, "Anvil"),
    (630.0, 660.0, "Bucket"),
    (660.0, 735.0, "Ice Mountain"),
    (735.0, 760.0, "Radio Tower"),
    (760.0, 864.0, "Space"),
]

# Target IL glitchless WR par times (seconds) per level (1..10)
LEVEL_PAR_S = (8.17, 6.19, 4.89, 3.68, 4.33, 4.39, 4.68, 2.65, 2.81, 4.68)


def level_for(progress: float) -> tuple[int, str]:
    """Return (1-based level number, name) for a route progress value."""
    for i, (lo, hi, name) in enumerate(LEVELS, 1):
        if progress < hi or i == len(LEVELS):
            return i, name
    return len(LEVELS), LEVELS[-1][2]


class CurriculumTracker:
    """Tracks attempts on the current level and advances once >= clear_rate of recent attempts cross its goal."""

    def __init__(self, start_level: int = 1, clear_rate: float = 0.30, min_tries: int = 20, window: int = 30):
        self.idx = max(0, min(start_level - 1, len(LEVELS) - 1))
        self.clear_rate = clear_rate
        self.min_tries = min_tries
        self.window = window
        self.outcomes: list[int] = []
        self.completed = False

    @property
    def current(self) -> tuple[float, float, str]:
        return LEVELS[self.idx]

    @property
    def target_range(self) -> tuple[float, float] | None:
        if self.completed:
            return None
        lo, hi, _ = self.current
        return (lo, hi)

    def update(self, new_episodes: list[dict]) -> bool:
        """Record new episodes; return True if the curriculum advanced to a new level."""
        if self.completed or not new_episodes:
            return False
        lo, hi, name = self.current
        for ep in new_episodes:
            best = ep.get("best_progress", 0.0)
            from_bottom = ep.get("from_bottom", 1)
            # Count level attempts: all bottom tries at Level 1, or saved-start tries / bottom tries reaching lo
            if lo == 0.0 or not from_bottom or best >= lo:
                self.outcomes.append(1 if best >= hi else 0)
        self.outcomes = self.outcomes[-self.window:]
        if len(self.outcomes) >= self.min_tries and sum(self.outcomes) / len(self.outcomes) >= self.clear_rate:
            print(f"\n*** LEVEL UP! Cleared Level {self.idx + 1}/{len(LEVELS)}: {name} (>= {hi:.0f}m) ***", flush=True)
            self.outcomes = []
            if self.idx + 1 < len(LEVELS):
                self.idx += 1
                nlo, nhi, nname = self.current
                print(f"*** Now training Level {self.idx + 1}/{len(LEVELS)}: {nname} ({nlo:.0f}m -> {nhi:.0f}m) ***\n", flush=True)
            else:
                self.completed = True
                print("*** ALL LEVELS CLEARED! Switching to full-route training! ***\n", flush=True)
            return True
        return False

    def status_line(self, bottom_mean: float | None = None, record: float | None = None) -> str:
        if self.completed:
            base = f"[Level {len(LEVELS)}/{len(LEVELS)} CLEARED - Full Route]"
        else:
            lo, hi, name = self.current
            clears = sum(self.outcomes)
            n = len(self.outcomes)
            pct = (100.0 * clears / n) if n else 0.0
            base = f"[Level {self.idx + 1}/{len(LEVELS)}: {name} ({lo:.0f}->{hi:.0f}m) | Clears: {clears}/{n} ({pct:.0f}%, need {self.clear_rate:.0%})]"
        parts = [base]
        if bottom_mean is not None:
            _, bname = level_for(bottom_mean)
            parts.append(f"Bottom mean: {bottom_mean:.1f}m ({bname})")
        if record is not None and record > -1e9:
            rlvl, rname = level_for(record)
            parts.append(f"Record: {record:.1f}m (Lv{rlvl} {rname})")
        return " | ".join(parts)


def _level_short(lvl: int) -> str:
    lname = LEVELS[lvl - 1][2] if 1 <= lvl <= len(LEVELS) else f"Lv{lvl}"
    return lname.split("&")[0].strip()[:12]


def format_eval_levels(bests: list[float]) -> str:
    """Summarize per-level pass rate across bottom-start evaluation episodes."""
    if not bests:
        return ""
    parts = []
    for lvl, (lo, hi, _) in enumerate(LEVELS, 1):
        attempts = [b for b in bests if b >= lo]
        if not attempts:
            break
        passes = sum(1 for b in attempts if b >= hi)
        parts.append(f"Lv{lvl} {_level_short(lvl)}: {passes}/{len(attempts)} ({100 * passes // len(attempts)}%)")
    return "level pass rate: " + " | ".join(parts) if parts else ""


def summarize_levels(episodes: list[dict], k: int, logger=None) -> tuple[str, dict[int, dict]]:
    """Compute per-level stats & terminal table from full-level attempts (excluding late mid-level hops)."""
    by_lvl: dict[int, list[float]] = {}
    attempts: dict[int, int] = {}
    passes: dict[int, int] = {}

    for ep in episodes:
        splits = ep.get("lvl_splits") or {}
        norm_splits = {int(lv): steps for lv, steps in splits.items()}
        best = float(ep.get("best_progress", 0.0))
        has_start = "start_p" in ep
        start_p = float(ep["start_p"]) if has_start else (0.0 if ep.get("from_bottom", 1) else -1.0)
        for lvl, (lo, hi, _) in enumerate(LEVELS, 1):
            # Ignore late mid-level saved/demo starts (>25% past lo) so short hops don't inflate pass % or speed
            entry_cap = lo + 0.25 * (hi - lo)
            full_entry = (start_p >= 0.0 and start_p <= entry_cap)
            if not full_entry and start_p >= 0.0:
                continue
            cleared = (lvl in norm_splits) or (full_entry and best >= hi)
            attempted = (
                (full_entry and (start_p >= lo or best >= lo or lvl in norm_splits))
                or (start_p < 0.0 and lvl in norm_splits)
            )
            if attempted:
                attempts[lvl] = attempts.get(lvl, 0) + 1
                if cleared:
                    passes[lvl] = passes.get(lvl, 0) + 1
                    if lvl in norm_splits:
                        by_lvl.setdefault(lvl, []).append(norm_splits[lvl] * k / 120.0)

    lvls = sorted(set(by_lvl) | set(attempts))
    if not lvls:
        return "", {}
    headers, times, counts, pcts = [], [], [], []
    stats: dict[int, dict] = {}
    for lvl in lvls:
        short = _level_short(lvl)
        avg_s = (sum(by_lvl[lvl]) / len(by_lvl[lvl])) if lvl in by_lvl else None
        if avg_s is not None and logger is not None:
            logger.record(f"levels/lv{lvl:02d}_{short}_s", round(avg_s, 2))
        att = attempts.get(lvl, 0)
        pas = passes.get(lvl, len(by_lvl.get(lvl, ())))
        if att > 0:
            pct = 100.0 * pas / att
            if logger is not None:
                logger.record(f"levels/lv{lvl:02d}_{short}_pct", round(pct, 1))
            clear_txt = f"{pas}/{att}"
            pct_txt = f"{pct:.0f}%"
        else:
            pct = None
            clear_txt = f"{len(by_lvl.get(lvl, ()))}x"
            pct_txt = "-"
        stats[lvl] = {
            "avg_s": round(avg_s, 2) if avg_s is not None else None,
            "clears": pas,
            "attempts": att,
            "pct": round(pct, 1) if pct is not None else None,
        }
        time_txt = f"{avg_s:.1f}" if avg_s is not None else "-"
        col = f"Lv{lvl} {short}"
        w = max(len(col), len(clear_txt), 8)
        headers.append(f"{col:^{w}s}")
        times.append(f"{time_txt:^{w}s}")
        counts.append(f"{clear_txt:^{w}s}")
        pcts.append(f"{pct_txt:^{w}s}")
    hdr = "| " + " | ".join(headers) + " |"
    sep = "-" * len(hdr)
    table = (
        f"{sep}\n{hdr}\n"
        f"| " + " | ".join(times) + " | (avg s)\n"
        f"| " + " | ".join(counts) + " | (clears)\n"
        f"| " + " | ".join(pcts) + f" | (pass %)\n{sep}"
    )
    return table, stats


def log_level_times(episodes: list[dict], k: int, logger) -> str:
    """Log per-level average clear times and pass percentages, returning a column-wise terminal table."""
    return summarize_levels(episodes, k, logger)[0]


def summarize_real_levels(episodes: list[dict], k: int) -> dict[int, dict]:
    """Compute per-level stats strictly on real bottom non-rewind episodes (matching evaluate.py)."""
    real_eps = [ep for ep in episodes if ep.get("from_bottom", 1) and not ep.get("rewinds", 0)]
    return summarize_levels(real_eps, k, logger=None)[1] if real_eps else {}


def write_live_status(run_dir: str | Path | None, payload: dict) -> None:
    """Atomically write run_dir/live_status.json for autopilot and external monitors."""
    if not run_dir:
        return
    p = Path(run_dir) / "live_status.json"
    tmp = Path(run_dir) / "live_status.json.tmp"
    try:
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


class AdaptiveController:
    """Auto-adjusts PPO learning rate and exploration std when KL early stopping clips updates or progress stalls."""

    def __init__(self, model, min_lr_scale: float = 0.15, max_lr_scale: float = 1.6):
        self.base_schedule = model.lr_schedule
        self.lr_scale = 1.0
        self.min_lr_scale = min_lr_scale
        self.max_lr_scale = max_lr_scale
        self.kl_streak = 0
        self.low_kl_streak = 0
        self.last_record = -math.inf
        self.prev_updates = int(getattr(model, "_n_updates", 0))
        model.lr_schedule = lambda rem: max(1e-5, float(self.base_schedule(rem)) * self.lr_scale)

    def before_train(self, model) -> None:
        self.prev_updates = int(getattr(model, "_n_updates", 0))

    def after_train(self, model, record: float, min_std: float | None = None) -> dict:
        import torch

        du = int(getattr(model, "_n_updates", 0)) - self.prev_updates
        approx_kl = float(model.logger.name_to_value.get("train/approx_kl", 0.0)) if hasattr(model, "logger") else 0.0
        n_epochs = int(getattr(model, "n_epochs", 10))
        target_kl = getattr(model, "target_kl", None)
        cur_std = (
            float(torch.exp(model.policy.log_std.detach().mean()).item())
            if hasattr(model.policy, "log_std")
            else None
        )

        # Rule 1: KL limit clipped >=50% of epochs or approx_kl stayed well above target_kl -> back off LR
        if du <= max(4, n_epochs // 2) or (target_kl and approx_kl > 1.35 * float(target_kl)):
            self.kl_streak += 1
        else:
            self.kl_streak = 0
        if self.kl_streak >= 3 and self.lr_scale > self.min_lr_scale:
            self.lr_scale = max(self.min_lr_scale, self.lr_scale * 0.70)
            self.kl_streak = 0
            cur_lr = float(model.lr_schedule(getattr(model, "_current_progress_remaining", 1.0)))
            print(f"[Auto-Adapt] Repeated KL early stopping -> lowered LR scale to {self.lr_scale:.2f}x ({cur_lr:.2e})", flush=True)

        # Rule 2: Full epochs running at tiny KL with no new record -> nudge LR & exploration std up gently
        stalled = record <= self.last_record + 0.5
        if record > self.last_record:
            self.last_record = record
        if stalled and du >= max(6, n_epochs - 2) and approx_kl < 0.0025:
            self.low_kl_streak += 1
        else:
            self.low_kl_streak = 0

        if self.low_kl_streak >= 8:
            self.low_kl_streak = 0
            changed = False
            if self.lr_scale < self.max_lr_scale:
                self.lr_scale = min(self.max_lr_scale, self.lr_scale * 1.25)
                changed = True
            if cur_std is not None and cur_std < 0.28 and hasattr(model.policy, "log_std"):
                target_std = min(0.32, max(cur_std * 1.35, min_std or 0.15))
                with torch.no_grad():
                    model.policy.log_std.clamp_(min=math.log(target_std))
                changed = True
            if changed:
                print(f"[Auto-Adapt] Low-KL plateau (kl={approx_kl:.4f}) -> nudged LR scale to {self.lr_scale:.2f}x", flush=True)

        return {"lr_scale": round(self.lr_scale, 3), "du": du, "kl_streak": self.kl_streak}

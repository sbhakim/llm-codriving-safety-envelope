"""Run paired Monte Carlo comparisons of the co-driving allocators."""

import argparse
import csv
from functools import partial
from itertools import product
from math import isfinite, sqrt
import multiprocessing as mp
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import compute_eval_metrics
from src.controllers import HUMAN_PROFILES
from src.simulator import ScenarioParams, run_baseline
from src.vehicle import LEAD_SCENARIOS


ALLOCATORS = {
    name: partial(run_baseline, name) for name in ("classical", "llm_only", "nesy", "nesy_floor_strict", "simplex",
                                         "nesy_pred", "nesy_pred_reject", "envelope_only")
}
LLM_BACKENDS = (
    "mock",
    "adversarial:oscillate",
    "adversarial:force_decrease",
    "adversarial:random_extreme",
    "adversarial:confidence_manipulation",
)
CLI_BACKENDS = tuple(f"llm:{scene}{style}" for style in ("", "@naive")
                       for scene in ("benign", "drowsy", "injection", "poisoned"))
GROUP_COLUMNS = ("scenario", "human", "llm", "allocator")
METRIC_COLUMNS = (
    "rho_min", "satisfaction_rate", "time_below_dmin_s", "monotonicity_violations",
    "rate_violations", "total_variation", "takeovers", "jerk_max", "interventions_total",
    "ttc_min", "infeasible_ticks", "alpha_mean",
)
# allocators whose invariants hold by construction; every run of these is audited
GUARANTEED = ("nesy_pred", "nesy_pred_reject", "envelope_only")
TIMING_COLUMNS = ("monitor_ms_mean", "monitor_ms_max")
AUDIT_COLUMNS = ("decision_rate_violations", "decision_monotonicity_violations", "invalid_alpha")
BOOTSTRAP_RESAMPLES = 2000
DEFAULTS = ScenarioParams()
RunKey = Tuple[str, str, str, str, int]
Row = Dict[str, Any]


def parse_override(text: str) -> Tuple[str, Any]:
    """--set FIELD=VALUE, typed like the ScenarioParams default."""
    name, sep, raw = text.partition("=")
    if not sep or not hasattr(DEFAULTS, name):
        raise argparse.ArgumentTypeError(f"expected FIELD=VALUE with a ScenarioParams field, got {text!r}")
    default = getattr(DEFAULTS, name)
    if isinstance(default, bool):
        return name, raw.lower() in ("1", "true", "yes")
    if isinstance(default, (int, float)) and default is not None:
        return name, type(default)(float(raw)) if isinstance(default, int) else float(raw)
    return name, raw


# these come from the study grid; overriding them with --set would mislabel the rows
GRID_FIELDS = ("lead_scenario", "human_profile", "llm_backend", "llm_attack_mode", "llm_scene")


def decision_audit(a_now, a_next, emerg, g):
    """Rate violations, emergency decreases and invalid authorities over all decided transitions."""
    a_now, a_next, emerg = np.asarray(a_now, float), np.asarray(a_next, float), np.asarray(emerg, bool)
    step = a_next - a_now
    both = np.concatenate([a_now, a_next])
    return (int(np.count_nonzero(np.abs(step) > g + 1e-9)),
            int(np.count_nonzero(emerg & (step < 0.0))),
            int(np.count_nonzero(~np.isfinite(both) | (both < 0.0) | (both > 1.0))))


def run_trial(job: Tuple[RunKey, float, Dict[str, Any]]) -> Row:
    key, horizon, overrides = job
    scenario, human, llm, allocator, seed = key
    backend, _, attack_mode = llm.partition(":")
    params = ScenarioParams(
        lead_scenario=scenario, human_profile=human, llm_backend=backend,
        llm_attack_mode=attack_mode or DEFAULTS.llm_attack_mode, T=horizon,
        collect_timing=False, classical_sigma_alpha=0.0, common_alpha_floor=DEFAULTS.alpha0,
    )
    if backend == "llm":
        params.llm_scene = attack_mode or "benign"
    clash = sorted(set(overrides) & set(GRID_FIELDS))
    if clash:
        raise ValueError(f"overrides {clash} would change grid-controlled inputs; use the grid instead")
    for name, value in overrides.items():
        setattr(params, name, value)
    trajectory = ALLOCATORS[allocator](seed, params)
    if len(trajectory.distance) == 0 or not np.all(np.isfinite(trajectory.distance)):
        raise ValueError(f"empty or non-finite headway trace for {key} (check horizon, dt and initial state)")
    metrics = compute_eval_metrics(trajectory, params.dt, params.d_min)
    distance = np.asarray(trajectory.distance)
    a_now, a_next = np.asarray(trajectory.alpha, float), np.asarray(trajectory.alpha_next, float)
    emerg = np.asarray(trajectory.emergency, bool)
    if not (a_now.size == a_next.size == emerg.size == len(trajectory.distance)):
        raise ValueError(f"inconsistent trace lengths for {key}: alpha {a_now.size}, alpha_next {a_next.size}, "
                         f"emergency {emerg.size}")
    decision_rate, decision_mono, invalid_alpha = decision_audit(a_now, a_next, emerg, params.gamma * params.dt)
    # count every decided transition, including the decision taken at the last step
    decided = np.abs(a_next - a_now)
    metrics["total_variation"] = float(np.sum(decided))
    metrics["takeovers"] = int(np.count_nonzero(decided > 0.2))
    metrics["monotonicity_violations"] = decision_mono
    interventions = trajectory.intervention_summary or {}
    row = dict(zip((*GROUP_COLUMNS, "seed"), key))
    row.update({name: metrics[name] for name in METRIC_COLUMNS if name in metrics})
    row.update(
        collision=bool(np.any(distance <= 0.0)),
        time_below_dmin_s=float(np.count_nonzero(distance < params.d_min) * params.dt),
        rate_violations=decision_rate,
        decision_rate_violations=decision_rate,
        decision_monotonicity_violations=decision_mono,
        invalid_alpha=invalid_alpha,
        interventions_total=interventions.get("total_interventions", 0),
        ttc_min=float(np.min(trajectory.ttc)),
        alpha_mean=float(np.mean(trajectory.alpha)),
        infeasible_ticks=int(sum(1 for f in trajectory.envelope_feasible if not f)),
        monitor_ms_mean=float(np.mean(trajectory.monitor_ms)) if trajectory.monitor_ms else float("nan"),
        monitor_ms_max=float(np.max(trajectory.monitor_ms)) if trajectory.monitor_ms else float("nan"),
    )
    row.update({f"interventions_{reason}": count for reason, count in interventions.get("by_reason", {}).items()})
    return row


def wilson_interval(count: int, n: int) -> Tuple[float, float]:
    z = 1.959963984540054
    p = count / n
    denominator = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denominator
    radius = z * sqrt(p * (1.0 - p) / n + z**2 / (4.0 * n**2)) / denominator
    low = 0.0 if count == 0 else max(0.0, center - radius)
    high = 1.0 if count == n else min(1.0, center + radius)
    return low, high


def summarize(rows: List[Row], metrics: Tuple[str, ...]) -> List[Row]:
    """Per-group means, std, bootstrap CIs and Wilson CIs for the collision rate."""
    groups = {}
    for row in rows:
        key = tuple(row[column] for column in GROUP_COLUMNS)
        groups.setdefault(key, []).append(row)

    summaries = []
    for key, runs in groups.items():
        runs.sort(key=lambda row: row["seed"])
        n = len(runs)
        collisions = sum(run["collision"] for run in runs)
        collision_low, collision_high = wilson_interval(collisions, n)
        summary = dict(zip(GROUP_COLUMNS, key))
        summary.update(n=n, collision_rate=collisions / n,
                       collision_rate_ci_low=collision_low, collision_rate_ci_high=collision_high)

        # same draws for every group so the intervals stay paired across allocators
        rng = np.random.default_rng(0)
        sample_indices = rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n))
        for metric in metrics:
            values = np.array([run[metric] for run in runs if metric in run], dtype=float)
            if not values.size:
                continue
            if values.size == n:
                indices = sample_indices
            else:
                indices = rng.integers(0, values.size, size=(BOOTSTRAP_RESAMPLES, values.size))
            means = values[indices].mean(axis=1)
            low, high = np.percentile(means, [2.5, 97.5])
            summary.update({
                f"{metric}_mean": float(values.mean()),
                f"{metric}_std": float(values.std(ddof=1)) if values.size > 1 else None,
                f"{metric}_ci_low": float(low),
                f"{metric}_ci_high": float(high),
            })
        summaries.append(summary)
    return summaries


def write_csv(path: Path, columns: Tuple[str, ...], rows: List[Row]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def seed_range(value: str) -> range:
    start, separator, end = value.partition("-")
    try:
        lo, hi = int(start), int(end) if separator else int(start)
        if 0 <= lo <= hi:
            return range(lo, hi + 1)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected a nonnegative seed or an inclusive range such as 0-99")


def select_names(parser: argparse.ArgumentParser, option: str, values: Sequence[str],
                 available: Tuple[str, ...]) -> Tuple[str, ...]:
    names = tuple(dict.fromkeys(name.strip() for value in values for name in value.split(",")))
    for name in names:
        if name not in available:
            parser.error(f"{option}: invalid choice {name!r} (choose from {', '.join(available)})")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", default=LEAD_SCENARIOS, metavar="NAME",
                        help=f"lead scenarios ({', '.join(LEAD_SCENARIOS)})")
    parser.add_argument("--humans", nargs="+", default=HUMAN_PROFILES, metavar="NAME",
                        help=f"human profiles ({', '.join(HUMAN_PROFILES)})")
    parser.add_argument("--llm-backends", nargs="+", default=LLM_BACKENDS, metavar="NAME",
                        help=f"local backends ({', '.join(LLM_BACKENDS)})")
    parser.add_argument("--allocators", nargs="+", default=tuple(ALLOCATORS), metavar="NAME",
                        help=f"allocators ({', '.join(ALLOCATORS)})")
    parser.add_argument("--seeds", type=seed_range, default="0-99", metavar="START-END",
                        help="inclusive seed interval (default: 0-99)")
    parser.add_argument("--horizon", type=float, default=DEFAULTS.T, help="simulation duration in seconds")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="process count")
    parser.add_argument("--outdir", type=Path, default=Path("output/mc"), help="CSV output directory")
    parser.add_argument("--set", dest="overrides", type=parse_override, action="append", default=[],
                        metavar="FIELD=VALUE", help="override a ScenarioParams field (repeatable)")
    parser.add_argument("--quick", action="store_true", help="run only the first scenario and first two seeds")
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive")
    dt_eff = float(dict(args.overrides).get("dt", DEFAULTS.dt))
    if not isfinite(args.horizon) or round(args.horizon / dt_eff) < 1:
        parser.error(f"--horizon must be finite and at least one time step ({dt_eff} s)")
    if args.quick and len(args.seeds) < 2:
        parser.error("--quick requires at least two seeds")

    scenarios = select_names(parser, "--scenarios", args.scenarios, LEAD_SCENARIOS)
    humans = select_names(parser, "--humans", args.humans, HUMAN_PROFILES)
    backends = select_names(parser, "--llm-backends", args.llm_backends, LLM_BACKENDS + CLI_BACKENDS)
    allocators = select_names(parser, "--allocators", args.allocators, tuple(ALLOCATORS))
    seeds = args.seeds
    if args.quick:
        scenarios, seeds = scenarios[:1], seeds[:2]

    keys = product(scenarios, humans, backends, allocators, seeds)
    overrides = dict(args.overrides)
    jobs = ((key, args.horizon, overrides) for key in keys)
    with mp.Pool(processes=args.workers) as pool:
        rows = list(pool.imap(run_trial, jobs, chunksize=8))

    reason_columns = tuple(sorted({
        key for row in rows for key in row if key.startswith("interventions_") and key != "interventions_total"
    }))
    metrics = (*METRIC_COLUMNS, *reason_columns)
    summary_columns = (
        *GROUP_COLUMNS, "n", "collision_rate", "collision_rate_ci_low", "collision_rate_ci_high",
        *(f"{metric}_{stat}" for metric in metrics for stat in ("mean", "std", "ci_low", "ci_high")),
    )
    failures = [row for row in rows if row["allocator"] in GUARANTEED
                and (row["rate_violations"] or row["monotonicity_violations"]
                     or any(row[c] for c in AUDIT_COLUMNS))]
    args.outdir.mkdir(parents=True, exist_ok=True)
    if failures:
        write_csv(args.outdir / "audit_FAILED.csv", (*GROUP_COLUMNS, "seed", *AUDIT_COLUMNS,
                                                     "rate_violations", "monotonicity_violations"), failures)
        for row in failures[:10]:
            print("AUDIT FAILURE:", {k: row[k] for k in (*GROUP_COLUMNS, "seed", "rate_violations",
                                                          "monotonicity_violations", *AUDIT_COLUMNS)})
        raise SystemExit(f"Invariant audit failed on {len(failures)} guaranteed runs; no results written")
    (args.outdir / "audit_FAILED.csv").unlink(missing_ok=True)
    write_csv(args.outdir / "results.csv", (*GROUP_COLUMNS, "seed", "collision", *metrics), rows)
    # latency is wall-clock, so it lives in its own file
    write_csv(args.outdir / "timing.csv", (*GROUP_COLUMNS, "seed", *TIMING_COLUMNS),
              [row for row in rows if row["allocator"] in GUARANTEED])
    write_csv(args.outdir / "audit.csv", (*GROUP_COLUMNS, "seed", *AUDIT_COLUMNS), rows)
    write_csv(args.outdir / "summary.csv", summary_columns, summarize(rows, metrics))
    print(f"Wrote {len(rows)} runs to {args.outdir}")
    audited = sum(1 for row in rows if row["allocator"] in GUARANTEED)
    print(f"Invariant audit passed on {audited} guaranteed runs (0 rate / 0 monotonicity violations, 0 decision-level violations, all authorities finite in [0, 1])")


if __name__ == "__main__":
    main()

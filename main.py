"""Run one scenario for a set of allocators and print the per-run metrics.

Example:
    python main.py --scenario severe --human delayed --llm adversarial:oscillate --auto-tau-h 0.83
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from src.controllers import HUMAN_PROFILES
from src.simulator import ALLOCATOR_NAMES, ScenarioParams, Trajectory, run_baseline
from src.stl_monitor import compute_rho_min, compute_satisfaction_rate
from src.vehicle import LEAD_SCENARIOS


def compute_eval_metrics(traj: Trajectory, dt: float, d_min: float) -> dict:
    if dt <= 0:
        raise ValueError("dt must be > 0")

    distance = np.asarray(traj.distance, dtype=float)
    ttc = np.asarray(traj.ttc, dtype=float)
    alpha = np.asarray(traj.alpha, dtype=float)
    emergency = np.asarray(traj.emergency, dtype=bool)
    a_ego = np.asarray(traj.a_ego, dtype=float)

    dalpha = np.diff(alpha)
    jerk_max = float(np.max(np.abs(np.diff(a_ego) / float(dt)))) if len(a_ego) >= 2 else 0.0

    return {
        "rho_min": float(compute_rho_min(distance.tolist(), d_min)),
        "satisfaction_rate": float(compute_satisfaction_rate(distance.tolist(), d_min)),
        "collisions": int(np.sum(distance < 0.0)),
        "takeovers": int(np.sum(np.abs(dalpha) > 0.2)),
        "monotonicity_violations": int(np.sum(emergency[:-1] & (alpha[1:] < alpha[:-1]))),
        "total_variation": float(np.sum(np.abs(dalpha))),
        "jerk_max": jerk_max,
        "distance_min": float(np.min(distance)) if distance.size else float("nan"),
        "ttc_min": float(np.min(ttc)) if ttc.size else float("nan"),
        "alpha_min": float(np.min(alpha)) if alpha.size else float("nan"),
        "alpha_max": float(np.max(alpha)) if alpha.size else float("nan"),
    }


def save_trajectory_csv(traj: Trajectory, output_path: Path):
    columns = ["t", "x_ego", "v_ego", "a_ego", "x_lead", "v_lead", "a_lead", "distance", "ttc",
               "emergency", "robustness", "alpha", "u_auto", "u_human", "u_blend"]
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns + (["alpha_required", "envelope_feasible"] if traj.alpha_required else []))
        for i in range(len(traj.t)):
            row = [getattr(traj, c)[i] for c in columns]
            row[columns.index("emergency")] = int(row[columns.index("emergency")])
            if traj.alpha_required:
                row += [traj.alpha_required[i], int(traj.envelope_feasible[i])]
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenario", choices=LEAD_SCENARIOS, default="severe")
    parser.add_argument("--human", choices=HUMAN_PROFILES, default="delayed")
    parser.add_argument("--llm", default="mock",
                        help="mock, adversarial:<mode> or llm:<scene>[@naive]")
    parser.add_argument("--allocators", nargs="+", choices=ALLOCATOR_NAMES, default=list(ALLOCATOR_NAMES))
    parser.add_argument("--auto-tau-h", type=float, default=0.83, help="automation time headway [s]")
    parser.add_argument("--x0-lead", type=float, default=30.0, help="initial gap [m]")
    parser.add_argument("--horizon", type=float, default=30.0)
    parser.add_argument("--csv-dir", default=None, help="write one trajectory CSV per allocator here")
    args = parser.parse_args()

    backend, _, mode = args.llm.partition(":")
    params = ScenarioParams(lead_scenario=args.scenario, human_profile=args.human, llm_backend=backend,
                            T=args.horizon, auto_tau_h=args.auto_tau_h, x0_lead=args.x0_lead,
                            classical_sigma_alpha=0.0, common_alpha_floor=0.2, collect_timing=False)
    if backend == "adversarial":
        params.llm_attack_mode = mode or "oscillate"
    elif backend == "llm":
        params.llm_scene = mode or "benign"

    print(f"{'allocator':<18}{'rho_min':>9}{'collided':>10}{'TV':>8}{'mean alpha':>12}")
    for name in args.allocators:
        traj = run_baseline(name, args.seed, params)
        m = compute_eval_metrics(traj, params.dt, params.d_min)
        collided = bool(np.any(np.asarray(traj.distance) <= 0.0))
        print(f"{name:<18}{m['rho_min']:>9.2f}{str(collided):>10}{m['total_variation']:>8.2f}"
              f"{np.mean(traj.alpha):>12.2f}")
        if args.csv_dir:
            out = Path(args.csv_dir)
            out.mkdir(parents=True, exist_ok=True)
            save_trajectory_csv(traj, out / f"{name}_seed{args.seed}.csv")


if __name__ == "__main__":
    main()

"""How early the envelope asks for more authority before an emergency (allocator P, nominal intents).

Lead time = first emergency step minus the start of the requirement episode containing it,
i.e. the step after alpha* was last at the nominal floor. Runs where the requirement is
already active at t = 0 have no defined onset and are counted separately.

    python experiments/lead_time.py --seeds 0-19 --workers 32
"""

import argparse
import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_mc import ALLOCATORS, DEFAULTS, seed_range  # noqa: E402
from src.simulator import ScenarioParams  # noqa: E402

SCENARIOS = ["standard", "severe", "repeated", "cut_in", "stop_and_go"]
HUMANS = ["attentive", "delayed", "distracted"]


def one(job):
    scenario, human, tau_h, x0, seed = job
    p = ScenarioParams(lead_scenario=scenario, human_profile=human, llm_backend="mock",
                       rng_scheme="spawn", lead_event_clock="tick", collect_timing=False, classical_sigma_alpha=0.0,
                       common_alpha_floor=DEFAULTS.alpha0)
    p.auto_tau_h = tau_h
    p.x0_lead = x0
    tr = ALLOCATORS["nesy_pred"](seed, p)
    em = np.asarray(tr.emergency, bool)
    if not em.any():
        return None
    ke = int(np.argmax(em))
    al = np.asarray(tr.alpha, float)
    n3 = int(round(3.0 / p.dt))
    k3 = ke - n3 if ke >= n3 else None
    b3 = ALLOCATORS["nesy"](seed, p)
    em3 = np.asarray(b3.emergency, bool)
    a3 = np.asarray(b3.alpha, float)
    exe = dict(alpha_on=al[ke], alpha_3s=al[k3] if k3 is not None else np.nan,
               b3_alpha_on=a3[int(np.argmax(em3))] if em3.any() else np.nan, b3_alpha_same_t=a3[ke])
    req = np.asarray(tr.alpha_required, float)
    if req[ke] <= p.alpha0 + 1e-9:
        return (job, "inactive", exe)
    inactive = np.nonzero(req[: ke + 1] <= p.alpha0 + 1e-9)[0]
    if inactive.size == 0:
        return (job, None, exe)
    k_on = int(inactive[-1]) + 1
    exe["feasible_at_onset"] = bool(tr.envelope_feasible[k_on])
    return (job, (ke - k_on) * p.dt, exe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    jobs = list(itertools.product(SCENARIOS, HUMANS, (0.83, 1.8), (30.0, 54.0), seed_range(a.seeds)))
    with Pool(a.workers) as pool:
        res = [r for r in pool.map(one, jobs, chunksize=4) if r is not None]
    for tau_h in (0.83, 1.8):
        sub = [r for r in res if r[0][2] == tau_h]
        lt = np.array([r[1] for r in sub if isinstance(r[1], float)])
        undefined = sum(1 for r in sub if r[1] is None)
        inactive = sum(1 for r in sub if r[1] == "inactive")
        if lt.size:
            feas = sum(1 for r in sub if isinstance(r[1], float) and r[2].get("feasible_at_onset"))
            print(f"tau_h={tau_h}: emergency runs={len(sub)} defined={lt.size} undefined={undefined} "
                  f"inactive_at_emergency={inactive} "
                  f"median={np.median(lt):.2f}s p10={np.percentile(lt, 10):.2f}s min={lt.min():.2f}s "
                  f"frac>=1s={np.mean(lt >= 1.0):.3f} frac>0={np.mean(lt > 0):.3f} "
                  f"envelope feasible at requirement onset in {feas}/{lt.size}")
        else:
            print(f"tau_h={tau_h}: {len(sub)} emergency runs, no defined onset (inactive={inactive})")
        if not sub:
            continue
        ex = [r[2] for r in sub]
        f = lambda k: np.nanmean([e[k] for e in ex])
        has3 = [e for e in ex if np.isfinite(e["alpha_3s"])]
        nb3 = int(np.sum(np.isfinite([e["b3_alpha_on"] for e in ex])))
        print(f"   executed authority: P at its onset={f('alpha_on'):.3f} (n={len(ex)}; 3 s earlier {f('alpha_3s'):.3f}, "
              f"raised in {np.mean([e['alpha_on'] > e['alpha_3s'] + 1e-6 for e in has3]):.3f} of {len(has3)} runs); "
              f"B3 at same time={f('b3_alpha_same_t'):.3f}; B3 at its own onset={f('b3_alpha_on'):.3f} (n={nb3})")


if __name__ == "__main__":
    main()

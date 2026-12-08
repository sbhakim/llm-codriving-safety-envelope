# Predictive Safety Envelopes for LLM-Advised Co-Driving

Code for the paper *Predictive Safety Envelopes for LLM-Advised Authority Allocation in
Human-Automation Co-Driving*.

<p align="center">
  <img src="assets/overview.svg" alt="The LLM suggests an authority change, the safety monitor looks 5 s ahead and clips the suggestion, and the car blends the driver and the automation" width="100%">
</p>

A human driver and a car-following automation share one longitudinal command,
`u = alpha * u_auto + (1 - alpha) * u_human`. An LLM suggests how `alpha` should change, but it
never sets `alpha` itself. A symbolic monitor does that, in two steps:

1. It rolls the blended loop forward for a grid of target authorities, each reached by a ramp at
   the maximum allowed rate, and finds the smallest target that keeps the headway above `d_min`
   over the horizon. This is the required authority `alpha*`.
2. It clips the LLM's proposal into an interval that always respects the rate bound, never lets
   authority drop during an emergency, and moves toward `alpha*` early instead of jumping to a
   floor once the hazard is already there.

If no target is predicted safe, the monitor takes the one with the smallest predicted violation
instead of assuming that more automation is always safer.

This extends our earlier reactive monitor
([neuro-symbolic-driving](https://github.com/sbhakim/neuro-symbolic-driving), ISIE 2026), which
appears here as baseline B3.

**Main finding.** Over 240,000 paired Monte Carlo runs (five scenarios, three driver profiles,
five nominal or adversarial intent generators), the envelope cuts collisions from 4.7% with our
earlier monitor to 0.51% (0.08% with rejection) under an aggressive automation controller, and
removes every headway violation under a conservative one. No run of the proposed monitor breaks
the rate bound or emergency monotonicity. The runs also show that giving the automation more
authority is not always the safer choice.

## Repository layout

```
src/          vehicle model, controllers, intents, baselines, the envelope, the simulator
experiments/  Monte Carlo runner, study configs, lead-time measurement, LLM precompute
tests/        unit and integration tests
main.py       one scenario, every allocator, printed side by side
```

| File | What it does |
|---|---|
| `src/vehicle.py` | point-mass dynamics, TTC and the five lead scenarios |
| `src/controllers.py` | PD automation and the IDM driver profiles (attentive, delayed, distracted) |
| `src/stl_monitor.py` | headway robustness helpers |
| `src/llm_interface.py` | intent schema, nominal and scripted adversarial intent generators |
| `src/authority_allocator.py` | baselines B1 to B5 |
| `src/predictive_monitor.py` | the envelope and the projection (P, R, E) |
| `src/cli_llm.py` | real-LLM intents through a command-line client, cached on disk |
| `src/simulator.py` | closed-loop simulation of one allocator |
| `experiments/run_mc.py` | paired runs over a grid, with an invariant check on every run |
| `experiments/run_study.py` | runs a study from a JSON config in `experiments/configs/` |
| `experiments/lead_time.py` | how early the requirement rises before an emergency |
| `experiments/llm_precompute.py` | collects the LLM answers for every grid state |

The allocators go by these names in the code:

| Paper | Code | |
|---|---|---|
| B1 | `classical` | TTC and distance thresholds |
| B2 | `llm_only` | LLM intent applied without a monitor |
| B3 | `nesy` | our earlier reactive floor monitor |
| B4 | `simplex` | full automation in an emergency, the LLM otherwise |
| B5 | `nesy_floor_strict` | B3 with strict emergency floors |
| P | `nesy_pred` | predictive envelope, projecting the proposal |
| R | `nesy_pred_reject` | predictive envelope, rejecting proposals outside the interval |
| E | `envelope_only` | follows `alpha*` with no LLM at all |

## Setup

Python 3.9 or newer. NumPy is the only runtime dependency, and everything runs on the CPU.

```bash
pip install -r requirements.txt
pytest -q
```

The tests take about 15 seconds.

## Quick try

```bash
python main.py --scenario severe --human delayed --llm adversarial:oscillate
```

This prints the minimum robustness, collision flag, total variation and mean authority of each
allocator for one seed. Add `--csv-dir out/` to save the trajectories, or `--help` for the other
options.

## Reproducing the results

```bash
for c in main ablation_horizon ablation_lead_delta ablation_infeasible; do
  python experiments/run_study.py --config experiments/configs/$c.json --workers 64
done
python experiments/lead_time.py --seeds 0-19 --workers 48
```

The main study is 240,000 runs and takes about 25 minutes on 64 cores; `--dry-run` prints the
size of a study without running it. Before anything is written, `run_mc.py` checks every run of
P, R and E for rate and monotonicity violations and stops if it finds one. Runs are deterministic
for a given seed apart from wall-clock latency, and every allocator sees the same noise, driver
distraction times and lead script, so comparisons are paired.

Outputs go to `output/studies/<study>/<variant>/`:

| File | Contents |
|---|---|
| `results.csv` | one row per run: robustness, collision, takeovers, total variation, mean authority and more |
| `summary.csv` | per-allocator means with bootstrap intervals and the collision rate |
| `audit.csv` | rate and monotonicity violations of every decision, which must all be zero |
| `timing.csv` | mean and maximum monitor latency per run |

A study that already exists is left alone unless you pass `--overwrite`, and even then it is moved
aside rather than deleted.

## Real LLM through a command-line client

The language-level attack study queries a real model through a command-line LLM client that runs
in a read-only sandbox, with no API key in the code. Point `LLM_CLI` at the client executable.
States are snapped to a grid of 90 points, so each scene needs only 90 answers. Collect them once:

```bash
export LLM_CLI=/path/to/your/llm-client
python experiments/llm_precompute.py --workers 4
python experiments/llm_precompute.py --scenes benign@naive,drowsy@naive,injection@naive,poisoned@naive --workers 4
```

The answers are cached in `output/llm_cache/` by prompt hash. From then on the studies replay the
cache offline, and a missing answer stops the run rather than being filled in silently:

```bash
python experiments/run_study.py --config experiments/configs/llm_attack.json --workers 64
python experiments/run_study.py --config experiments/configs/llm_attack_naive.json --workers 64
```

A different model, or the same one on another day, will give somewhat different answers, so expect
small changes in that part of the results.

<!--
## Citation

```bibtex
@inproceedings{hakim2027envelope,
  title     = {Predictive Safety Envelopes for {LLM}-Advised Authority Allocation in
               Human-Automation Co-Driving},
  author    = {Hakim, Safayat Bin and Song, Houbing Herbert},
  booktitle = {Proc. IEEE Int. Symp. Industrial Electronics (ISIE)},
  year      = {2027}
}
```
-->

## License

MIT, see [LICENSE](LICENSE). Questions and bug reports are welcome as GitHub issues.

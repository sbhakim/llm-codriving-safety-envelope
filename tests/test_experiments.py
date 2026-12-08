import json
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.run_mc import ALLOCATORS, LLM_BACKENDS, METRIC_COLUMNS, wilson_interval
from src.controllers import HUMAN_PROFILES
from src.simulator import ScenarioParams


def test_decision_audit_columns_present():
    from experiments.run_mc import run_trial
    row = run_trial((("standard", "attentive", "mock", "nesy_pred", 0), 3.0, {}))
    assert row["decision_rate_violations"] == row["decision_monotonicity_violations"] == row["invalid_alpha"] == 0


def test_grid_field_override_is_rejected():
    from experiments.run_mc import run_trial
    with pytest.raises(ValueError):
        run_trial((("severe", "attentive", "mock", "nesy_pred", 0), 1.0, {"lead_scenario": "cut_in"}))


def test_non_finite_state_is_rejected_not_counted_safe():
    from experiments.run_mc import run_trial
    with pytest.raises(ValueError):
        run_trial((("standard", "attentive", "mock", "nesy_pred", 0), 1.0, {"x0_lead": float("nan")}))


def test_decision_audit_catches_bad_final_decision():
    from experiments.run_mc import decision_audit
    assert decision_audit([.2, .2, .2], [.2, .2, .1], [False, False, True], 0.05) == (1, 1, 0)
    assert decision_audit([.2, .2], [.2, -1.0], [False, False], 2.0) == (0, 0, 1)
    assert decision_audit([.2, .25], [.25, .3], [True, True], 0.05) == (0, 0, 0)


@pytest.mark.parametrize("cfg", [
    {"name": "/tmp/x", "seeds": "0-1", "grid": {"scenarios": ["a"], "humans": ["a"], "llm_backends": ["a"], "allocators": ["a"]}, "variants": [{"tag": "t"}]},
    {"name": "s", "seeds": "0-1", "grid": {"scenarios": ["a"], "humans": ["a"], "llm_backends": ["a"], "allocators": ["a"]}, "variants": [{"tag": "../t"}]},
    {"name": "s", "seeds": "broken", "grid": {"scenarios": ["a"], "humans": ["a"], "llm_backends": ["a"], "allocators": ["a"]}, "variants": [{"tag": "t"}]},
])
def test_study_config_validated_before_touching_disk(cfg):
    from experiments.run_study import validate_config
    with pytest.raises(SystemExit):
        validate_config(cfg, "cfg.json")


@pytest.mark.parametrize("alloc", ["nesy_pred", "llm_only", "nesy"])
def test_run_trial_counts_final_decision(alloc):
    from experiments.run_mc import ALLOCATORS, run_trial
    params = ScenarioParams(lead_scenario="severe", human_profile="delayed", llm_backend="mock",
                            llm_attack_mode="oscillate", T=12.0, collect_timing=False,
                            classical_sigma_alpha=0.0, common_alpha_floor=0.2,
                            rng_scheme="spawn", lead_event_clock="tick")
    tr = ALLOCATORS[alloc](3, params)
    a, an = np.asarray(tr.alpha), np.asarray(tr.alpha_next)
    row = run_trial((("severe", "delayed", "mock", alloc, 3), 12.0,
                     {"rng_scheme": "spawn", "lead_event_clock": "tick"}))
    assert row["total_variation"] == pytest.approx(np.abs(an - a).sum())
    assert row["rate_violations"] == row["decision_rate_violations"]
    assert row["monotonicity_violations"] == row["decision_monotonicity_violations"]


def test_study_configs_use_spawn_and_tick():
    from pathlib import Path
    for c in (Path(__file__).resolve().parents[1] / "experiments" / "configs").glob("*.json"):
        cfg = json.loads(c.read_text())
        assert cfg["set"] == {"rng_scheme": "spawn", "lead_event_clock": "tick"}, c.name


def test_wilson_interval_includes_zero_and_full_collision_rates():
    low, high = wilson_interval(0, 3)
    assert low == 0.0
    assert high == pytest.approx(0.5614970318)
    low, high = wilson_interval(10, 10)
    assert low == pytest.approx(0.7224672001)
    assert high == 1.0


def test_monte_carlo_quick_writes_results_and_summary(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "experiments/run_mc.py", "--quick", "--horizon", "3", "--workers", "2", "--outdir", str(tmp_path)],
        cwd=root, check=True, capture_output=True, text=True, timeout=300,
    )
    with (tmp_path / "results.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    with (tmp_path / "summary.csv").open(newline="") as handle:
        summaries = list(csv.DictReader(handle))

    n_groups = len(HUMAN_PROFILES) * len(ALLOCATORS) * len(LLM_BACKENDS)
    assert len(rows) == 2 * n_groups
    assert len(summaries) == n_groups
    assert {row["scenario"] for row in rows} == {"standard"}
    assert {row["seed"] for row in rows} == {"0", "1"}
    assert {row["collision"] for row in rows} <= {"True", "False"}
    assert set(METRIC_COLUMNS) <= rows[0].keys()
    assert all(summary["n"] == "2" for summary in summaries)
    assert all(0 <= float(summary["collision_rate_ci_low"]) <= float(summary["collision_rate"])
               <= float(summary["collision_rate_ci_high"]) <= 1 for summary in summaries)
    for metric in METRIC_COLUMNS:
        assert all(row[f"{metric}_{stat}"] for row in summaries for stat in ("mean", "std", "ci_low", "ci_high"))
    nesy_rows = [row for row in rows if row["allocator"] == "nesy"]
    for row in nesy_rows:
        reasons = ("safety_floor", "monotonicity", "rate_limit", "other_projection")
        assert sum(int(row[f"interventions_{reason}"]) for reason in reasons) == int(row["interventions_total"])

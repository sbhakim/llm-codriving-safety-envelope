import numpy as np
import pytest

from src.authority_allocator import NeSyAllocator, SimplexAllocator, project_invariants
from src.llm_interface import AuthorityIntent
from src.simulator import ScenarioParams, run_baseline


DT, GAMMA = 0.1, 0.5


def _params(**kw):
    base = dict(human_profile="delayed", classical_sigma_alpha=0.0, common_alpha_floor=0.2,
                auto_tau_h=0.83, x0_lead=30, collect_timing=False,
                llm_backend="adversarial", llm_attack_mode="force_decrease")
    base.update(kw)
    return ScenarioParams(**base)


def test_strict_projection_never_relaxes_rate():
    rng = np.random.default_rng(3)
    for _ in range(2000):
        a_k = rng.uniform(0, 1)
        out = project_invariants(rng.uniform(0, 1), a_k, bool(rng.integers(2)), DT, GAMMA,
                                 alpha_floor=rng.uniform(0, 1), strict_rate=True)
        assert abs(out - a_k) <= GAMMA * DT + 1e-12


def test_floor_strict_has_zero_rate_violations_in_closed_loop():
    t = run_baseline("nesy_floor_strict", 0, _params(lead_scenario="severe"))
    assert np.all(np.abs(np.diff(t.alpha)) <= GAMMA * DT + 1e-9)


def test_simplex_jumps_to_full_authority_in_emergency():
    s = SimplexAllocator(eta=0.3, alpha_min=0.2)
    assert s.update(0.2, AuthorityIntent("DECREASE", 0.0, 1.0, "x"), emergency=True) == 1.0
    assert s.update(0.5, AuthorityIntent("DECREASE", 0.0, 1.0, "x"), emergency=False) == 0.35
    t = run_baseline("simplex", 0, _params(lead_scenario="severe"))
    assert np.max(np.abs(np.diff(t.alpha))) > GAMMA * DT


def test_envelope_only_ignores_llm_and_respects_invariants():
    a = run_baseline("envelope_only", 0, _params(lead_scenario="severe"))
    b = run_baseline("envelope_only", 0, _params(lead_scenario="severe", llm_backend="mock"))
    assert a.alpha == b.alpha  # intent source is irrelevant
    assert np.all(np.abs(np.diff(a.alpha)) <= GAMMA * DT + 1e-9)


@pytest.mark.parametrize("gamma, dt", [(-0.5, 0.1), (float("nan"), 0.1), (0.5, 0.0), (0.5, float("inf"))])
def test_baseline_projection_rejects_invalid_rate(gamma, dt):
    """A negative rate must not let B5 lower authority in an emergency."""
    with pytest.raises(ValueError):
        project_invariants(0.5, 0.5, True, dt, gamma, 0.85, strict_rate=True)


def test_b3_b5_floor_selection():
    from src.authority_allocator import NeSyAllocator
    from src.llm_interface import AuthorityIntent
    dec = AuthorityIntent("DECREASE", 0.0, 1.0, "")
    for strict, expect in ((False, (0.35, 0.70, 0.85)), (True, (0.35, 0.45, 0.45))):
        got = []
        for emergency, rho in ((False, 1.0), (False, -1.0), (True, -1.0)):
            al = NeSyAllocator(0.3, 0.5, 0.1, 0.85, 0.70, 0.2, strict_rate=strict)
            got.append(al.update(0.4, dec, emergency, robustness=rho))
        assert got == pytest.approx(list(expect))


def test_common_floor_enforced_with_noise_and_stress_overrides():
    params = ScenarioParams(common_alpha_floor=0.4, stress_test=True)
    # the floor allocators clamp at once; the rate-limited ones need a few steps to reach it
    for name in ("classical", "llm_only", "nesy", "simplex"):
        trajectory = run_baseline(name, 0, params)
        assert trajectory.alpha[0] == params.alpha0
        assert min(trajectory.alpha[1:]) >= params.common_alpha_floor

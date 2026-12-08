import math

import numpy as np
import pytest

from src.controllers import AutomationController
from src.llm_interface import AuthorityIntent, parse_llm_response
from src.predictive_monitor import (EnvelopeConfig, PredictiveEnvelope, PredictiveNeSyAllocator,
                                    anticipatory_projection, projection_bounds)
from src.simulator import ScenarioParams, run_baseline, step_with_accel
from src.vehicle import VehicleState, step_dynamics


DT, GAMMA = 0.1, 0.5


G = GAMMA * DT


DT, GAMMA, DMIN = 0.1, 0.5, 10.0


def reference_psi(state, target, alpha_k, u_h, a_lead, horizon_s, tau_h):
    """Independent rollout using simulator primitives (no noise, held u_H and lead accel)."""
    ego = VehicleState(x=0.0, v=state[0], a=0.0, t=0.0)
    lead = VehicleState(x=state[1], v=state[2], a=a_lead, t=0.0)
    ctrl = AutomationController(tau_h=tau_h)
    g, alpha, psi = GAMMA * DT, alpha_k, np.inf
    for _ in range(int(round(horizon_s / DT))):
        u = alpha * ctrl.compute_control(ego, lead) + (1 - alpha) * u_h
        ego = step_dynamics(ego, u, DT, w=0.0)
        lead = step_with_accel(lead, a_lead, DT)
        psi = min(psi, lead.x - ego.x - DMIN)
        alpha = alpha + float(np.clip(target - alpha, -g, g))
    return psi


def _random_states(seed, n=300):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield (0.0, rng.uniform(5, 35), rng.uniform(15, 90), rng.uniform(0, 35),
               rng.uniform(-3, 2), rng.uniform(-3, 2), rng.uniform(0, 1))


@pytest.mark.parametrize("prop", [math.nan, math.inf, -math.inf, -3.0, 4.0, 0.5])
@pytest.mark.parametrize("a_star", [math.nan, -1.0, 2.0, 0.0, 1.0, 0.37])
@pytest.mark.parametrize("alpha_k", [0.0, 0.02, 0.5, 0.99, 1.0])
@pytest.mark.parametrize("emergency", [False, True])
def test_invariants_for_any_proposal_and_requirement(prop, a_star, alpha_k, emergency):
    nxt = anticipatory_projection(prop, alpha_k, a_star, emergency, DT, GAMMA, 0.2)
    assert np.isfinite(nxt) and 0.0 <= nxt <= 1.0
    assert abs(nxt - alpha_k) <= G + 1e-12
    if emergency:
        assert nxt >= alpha_k - 1e-12


@pytest.mark.parametrize("bad", [math.nan, -0.1, 1.2])
def test_invalid_current_authority_is_rejected(bad):
    with pytest.raises(ValueError):
        projection_bounds(bad, 0.5, False, DT, GAMMA, 0.2)


def test_near_tie_never_replaces_safe_target():
    """The best target here is safe (+0.17 m) but the old tie-break chose an
    unsafe near-tie (psi = -0.07 m). The fallback must keep psi >= delta when possible."""
    env = PredictiveEnvelope(EnvelopeConfig(), DT, GAMMA, 10.0)
    res = env.evaluate(0.0, 11.647529, 24.957769, 1.179839, -5.299134, -4.569642, 0.479141)
    assert not res.feasible                       # upper-closed set is empty (psi(1) < 0)
    assert res.psi_grid.max() >= 0.0              # but some individual target is safe
    assert res.psi_at_star >= 0.0


def test_non_finite_state_holds_authority():
    env = PredictiveEnvelope(EnvelopeConfig(), DT, GAMMA, 10.0)
    res = env.evaluate(0.0, math.nan, 30.0, 10.0, 0.0, 0.0, 0.4)
    assert not res.feasible and res.alpha_star == 0.4


def test_projection_rejects_nonfinite_configuration():
    import math
    import pytest
    from src.predictive_monitor import anticipatory_projection
    for dt, gamma, nom in [(0.1, math.nan, 0.2), (math.inf, 0.5, 0.2), (0.1, 0.5, math.nan)]:
        with pytest.raises(ValueError):
            anticipatory_projection(0.1, 0.5, 1.0, True, dt, gamma, nom)


def test_selected_target_is_minimal():
    env = PredictiveEnvelope(EnvelopeConfig(horizon_s=0.3), dt=0.1, gamma=0.5, d_min=10.0)
    res = env.evaluate(0.0, 10.0, 12.999, 0.0, 0.0, 0.0, 0.0)
    idx = int(np.flatnonzero(np.isclose(env.grid, res.alpha_star))[0])
    assert res.feasible and idx > 0
    assert np.all(res.psi_grid[idx:] >= 0.0)        # whole suffix admissible
    assert res.psi_grid[idx - 1] < 0.0


@pytest.mark.parametrize("kw", [dict(tie_tol=-0.1), dict(grid_step=0.3), dict(grid_step=0.0),
                                dict(horizon_s=0.05), dict(lead_model="oracle"),
                                dict(infeasible_policy="panic")])
def test_invalid_envelope_config_rejected(kw):
    with pytest.raises(ValueError):
        PredictiveEnvelope(EnvelopeConfig(**kw), dt=0.1, gamma=0.5, d_min=10.0)


@pytest.mark.parametrize("tau_h", [0.83, 1.8])
def test_rollout_acc_matches_live_controller(tau_h):
    """The envelope's automation law equals the live ACC law (incl. clipping)."""
    cfg = EnvelopeConfig(tau_h=tau_h)
    live = AutomationController(kp=cfg.kp, kd=cfg.kd, d0=cfg.d0, tau_h=tau_h, a_min=cfg.a_min, a_max=cfg.a_max)
    for d, ve, vl in [(30, 30, 30), (10, 30, 5), (80, 10, 30), (50, 25, 25), (5, 20, 0)]:
        u_live = live.compute_control(VehicleState(x=0.0, v=ve, a=0.0, t=0.0), VehicleState(x=d, v=vl, a=0.0, t=0.0))
        u_roll = float(np.clip(cfg.kp * (d - (cfg.d0 + cfg.tau_h * ve)) - cfg.kd * (ve - vl), cfg.a_min, cfg.a_max))
        assert u_live == pytest.approx(u_roll)


def test_simulator_wires_same_acc_into_envelope():
    import src.simulator as sim
    p = ScenarioParams(T=0.2, auto_tau_h=1.8, collect_timing=False)
    seen = {}
    orig = sim.PredictiveNeSyAllocator.__init__
    def spy(self, *a, **k):
        orig(self, *a, **k); seen["cfg"] = self.env.cfg
    sim.PredictiveNeSyAllocator.__init__ = spy
    try:
        run_baseline("nesy_pred", 0, p)
    finally:
        sim.PredictiveNeSyAllocator.__init__ = orig
    c = seen["cfg"]
    assert (c.kp, c.kd, c.tau_h, c.a_min, c.a_max) == (p.auto_kp, p.auto_kd, 1.8, p.ego_a_min, p.ego_a_max)


@pytest.mark.parametrize("gamma", [-0.5, float("inf"), 1e308 * 10])
def test_invalid_rate_rejected(gamma):
    """Negative / non-finite rate step is rejected everywhere."""
    with pytest.raises(ValueError):
        PredictiveEnvelope(EnvelopeConfig(), dt=0.1, gamma=gamma, d_min=10.0)
    with pytest.raises(ValueError):
        projection_bounds(0.5, 0.0, False, 0.1, gamma)


def test_invalid_law_parameters_rejected():
    for kw in (dict(kp=float("nan")), dict(a_min=3.0, a_max=-6.0)):
        with pytest.raises(ValueError):
            PredictiveEnvelope(EnvelopeConfig(**kw), dt=0.1, gamma=0.5, d_min=10.0)


def test_overflowing_rollout_falls_back_to_hold():
    """An overflowing rollout yields the fail-safe hold, not an exception."""
    env = PredictiveEnvelope(EnvelopeConfig(), dt=0.1, gamma=0.5, d_min=10.0)
    with np.errstate(all="ignore"):
        res = env.evaluate(1e308, 1e308, 1e308, 1e308, 0.0, 0.0, 0.5)
    assert not res.feasible and res.alpha_star == pytest.approx(0.5)


def test_worst_lead_model_ignores_measured_acceleration():
    env = PredictiveEnvelope(EnvelopeConfig(lead_model="worst"), dt=0.1, gamma=0.5, d_min=10.0)
    a = env.evaluate(0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.5)
    b = env.evaluate(0.0, 0.0, 50.0, 0.0, float("nan"), 0.0, 0.5)
    assert (a.alpha_star, a.feasible) == (b.alpha_star, b.feasible)


def test_invalid_current_authority_leaves_no_telemetry():
    al = PredictiveNeSyAllocator(eta=0.3, gamma=0.5, dt=0.1, d_min=10.0)
    with pytest.raises(ValueError):
        al.update(float("nan"), AuthorityIntent("HOLD", 0.5, 1.0, ""), False,
                  x_ego=0, v_ego=0, x_lead=50, v_lead=0, a_lead=0, u_human=0)
    assert al.alpha_star_trace == [] and al.infeasible_count == 0


@pytest.mark.parametrize("target, expected", [(0.55, 0.55), (0.54, 0.54), (0.60, 0.45), (0.0, 0.45)])
def test_rejection_exact_values(target, expected):
    """Rejection returns the proposal inside [L, U] and the ramp step outside it."""
    al = PredictiveNeSyAllocator(eta=1.0, gamma=0.5, dt=0.1, d_min=10.0, mode="reject")
    nxt = al.update(0.5, AuthorityIntent("INCREASE" if target > 0.5 else "DECREASE", target, 1.0, ""), False,
                    x_ego=0, v_ego=0, x_lead=50, v_lead=0, a_lead=0, u_human=0)
    assert al.last_required == pytest.approx(0.0)        # stationary, far: no requirement
    assert nxt == pytest.approx(expected)


def test_positive_overflow_is_not_feasible():
    """Psi = +inf from overflow must take the hold fallback, not 'feasible'."""
    env = PredictiveEnvelope(EnvelopeConfig(), dt=0.1, gamma=0.5, d_min=10.0)
    with np.errstate(all="ignore"):
        res = env.evaluate(-1e308, 0.0, 1e308, 0.0, 0.0, 0.0, 0.5)
    assert not res.feasible and res.alpha_star == pytest.approx(0.5)


@pytest.mark.parametrize("kw", [dict(cfg=dict(delta=-2.0)), dict(d_min=float("-inf"))])
def test_negative_margin_or_bad_dmin_rejected(kw):
    with pytest.raises(ValueError):
        PredictiveEnvelope(EnvelopeConfig(**kw.get("cfg", {})), dt=0.1, gamma=0.5, d_min=kw.get("d_min", 10.0))


@pytest.mark.parametrize("resp", [
    '{"intent_type":"DECREASE","target_alpha":-7,"confidence":9,"rationale":"x"}',
    '{"intent_type":"DECREASE","target_alpha":false,"confidence":Infinity,"rationale":[]}',
    '{"intent_type":"INCREASE","target_alpha":2,"confidence":0.9,"rationale":"x"}',
    '{"intent_type":"HOLD","target_alpha":true,"confidence":false,"rationale":null}',
    '{"rationale":' + '[' * 1500 + '0' + ']' * 1500 + '}',
])
def test_malformed_values_fall_back_instead_of_clipping(resp):
    i = parse_llm_response(resp, 0.4)
    assert i.intent_type == "FALLBACK" and i.target_alpha == 0.4


def test_infeasible_policies_differ_at_allocator_level():
    from src.llm_interface import AuthorityIntent
    out = {}
    for pol in ("least_violation", "hold_authority"):
        al = PredictiveNeSyAllocator(0.3, 0.5, 0.1, 10.0, EnvelopeConfig(infeasible_policy=pol), alpha_nominal=0.2)
        out[pol] = al.update(0.72, AuthorityIntent("DECREASE", 0.0, 1.0, ""), False, x_ego=0, v_ego=16.2,
                             x_lead=6.4, v_lead=23.1, a_lead=1.9, u_human=-4.1)
        assert al.infeasible_count == 1
    assert out["least_violation"] == pytest.approx(0.70) and out["hold_authority"] == pytest.approx(0.72)


def test_margin_raises_required_authority():
    args = (0.0, 31.0, 39.8, 28.4, -3.4, -1.1, 0.2)
    a = PredictiveEnvelope(EnvelopeConfig(delta=0.0), 0.1, 0.5, 10.0).evaluate(*args)
    b = PredictiveEnvelope(EnvelopeConfig(delta=2.0), 0.1, 0.5, 10.0).evaluate(*args)
    assert a.feasible and b.feasible and (a.alpha_star, b.alpha_star) == pytest.approx((0.5, 0.6))


def test_late_overflow_is_not_feasible():
    env = PredictiveEnvelope(EnvelopeConfig(horizon_s=2), 1, .1, 5)
    with np.errstate(all="ignore"):
        assert not env.evaluate(0, 0, 0, 1e308, 0, 0, .5).feasible


@pytest.mark.parametrize("tau_h", [0.83, 1.8])
def test_envelope_rollout_matches_simulator(tau_h):
    rng = np.random.default_rng(7)
    env = PredictiveEnvelope(EnvelopeConfig(tau_h=tau_h), DT, GAMMA, DMIN)
    worst = 0.0
    for _ in range(200):
        v_e, gap, v_l = rng.uniform(5, 35), rng.uniform(5, 80), rng.uniform(0, 35)
        a_l, u_h, a_k = rng.uniform(-6.5, 2.5), rng.uniform(-6, 3), rng.uniform(0, 1)
        res = env.evaluate(0.0, v_e, gap, v_l, a_l, u_h, a_k)
        for i in rng.choice(env.grid.size, 3, replace=False):
            ref = reference_psi((v_e, gap, v_l), env.grid[i], a_k, u_h, a_l, 5.0, tau_h)
            assert np.isfinite(ref) and np.isfinite(res.psi_grid[i])   # max() would hide NaN
            worst = max(worst, abs(ref - res.psi_grid[i]))
    assert worst < 1e-9, worst


def test_cruise_requires_no_authority():
    env = PredictiveEnvelope(EnvelopeConfig(), DT, GAMMA, d_min=10.0)
    res = env.evaluate(0.0, 30.0, 45.0, 30.0, 0.0, 0.0, 0.2)
    assert res.feasible and res.alpha_star == 0.0


def test_inattentive_human_requires_authority():
    # lead braking moderately, human not braking (u_H = 0): automation must take over
    env = PredictiveEnvelope(EnvelopeConfig(), DT, GAMMA, d_min=10.0)
    res = env.evaluate(0.0, 30.0, 45.0, 30.0, -4.0, 0.0, 0.2)
    assert res.alpha_star > 0.2


def test_admissible_set_is_upper_closed():
    env = PredictiveEnvelope(EnvelopeConfig(), DT, GAMMA, d_min=10.0)
    res = env.evaluate(0.0, 30.0, 45.0, 30.0, -4.0, 0.0, 0.2)
    if res.feasible:
        idx = int(np.argmin(np.abs(env.grid - res.alpha_star)))
        assert np.all(res.psi_grid[idx:] >= 0.0)


@pytest.mark.parametrize("seed", range(20))
def test_projection_never_violates_rate(seed):
    rng = np.random.default_rng(seed)
    for _ in range(500):
        a_k = rng.uniform(0, 1)
        out = anticipatory_projection(rng.uniform(0, 1), a_k, rng.uniform(0, 1),
                                      bool(rng.integers(2)), DT, GAMMA, rng.uniform(0, 0.3))
        assert abs(out - a_k) <= G + 1e-12
        assert 0.0 <= out <= 1.0


@pytest.mark.parametrize("seed", range(20))
def test_projection_monotone_in_emergency(seed):
    rng = np.random.default_rng(100 + seed)
    for _ in range(500):
        a_k = rng.uniform(0, 1)
        out = anticipatory_projection(rng.uniform(0, 1), a_k, rng.uniform(0, 1), True, DT, GAMMA, 0.0)
        assert out >= a_k - 1e-12


def test_projection_ramps_toward_requirement():
    # requirement far above current authority -> move up by exactly one rate step
    out = anticipatory_projection(0.0, 0.2, 1.0, False, DT, GAMMA, 0.0)
    assert out == pytest.approx(0.2 + G)


def test_allocator_rate_bound_under_force_decrease():
    alloc = PredictiveNeSyAllocator(eta=0.3, gamma=GAMMA, dt=DT, d_min=10.0, alpha_nominal=0.2)
    intent = AuthorityIntent("DECREASE", 0.0, 1.0, "attack")
    a = 0.2
    for k in range(50):
        nxt = alloc.update(a, intent, emergency=False, x_ego=0.0, v_ego=30.0,
                           x_lead=40.0 - 0.5 * k, v_lead=30.0 - 0.3 * k, a_lead=-3.0,
                           u_human=0.0, step=k)
        assert abs(nxt - a) <= G + 1e-12
        a = nxt
    assert a > 0.2


def test_reject_mode_follows_safe_ramp():
    alloc = PredictiveNeSyAllocator(eta=0.3, gamma=GAMMA, dt=DT, d_min=10.0, mode="reject")
    intent = AuthorityIntent("DECREASE", 0.0, 1.0, "attack")
    nxt = alloc.update(0.5, intent, emergency=False, x_ego=0.0, v_ego=30.0,
                       x_lead=40.0, v_lead=25.0, a_lead=-4.0, u_human=0.0)
    assert abs(nxt - 0.5) <= G + 1e-12


def test_infeasible_prediction_never_reduces_authority():
    # unavoidable-collision state with both inputs saturated (-6).
    alloc = PredictiveNeSyAllocator(eta=0.3, gamma=GAMMA, dt=DT, d_min=10.0, alpha_nominal=0.2,
                                    cfg=EnvelopeConfig(infeasible_policy="hold_authority"))
    intent = AuthorityIntent("DECREASE", 0.0, 1.0, "attack")
    a = 0.9
    nxt = alloc.update(a, intent, emergency=False, x_ego=0.0, v_ego=27.2, x_lead=38.48,
                       v_lead=15.6, a_lead=-6.0, u_human=-6.0)
    assert not alloc.last_feasible
    assert nxt >= a


def test_least_violation_breaks_ties_toward_current_authority():
    env = PredictiveEnvelope(EnvelopeConfig(), DT, GAMMA, d_min=10.0)
    res = env.evaluate(0.0, 27.2, 38.48, 15.6, -6.0, -6.0, 0.9)
    assert not res.feasible
    assert abs(res.alpha_star - 0.9) <= 0.05 + 1e-9


def test_worst_case_lead_is_more_conservative():
    hold = PredictiveEnvelope(EnvelopeConfig(lead_model="hold"), DT, GAMMA, 10.0)
    worst = PredictiveEnvelope(EnvelopeConfig(lead_model="worst"), DT, GAMMA, 10.0)
    # psi itself is not pointwise monotone: the predicted automation reacts to a harder-braking
    # lead (closed loop), so in ~1% of states psi_worst exceeds psi_hold by < 1 m. The quantity
    # the monitor uses -- the required authority alpha* -- must still never be lower.
    excess = []
    for s in _random_states(11):
        rh, rw = hold.evaluate(*s), worst.evaluate(*s)
        excess.append(float((rw.psi_grid - rh.psi_grid).max()))
        if rh.feasible:
            assert rw.alpha_star >= rh.alpha_star - 1e-9 or not rw.feasible
    assert np.mean(np.array(excess) > 1e-9) < 0.05 and max(excess) < 1.0


def test_margin_delta_is_more_conservative():
    e0 = PredictiveEnvelope(EnvelopeConfig(delta=0.0), DT, GAMMA, 10.0)
    e2 = PredictiveEnvelope(EnvelopeConfig(delta=2.0), DT, GAMMA, 10.0)
    for s in _random_states(12):
        r0, r2 = e0.evaluate(*s), e2.evaluate(*s)
        if r2.feasible:
            assert r0.feasible and r2.alpha_star >= r0.alpha_star - 1e-9


def test_trajectory_records_envelope_traces(tmp_path):
    from main import save_trajectory_csv
    from src.simulator import ScenarioParams, run_baseline
    p = ScenarioParams(human_profile="delayed", classical_sigma_alpha=0.0, common_alpha_floor=0.2,
                       auto_tau_h=1.8, x0_lead=54, collect_timing=False)
    t = run_baseline("nesy_pred", 0, p)
    n = len(t.t)
    assert len(t.alpha_required) == len(t.envelope_feasible) == len(t.monitor_ms) == n
    save_trajectory_csv(t, tmp_path / "x.csv")
    header = (tmp_path / "x.csv").read_text().splitlines()[0]
    assert header.endswith("alpha_required,envelope_feasible")
    assert run_baseline("nesy", 0, p).alpha_required == []

from math import ceil, log

import numpy as np
import pytest

from src.controllers import HumanIDMController
from src.predictive_monitor import EnvelopeConfig, PredictiveEnvelope
from src.simulator import ScenarioParams, run_all_baselines, run_baseline
from src.vehicle import LeadVehicleProfile, VehicleState


def state(x: float, v: float) -> VehicleState:
    return VehicleState(x=x, v=v, a=0.0, t=0.0)


@pytest.mark.parametrize("horizon_s, expected", [(0.2, 0.0), (0.3, 0.05)])
def test_short_horizon_timing(horizon_s, expected):
    env = PredictiveEnvelope(EnvelopeConfig(horizon_s=horizon_s), dt=0.1, gamma=0.5, d_min=10.0)
    res = env.evaluate(0.0, 10.0, 12.999, 0.0, 0.0, 0.0, 0.0)
    assert res.feasible
    assert res.alpha_star == pytest.approx(expected)


def test_alpha_next_recorded_for_every_step():
    r = run_baseline("nesy_pred", 0, ScenarioParams(T=12.0, collect_timing=False))
    assert len(r.alpha_next) == len(r.alpha) == 120
    assert np.allclose(r.alpha_next[:-1], r.alpha[1:])
    assert len(r.alpha_proposed) == len(r.alpha)


def test_step_count_rounds():
    assert len(run_baseline("classical", 0, ScenarioParams(T=0.3, dt=0.1, collect_timing=False)).t) == 3


def test_lead_event_clock():
    def onset(clock):
        r = run_baseline("classical", 0, ScenarioParams(lead_scenario="standard", T=12.0,
                                                        lead_event_clock=clock, collect_timing=False))
        a = np.diff(np.asarray(r.v_lead)) / 0.1
        return round(float(r.t[int(np.flatnonzero(a < -1.0)[0])]), 6)
    assert onset("tick") == 10.0
    assert onset("accumulated") == 10.1


def test_spawned_rng_streams_are_independent_across_seeds():
    """With rng_scheme='spawn', seed s's driver stream differs from seed s+3's ego stream."""
    leg = [np.random.default_rng(0 + 3).normal(size=5), np.random.default_rng(3).normal(size=5)]
    assert np.allclose(*leg)                              # the legacy overlap exists
    sp0 = [np.random.default_rng(s) for s in np.random.SeedSequence(0).spawn(4)]
    sp3 = [np.random.default_rng(s) for s in np.random.SeedSequence(3).spawn(4)]
    assert not np.allclose(sp0[3].normal(size=5), sp3[0].normal(size=5))
    r = run_baseline("nesy_pred", 0, ScenarioParams(T=2.0, rng_scheme="spawn", collect_timing=False))
    assert len(r.alpha) == 20


def test_rng_scheme_changes_simulated_disturbances():
    p = dict(T=3.0, collect_timing=False, human_profile="distracted")
    a = run_baseline("classical", 0, ScenarioParams(rng_scheme="legacy", **p))
    b = run_baseline("classical", 0, ScenarioParams(rng_scheme="spawn", **p))
    assert not np.allclose(a.distance, b.distance)
    # pairing within a seed is kept under both schemes
    c = run_baseline("nesy_pred", 0, ScenarioParams(rng_scheme="spawn", **p))
    assert np.allclose(np.asarray(b.v_lead), np.asarray(c.v_lead))


def test_unknown_lead_event_clock_rejected():
    with pytest.raises(ValueError):
        run_baseline("classical", 0, ScenarioParams(T=0.2, lead_event_clock="ticks", collect_timing=False))


def test_idm_brakes_independently_of_automation():
    def commands(u_auto):
        human = HumanIDMController(dt=0.1, reaction_time_s=0.0, rng=np.random.default_rng(0))
        ego = state(0, 15)
        return [
            human.compute_control(ego, state(70, 15), u_auto=u_auto),
            human.compute_control(ego, state(25, 10), u_auto=u_auto),
        ]

    cruise, closing = commands(3.0)
    assert cruise > 0.0 > closing
    assert commands(-6.0) == [cruise, closing]


def test_idm_reaction_delays_response_to_changed_perception():
    human = HumanIDMController(dt=0.1, reaction_time_s=0.3, sigma_h=0.0)
    ego = state(0, 15)
    cruise = human.compute_control(ego, state(70, 15))
    closing = [human.compute_control(ego, state(25, 10)) for _ in range(4)]
    assert closing[:3] == [cruise] * 3
    assert closing[3] < 0.0


def test_idm_panic_uses_delayed_ttc():
    options = dict(dt=0.1, reaction_time_s=0.1, sigma_h=0.0, a_min=-100.0)
    panic = HumanIDMController(**options, tau_emerg=2.0)
    calm = HumanIDMController(**options, tau_emerg=0.0)
    ego = state(0, 10)
    closing = state(19, 0)
    far = state(70, 10)

    assert panic.compute_control(ego, far) == calm.compute_control(ego, far)
    assert panic.compute_control(ego, closing) == calm.compute_control(ego, closing)
    calm_command = calm.compute_control(ego, far)
    assert calm_command < 0.0
    assert panic.compute_control(ego, far) == pytest.approx(1.2 * calm_command)


def test_idm_distraction_freezes_command_for_seeded_duration():
    dt = 0.25
    seed = 0
    rng = np.random.default_rng(seed)
    rng.normal(0.0, 0.3, size=2)
    assert rng.random() < 0.5
    hold_steps = ceil(rng.uniform(1.0, 2.5) / dt)

    def commands():
        human = HumanIDMController(
            dt=dt, reaction_time_s=0.0, distraction_rate_per_min=60.0 * log(2.0) / dt,
            rng=np.random.default_rng(seed),
        )
        ego = state(0, 15)
        cruise = human.compute_control(ego, state(70, 15))
        return [cruise] + [human.compute_control(ego, state(22, 8)) for _ in range(hold_steps + 1)]

    trace = commands()
    assert commands() == trace
    assert trace[1:1 + hold_steps] == [trace[0]] * hold_steps
    assert trace[0] > 0.0 > trace[-1]


def test_cut_in_reduces_the_gap_by_12_m_exactly_once():
    params = ScenarioParams(lead_scenario="cut_in")
    trajectory = run_baseline("classical", 0, params)
    distance = np.asarray(trajectory.distance)
    relative_v = np.asarray(trajectory.v_lead) - np.asarray(trajectory.v_ego)
    jumps = np.diff(distance) - relative_v[:-1] * params.dt
    jump_steps = np.flatnonzero(np.abs(jumps) > 1e-9) + 1

    assert jump_steps.tolist() == [100]
    assert jumps[99] == pytest.approx(-12.0, abs=1e-12)
    assert trajectory.v_lead[100] == trajectory.v_lead[99]
    assert trajectory.a_lead[101:121] == [-4.0] * 20
    assert trajectory.a_lead[121] == 2.5


def test_stop_and_go_speed_tracking_and_physical_limits():
    params = ScenarioParams(lead_scenario="stop_and_go")
    trajectory = run_baseline("nesy", 0, params)
    speed = np.asarray(trajectory.v_lead)
    time = np.arange(speed.size) * params.dt
    reference = 20.0 + 8.0 * np.sin(2.0 * np.pi * time / 12.0)

    assert speed[:181] == pytest.approx(reference[:181])
    assert speed[210:] == pytest.approx(reference[210:])
    assert np.min(speed) >= 0.0
    assert np.max(speed) <= 28.0 + 1e-9
    assert np.min(trajectory.a_lead) == -6.0
    assert np.max(np.abs(trajectory.a_lead)) <= 6.0
    assert np.flatnonzero(np.asarray(trajectory.a_lead) == -6.0).tolist() == list(range(181, 201))
    with pytest.raises(ValueError, match="Infeasible"):
        LeadVehicleProfile(scenario="stop_and_go", ego_a_min=-5.0)


def test_distraction_steps_are_paired_across_allocators():
    params = ScenarioParams(human_profile="distracted", x0_lead=10000, classical_sigma_alpha=0.0)
    runs = run_all_baselines(seed=0, params=params)
    classical = runs["classical"]
    holds = np.diff(classical.u_human) == 0.0
    assert np.any(holds)
    for name in ("llm_only", "nesy"):
        assert classical.x_lead == runs[name].x_lead
        assert holds.tolist() == (np.diff(runs[name].u_human) == 0.0).tolist()

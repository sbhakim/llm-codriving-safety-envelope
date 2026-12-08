from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import time
import numpy as np

from .vehicle import VehicleState, LeadVehicleProfile, step_dynamics, compute_metrics
from .controllers import AutomationController, HumanIDMController, make_human
from .authority_allocator import ClassicalAllocator, LLMOnlyAllocator, NeSyAllocator, SimplexAllocator
from .llm_interface import AuthorityIntent, build_llm
from .predictive_monitor import EnvelopeConfig, PredictiveNeSyAllocator


def step_with_accel(state: VehicleState, a: float, dt: float) -> VehicleState:
    """Lead update with the scripted acceleration, no actuator limits."""
    v_next = max(0.0, state.v + a * dt)
    x_next = state.x + state.v * dt
    t_next = state.t + dt
    return VehicleState(x=x_next, v=v_next, a=a, t=t_next)


@dataclass
class TimingStats:
    llm_inference_ms: List[float] = field(default_factory=list)
    monitor_projection_ms: List[float] = field(default_factory=list)
    control_computation_ms: List[float] = field(default_factory=list)
    total_step_ms: List[float] = field(default_factory=list)


def report_timing(timing: TimingStats, dt_ms: float) -> Dict[str, Dict[str, float]]:
    def _stats(xs: List[float]) -> Dict[str, float]:
        if not xs:
            return {"mean_ms": 0.0, "max_ms": 0.0, "std_ms": 0.0}
        return {
            "mean_ms": float(np.mean(xs)),
            "max_ms": float(np.max(xs)),
            "std_ms": float(np.std(xs)),
        }

    total = _stats(timing.total_step_ms)
    total["feasible"] = bool(total["max_ms"] < dt_ms)
    return {
        "llm_inference": _stats(timing.llm_inference_ms),
        "monitor_projection": _stats(timing.monitor_projection_ms),
        "control_computation": _stats(timing.control_computation_ms),
        "total_step": total,
    }


@dataclass
class ScenarioParams:
    dt: float = 0.1           # sampling period [s]
    T: float = 30.0           # horizon [s]
    x0_ego: float = 0.0       # initial ego position [m]
    v0_ego: float = 30.0      # initial ego velocity [m/s]
    x0_lead: float = 30.0     # initial lead position [m]
    v0_lead: float = 30.0     # initial lead velocity [m/s]
    alpha0: float = 0.2       # initial authority
    d_min: float = 10.0       # minimum safe distance [m]
    tau_emerg: float = 2.0    # emergency TTC threshold [s]
    gamma: float = 0.5        # max authority rate [1/s]
    eta: float = 0.3          # proposal inertia
    sigma_w: float = 0.10     # ego process noise std [m/s^2]
    ego_a_min: float = -6.0   # ego min acceleration (max braking) [m/s^2]
    ego_a_max: float = 3.0    # ego max acceleration [m/s^2]

    # intent source: 'mock', 'adversarial' or 'llm'
    llm_backend: str = "mock"
    llm_attack_mode: str = "oscillate"
    llm_scene: str = "benign"
    llm_cache_dir: str = "output/llm_cache"
    llm_offline: bool = True          # replay cached answers only
    llm_period_s: float = 1.0         # intent refresh period [s]
    llm_verbose: bool = False
    collect_timing: bool = True

    llm_only_alpha_min: float = 0.0
    nesy_alpha_floor_emergency: float = 0.85
    nesy_alpha_floor_violation: float = 0.70

    lead_scenario: str = "standard"
    stress_test: bool = False
    stress_x0_lead_min: float = 50.0
    stress_tau_emerg_min: float = 2.5
    stress_force_lead_scenario: str = "repeated"
    human_profile: str = "replay"
    classical_sigma_alpha: float = 0.03
    common_alpha_floor: Optional[float] = None

    envelope_horizon_s: float = 5.0
    envelope_lead_model: str = "hold"
    envelope_delta: float = 0.0
    envelope_infeasible_policy: str = "least_violation"
    # 'tick' triggers scripted lead events at k*dt; 'accumulated' uses the summed float time,
    # which starts the brake one tick late (kept to reproduce the earlier paper)
    lead_event_clock: str = "tick"
    # 'spawn' gives each role an independent stream; 'legacy' uses default_rng(seed + offset),
    # which makes seed s's driver noise equal to seed s+3's ego noise
    rng_scheme: str = "spawn"

    auto_kp: float = 0.30
    auto_kd: float = 0.80
    auto_tau_h: float = 0.83          # time headway [s]


@dataclass
class Trajectory:
    t: List[float]
    x_ego: List[float]
    v_ego: List[float]
    a_ego: List[float]
    x_lead: List[float]
    v_lead: List[float]
    a_lead: List[float]
    distance: List[float]
    ttc: List[float]
    emergency: List[bool]
    robustness: List[float]
    alpha: List[float]
    u_auto: List[float]
    u_human: List[float]
    u_blend: List[float]
    timing: Optional[TimingStats] = None
    intervention_summary: Optional[Dict[str, Any]] = None
    effective: Optional[Dict[str, Any]] = None
    # filled only by the predictive allocators
    alpha_required: List[float] = field(default_factory=list)
    envelope_feasible: List[bool] = field(default_factory=list)
    alpha_proposed: List[float] = field(default_factory=list)
    alpha_next: List[float] = field(default_factory=list)       # decision taken at step k (all allocators)
    monitor_ms: List[float] = field(default_factory=list)


def resolve_effective_settings(params: ScenarioParams) -> Dict[str, Any]:
    eff = {
        "llm_only_alpha_min": float(params.llm_only_alpha_min),
        "lead_scenario": str(params.lead_scenario),
        "x0_lead": float(params.x0_lead),
        "tau_emerg": float(params.tau_emerg),
        "stress_test": bool(params.stress_test),
    }

    if params.stress_test:
        eff["llm_only_alpha_min"] = 0.0
        if eff["lead_scenario"] == "standard":
            eff["lead_scenario"] = str(params.stress_force_lead_scenario)
        eff["x0_lead"] = max(eff["x0_lead"], float(params.stress_x0_lead_min))
        eff["tau_emerg"] = max(eff["tau_emerg"], float(params.stress_tau_emerg_min))

    if params.common_alpha_floor is not None:
        floor = float(np.clip(params.common_alpha_floor, 0.0, 1.0))
        eff["common_alpha_floor"] = floor
        eff["llm_only_alpha_min"] = floor
    if params.human_profile != "replay":
        eff["human_profile"] = params.human_profile
    if params.classical_sigma_alpha != 0.03:
        eff["classical_sigma_alpha"] = params.classical_sigma_alpha

    return eff


def _make_llm(params: ScenarioParams, rng_mock_llm: np.random.Generator):
    backend = (params.llm_backend or "mock").lower().strip()
    if backend == "llm":
        from .cli_llm import CLILLM
        return CLILLM(scene=params.llm_scene, cache_dir=params.llm_cache_dir,
                           offline=bool(params.llm_offline),
                           tau=resolve_effective_settings(params)["tau_emerg"])

    return build_llm(mode=backend, rng=rng_mock_llm, attack_mode=params.llm_attack_mode)


def run_baseline(baseline_type: str, seed: int,
                 params: ScenarioParams) -> Trajectory:
    """Simulate one allocator. The same seed gives every allocator the same noise and lead script.

    classical=B1, llm_only=B2, nesy=B3, simplex=B4, nesy_floor_strict=B5,
    nesy_pred=P, nesy_pred_reject=R, envelope_only=E.
    """
    if params.lead_event_clock not in ("accumulated", "tick"):
        raise ValueError(f"unknown lead_event_clock {params.lead_event_clock!r}")
    if params.rng_scheme == "spawn":
        rng_ego, rng_classical, rng_mock_llm, rng_human = (
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4))
    elif params.rng_scheme == "legacy":
        rng_ego = np.random.default_rng(seed)
        rng_classical = np.random.default_rng(seed + 1)
        rng_mock_llm = np.random.default_rng(seed + 2)
        rng_human = np.random.default_rng(seed + 3)
    else:
        raise ValueError(f"unknown rng_scheme {params.rng_scheme!r}")

    eff = resolve_effective_settings(params)
    if params.llm_verbose:
        print(f"[sim:{baseline_type}] effective settings: {eff}")

    ego = VehicleState(x=params.x0_ego, v=params.v0_ego, a=0.0, t=0.0)
    lead = VehicleState(x=eff["x0_lead"], v=params.v0_lead, a=0.0, t=0.0)
    lead_profile = LeadVehicleProfile(scenario=eff["lead_scenario"], ego_a_min=params.ego_a_min)
    if lead_profile.initial_speed is not None:
        lead.v = lead_profile.initial_speed

    eff["lead_profile"] = lead_profile.describe()

    auto_controller = AutomationController(kp=params.auto_kp, kd=params.auto_kd, tau_h=params.auto_tau_h,
                                           a_min=params.ego_a_min, a_max=params.ego_a_max)
    human_controller = make_human(params.human_profile, params.dt, rng_human)
    if isinstance(human_controller, HumanIDMController):
        human_controller.tau_emerg = eff["tau_emerg"]
        human_controller.a_min = params.ego_a_min
        human_controller.a_max = params.ego_a_max

    if baseline_type == 'classical':
        classical_options = {}
        if "common_alpha_floor" in eff:
            classical_options = {"alpha_min": eff["common_alpha_floor"], "enforce_alpha_min": True}
        allocator = ClassicalAllocator(rng=rng_classical, sigma_alpha=params.classical_sigma_alpha,
                                       **classical_options)
        llm = None
    elif baseline_type == 'llm_only':
        allocator = LLMOnlyAllocator(eta=params.eta, alpha_min=float(eff["llm_only_alpha_min"]))
        llm = _make_llm(params, rng_mock_llm)
    elif baseline_type == 'simplex':
        allocator = SimplexAllocator(eta=params.eta, alpha_min=float(eff["llm_only_alpha_min"]))
        llm = _make_llm(params, rng_mock_llm)
    elif baseline_type in ('nesy', 'nesy_floor_strict'):
        allocator = NeSyAllocator(
            eta=params.eta,
            gamma=params.gamma,
            dt=params.dt,
            alpha_floor_emergency=float(params.nesy_alpha_floor_emergency),
            alpha_floor_violation=float(params.nesy_alpha_floor_violation),
            alpha_floor_nominal=float(eff.get("common_alpha_floor", params.alpha0)),
            strict_rate=(baseline_type == 'nesy_floor_strict'),
        )
        llm = _make_llm(params, rng_mock_llm)
    elif baseline_type in ('nesy_pred', 'nesy_pred_reject', 'envelope_only'):
        allocator = PredictiveNeSyAllocator(
            eta=params.eta, gamma=params.gamma, dt=params.dt, d_min=params.d_min,
            cfg=EnvelopeConfig(horizon_s=params.envelope_horizon_s,
                               lead_model=params.envelope_lead_model,
                               delta=params.envelope_delta,
                               infeasible_policy=params.envelope_infeasible_policy,
                               a_min=params.ego_a_min, a_max=params.ego_a_max,
                               kp=params.auto_kp, kd=params.auto_kd, tau_h=params.auto_tau_h),
            alpha_nominal=float(eff.get("common_alpha_floor", params.alpha0)),
            mode="reject" if baseline_type == 'nesy_pred_reject' else "project",
        )
        llm = None if baseline_type == 'envelope_only' else _make_llm(params, rng_mock_llm)
    else:
        raise ValueError(f"Unknown baseline: {baseline_type}")

    alpha = params.alpha0
    num_steps = int(round(params.T / params.dt))

    # intents refresh every llm_period_s and at each emergency onset
    llm_every = max(1, int(round(max(params.llm_period_s, params.dt) / params.dt)))
    last_intent = None
    prev_emergency = False

    traj = Trajectory(
        t=[], x_ego=[], v_ego=[], a_ego=[],
        x_lead=[], v_lead=[], a_lead=[],
        distance=[], ttc=[], emergency=[], robustness=[],
        alpha=[], u_auto=[], u_human=[], u_blend=[]
    )

    timing = TimingStats() if getattr(params, "collect_timing", False) else None

    for k in range(num_steps):
        step_t0 = time.perf_counter() if timing is not None else None

        jump = lead_profile.position_jump(k * params.dt, params.dt)
        if jump:
            lead.x += jump

        ctrl_t0 = time.perf_counter() if timing is not None else None

        metrics = compute_metrics(ego, lead, d_min=params.d_min, tau_emerg=eff["tau_emerg"])

        u_auto = auto_controller.compute_control(ego, lead)

        if isinstance(human_controller, HumanIDMController):
            u_human = human_controller.compute_control(ego, lead)
        else:
            u_human = human_controller.compute_control(u_auto, metrics.emergency)

        u_blend = alpha * u_auto + (1.0 - alpha) * u_human

        if timing is not None and ctrl_t0 is not None:
            timing.control_computation_ms.append((time.perf_counter() - ctrl_t0) * 1000.0)

        traj.t.append(ego.t)
        traj.x_ego.append(ego.x)
        traj.v_ego.append(ego.v)
        traj.a_ego.append(ego.a)
        traj.x_lead.append(lead.x)
        traj.v_lead.append(lead.v)
        traj.a_lead.append(lead.a)
        traj.distance.append(metrics.distance)
        traj.ttc.append(metrics.ttc)
        traj.emergency.append(metrics.emergency)
        traj.robustness.append(metrics.robustness)
        traj.alpha.append(alpha)
        traj.u_auto.append(u_auto)
        traj.u_human.append(u_human)
        traj.u_blend.append(u_blend)

        if baseline_type == 'classical':
            alpha = allocator.update(alpha, metrics.ttc, metrics.distance)
        else:
            emergency_onset = (metrics.emergency and not prev_emergency)
            if baseline_type == 'envelope_only':
                pass
            elif last_intent is None or (k % llm_every == 0) or emergency_onset:
                if timing is not None:
                    llm_t0 = time.perf_counter()
                    last_intent = llm.generate_intent(metrics, alpha)
                    timing.llm_inference_ms.append((time.perf_counter() - llm_t0) * 1000.0)
                else:
                    last_intent = llm.generate_intent(metrics, alpha)

            intent = last_intent
            if baseline_type == 'llm_only':
                alpha = allocator.update(alpha, intent)
            elif baseline_type == 'simplex':
                alpha = allocator.update(alpha, intent, metrics.emergency)
            elif baseline_type in ('nesy_pred', 'nesy_pred_reject', 'envelope_only'):
                if baseline_type == 'envelope_only':
                    intent = AuthorityIntent('HOLD', alpha, 1.0, 'envelope-only ablation')
                proj_t0 = time.perf_counter()
                alpha = allocator.update(
                    alpha, intent, metrics.emergency,
                    x_ego=ego.x, v_ego=ego.v, x_lead=lead.x, v_lead=lead.v,
                    a_lead=lead.a, u_human=u_human, step=k)
                elapsed_ms = (time.perf_counter() - proj_t0) * 1000.0
                traj.monitor_ms.append(elapsed_ms)
                traj.alpha_required.append(float(allocator.last_required))
                traj.envelope_feasible.append(bool(allocator.last_feasible))
                traj.alpha_proposed.append(float(allocator.last_proposed))
                if timing is not None:
                    timing.monitor_projection_ms.append(elapsed_ms)
            else:
                if timing is not None:
                    proj_t0 = time.perf_counter()
                    alpha = allocator.update(alpha, intent, metrics.emergency, metrics.robustness, step=k)
                    timing.monitor_projection_ms.append((time.perf_counter() - proj_t0) * 1000.0)
                else:
                    alpha = allocator.update(alpha, intent, metrics.emergency, metrics.robustness, step=k)

            prev_emergency = metrics.emergency
        traj.alpha_next.append(float(alpha))

        w = rng_ego.normal(0.0, params.sigma_w)
        ego = step_dynamics(
            ego, u_blend, params.dt, w=w,
            a_min=float(params.ego_a_min),
            a_max=float(params.ego_a_max)
        )

        if lead_profile.scenario in ("cut_in", "stop_and_go"):
            a_lead = lead_profile.get_acceleration(k * params.dt, lead.v, params.dt)
        elif params.lead_event_clock == "tick":
            a_lead = lead_profile.get_acceleration(k * params.dt, lead.v)
        else:
            a_lead = lead_profile.get_acceleration(lead.t, lead.v)
        lead = step_with_accel(lead, a_lead, params.dt)

        if timing is not None and step_t0 is not None:
            timing.total_step_ms.append((time.perf_counter() - step_t0) * 1000.0)

    traj.timing = timing

    if timing is not None and params.llm_verbose:
        summary = report_timing(timing, dt_ms=params.dt * 1000.0)
        print(f"[Timing {baseline_type}]", summary)

    if baseline_type in ('nesy', 'nesy_floor_strict', 'nesy_pred', 'nesy_pred_reject', 'envelope_only'):
        traj.intervention_summary = allocator.get_intervention_summary()

    traj.effective = eff

    return traj


ALLOCATOR_NAMES = ('classical', 'llm_only', 'nesy', 'simplex', 'nesy_floor_strict',
                   'nesy_pred', 'nesy_pred_reject', 'envelope_only')


def run_all_baselines(seed: int = 0,
                      params: ScenarioParams = None) -> Dict[str, Trajectory]:
    if params is None:
        params = ScenarioParams()
    return {name: run_baseline(name, seed, params) for name in ALLOCATOR_NAMES}

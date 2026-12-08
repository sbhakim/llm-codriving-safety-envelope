from dataclasses import dataclass
from math import cos, pi, sin
from typing import Optional

import numpy as np


LEAD_SCENARIOS = ("standard", "severe", "repeated", "cut_in", "stop_and_go")


@dataclass
class VehicleState:
    x: float  # position [m]
    v: float  # velocity [m/s]
    a: float  # acceleration [m/s^2]
    t: float  # time [s]


@dataclass
class SafetyMetrics:
    distance: float       # headway d = x_lead - x_ego [m]
    relative_v: float     # v_ego - v_lead [m/s]
    ttc: float            # time-to-collision [s]
    emergency: bool       # TTC <= tau_emerg
    robustness: float     # rho = d - d_min [m]


def step_dynamics(
    state: VehicleState,
    u: float,
    dt: float,
    w: float = 0.0,
    a_min: float = -6.0,
    a_max: float = 3.0
) -> VehicleState:
    """Point-mass update; the applied acceleration is clip(u + w, a_min, a_max)."""
    if dt <= 0:
        raise ValueError("dt must be > 0")

    a = float(np.clip(u + w, a_min, a_max))
    v_next = max(0.0, state.v + a * dt)
    x_next = state.x + state.v * dt
    t_next = state.t + dt
    return VehicleState(x=x_next, v=v_next, a=a, t=t_next)


class LeadVehicleProfile:
    """Scripted lead vehicle for the five test scenarios."""

    def __init__(
        self,
        scenario: str = "standard",
        v_cruise: float = 30.0,
        recover_accel: float = 2.5,
        ego_a_min: float = -6.0,
        feasibility_tolerance: float = 0.6,
        t_cut: float = 10.0,
        cut_gap_drop_m: float = 12.0,
    ):
        self.scenario = scenario.lower().strip()
        self.v_cruise = v_cruise
        self.recover_accel = recover_accel
        self.t_cut = t_cut
        self.cut_gap_drop_m = cut_gap_drop_m
        self.initial_speed = None

        if self.scenario == "standard":
            self.brake_accel = -6.5
            self.brake_intervals = [(10.0, 14.0)]
        elif self.scenario == "severe":
            self.brake_accel = -6.0
            self.brake_intervals = [(10.0, 15.0)]
        elif self.scenario == "repeated":
            self.brake_accel = -6.5
            self.brake_intervals = [(8.0, 11.0), (16.0, 19.0), (24.0, 27.0)]
        elif self.scenario == "cut_in":
            self.brake_accel = -4.0
            self.brake_intervals = [(self.t_cut, self.t_cut + 2.0)]
        elif self.scenario == "stop_and_go":
            self.initial_speed = 20.0
            self.speed_amplitude = 8.0
            self.speed_period_s = 12.0
            self.brake_accel = -6.0
            self.brake_intervals = [(18.0, 20.0)]
        else:
            raise ValueError(f"Unknown scenario: {scenario} (expected: {'|'.join(LEAD_SCENARIOS)})")

        # the lead should not out-brake the ego by more than the tolerance
        if self.brake_accel < (ego_a_min - feasibility_tolerance):
            raise ValueError(
                f"Infeasible: lead brake_accel={self.brake_accel} significantly exceeds "
                f"ego_a_min={ego_a_min} (tolerance={feasibility_tolerance}). "
                "Either increase ego braking authority or reduce lead braking."
            )

    def position_jump(self, t: float, dt: float) -> float:
        """Return the cut-in shift when t_cut falls in (t - dt, t]."""
        if self.scenario == "cut_in" and t - dt + 1e-9 < self.t_cut <= t + 1e-9:
            return -self.cut_gap_drop_m
        return 0.0

    def get_acceleration(self, t: float, v_lead: float, dt: Optional[float] = None) -> float:
        """Brake inside a brake interval, otherwise recover to cruise speed (or follow the stop-and-go wave)."""
        for brake_start, brake_end in self.brake_intervals:
            if brake_start <= t < brake_end:
                return float(self.brake_accel)

        if self.scenario == "stop_and_go":
            omega = 2.0 * pi / self.speed_period_s
            accel_limit = self.speed_amplitude * omega
            if dt is None:
                return accel_limit * cos(omega * t)
            # track the sinusoidal speed reference; after the hard brake, rejoin it within the same limits
            target_speed = self.initial_speed + self.speed_amplitude * sin(omega * (t + dt))
            return float(np.clip((target_speed - v_lead) / dt, -accel_limit, accel_limit))

        if v_lead < self.v_cruise:
            return float(self.recover_accel)
        return 0.0

    def describe(self) -> dict:
        description = {
            "scenario": self.scenario,
            "v_cruise": float(self.v_cruise),
            "recover_accel": float(self.recover_accel),
            "brake_accel": float(self.brake_accel),
            "brake_intervals": list(self.brake_intervals),
        }
        if self.scenario == "cut_in":
            description.update(t_cut=self.t_cut, cut_gap_drop_m=self.cut_gap_drop_m)
        elif self.scenario == "stop_and_go":
            description.update(initial_speed=self.initial_speed, speed_amplitude=self.speed_amplitude,
                               speed_period_s=self.speed_period_s)
        return description


def compute_metrics(
    ego: VehicleState,
    lead: VehicleState,
    d_min: float = 10.0,
    tau_emerg: float = 2.0,
    epsilon: float = 0.1
) -> SafetyMetrics:
    """Headway, closing speed, TTC (0 once the gap is closed, inf when opening) and robustness."""
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")

    distance = float(lead.x - ego.x)
    relative_v = float(ego.v - lead.v)

    if distance <= 0.0:
        ttc = 0.0
    elif relative_v > 0.0:
        ttc = distance / max(relative_v, epsilon)
    else:
        ttc = float("inf")

    emergency = bool(ttc <= tau_emerg)
    robustness = float(distance - d_min)

    return SafetyMetrics(
        distance=distance,
        relative_v=relative_v,
        ttc=float(ttc),
        emergency=emergency,
        robustness=robustness,
    )

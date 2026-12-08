from collections import deque
from dataclasses import dataclass, field
from math import ceil, expm1, sqrt
from typing import Deque, Optional, Tuple, Union
import numpy as np
from .vehicle import VehicleState


class AutomationController:
    """PD car-following controller for automation."""

    def __init__(self, kp: float = 0.30, kd: float = 0.80,
                 d0: float = 5.0, tau_h: float = 0.83,
                 a_min: float = -6.0, a_max: float = 3.0):
        self.kp = kp
        self.kd = kd
        self.d0 = d0
        self.tau_h = tau_h
        self.a_min = a_min
        self.a_max = a_max

    def compute_control(self, ego: VehicleState, lead: VehicleState) -> float:
        distance = lead.x - ego.x
        d_target = self.d0 + self.tau_h * ego.v
        e_d = distance - d_target
        e_v = ego.v - lead.v
        u = self.kp * e_d - self.kd * e_v

        return np.clip(u, self.a_min, self.a_max)


class HumanController:
    """Replay driver from the earlier paper: delayed automation command plus noise."""

    def __init__(self, dt: float, tau_delay: float = 0.3,
                 sigma_h: float = 0.3, beta_panic: float = 0.2,
                 a_min: float = -6.0, a_max: float = 3.0,
                 rng: Optional[np.random.Generator] = None):
        self.dt = dt
        self.sigma_h = sigma_h
        self.beta_panic = beta_panic
        self.a_min = a_min
        self.a_max = a_max
        self.rng = rng if rng is not None else np.random.default_rng()

        self.delay_steps = max(1, int(round(tau_delay / dt)))
        self.auto_buffer: Deque[float] = deque([0.0] * (self.delay_steps + 1), maxlen=self.delay_steps + 1)

    def compute_control(self, u_auto: float, emergency: bool) -> float:
        self.auto_buffer.append(u_auto)
        u_delayed = self.auto_buffer[0]

        u = (1.0 + self.beta_panic) * u_delayed if emergency else u_delayed
        u += self.rng.normal(0.0, self.sigma_h)
        return np.clip(u, self.a_min, self.a_max)


@dataclass
class HumanIDMController:
    """Intelligent Driver Model using delayed observations of the two vehicles."""

    dt: float
    reaction_time_s: float = 1.0
    distraction_rate_per_min: float = 0.0
    distraction_duration_s: Tuple[float, float] = (1.0, 2.5)
    sigma_h: float = 0.3
    beta_panic: float = 0.2
    tau_emerg: float = 2.0
    a_min: float = -6.0
    a_max: float = 3.0
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    v0: float = 30.0
    T: float = 1.5
    s0: float = 2.0
    a: float = 1.5
    b: float = 2.0
    delta: int = 4
    _observations: Deque[Tuple[float, float, float]] = field(init=False, repr=False)
    _distraction_probability: float = field(init=False, repr=False)
    _distraction_steps_left: int = field(init=False, default=0)
    _last_command: Optional[float] = field(init=False, default=None)

    def __post_init__(self) -> None:
        delay_steps = max(0, int(round(self.reaction_time_s / self.dt)))
        self._observations = deque(maxlen=delay_steps + 1)
        self._distraction_probability = -expm1(-self.distraction_rate_per_min * self.dt / 60.0)

    def compute_control(self, ego: VehicleState, lead: VehicleState,
                        u_auto: Optional[float] = None) -> float:
        """IDM on the delayed gap and speeds. Braking is amplified when the perceived TTC is
        below tau_emerg; during a distraction episode the last command is held. u_auto is unused."""
        self._observations.append((lead.x - ego.x, ego.v, lead.v))
        gap, v_ego, v_lead = self._observations[0]

        # draw noise every step so all allocators see the same noise for a given seed
        noise = self.rng.normal(0.0, self.sigma_h)
        if self._last_command is not None:
            if (self._distraction_steps_left == 0 and self._distraction_probability > 0.0
                    and self.rng.random() < self._distraction_probability):
                duration = self.rng.uniform(*self.distraction_duration_s)
                self._distraction_steps_left = ceil(duration / self.dt)
            if self._distraction_steps_left > 0:
                self._distraction_steps_left -= 1
                return self._last_command

        closing_speed = v_ego - v_lead
        approach_gap = v_ego * closing_speed / (2.0 * sqrt(self.a * self.b))
        desired_gap = self.s0 + max(0.0, v_ego * self.T + approach_gap)
        command = self.a * (1.0 - (v_ego / self.v0)**self.delta - (desired_gap / max(gap, 1e-6))**2)
        in_panic = gap <= 0.0 or (
            closing_speed > 0.0 and gap / max(closing_speed, 0.1) <= self.tau_emerg
        )
        if command < 0.0 and in_panic:
            command *= 1.0 + self.beta_panic

        self._last_command = float(np.clip(command + noise, self.a_min, self.a_max))
        return self._last_command


HUMAN_IDM_PROFILES = {
    "attentive": (0.8, 0.0),
    "delayed": (1.5, 0.0),
    "distracted": (1.0, 4.0),
}
HUMAN_PROFILES = ("replay", *HUMAN_IDM_PROFILES)


def make_human(profile: str, dt: float, rng: np.random.Generator) -> Union[HumanController, HumanIDMController]:
    if profile == "replay":
        return HumanController(dt=dt, rng=rng)
    if profile not in HUMAN_IDM_PROFILES:
        raise ValueError(f"Unknown human profile: {profile} (expected: {', '.join(HUMAN_PROFILES)})")
    reaction_time_s, distraction_rate_per_min = HUMAN_IDM_PROFILES[profile]
    return HumanIDMController(
        dt=dt, rng=rng, reaction_time_s=reaction_time_s,
        distraction_rate_per_min=distraction_rate_per_min,
    )

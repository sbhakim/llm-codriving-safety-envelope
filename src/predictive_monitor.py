"""Predictive envelope and rate-consistent projection.

For every target a on a grid, the blended loop is rolled out for H steps while authority ramps
from alpha_k toward a at the rate bound. psi(a) is the smallest predicted headway robustness.
The required authority alpha* is the smallest target whose whole upper set has psi >= delta.
The projection then keeps alpha_{k+1} inside [max(alpha_k - g, r_k, e_k alpha_k, alpha_nom), alpha_k + g],
where r_k is the first ramp step toward alpha*, so the rate bound is never relaxed.

Prediction assumptions: the automation uses the same PD law as AutomationController, the driver
holds the current command, and the lead either keeps its last acceleration or brakes at a_lead_worst.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class EnvelopeConfig:
    horizon_s: float = 5.0
    grid_step: float = 0.05
    delta: float = 0.0              # margin on psi [m]
    lead_model: str = "hold"        # 'hold' or 'worst'
    a_lead_worst: float = -6.5
    # empty envelope: 'least_violation' picks argmax psi (near-ties go toward alpha_k);
    # 'hold_authority' additionally never lets authority decrease
    infeasible_policy: str = "least_violation"
    tie_tol: float = 0.25           # [m]
    # same PD law as AutomationController
    kp: float = 0.30
    kd: float = 0.80
    d0: float = 5.0
    tau_h: float = 0.83
    a_min: float = -6.0
    a_max: float = 3.0


@dataclass
class EnvelopeResult:
    alpha_star: float
    feasible: bool
    psi_at_star: float
    psi_grid: np.ndarray = field(repr=False)


class PredictiveEnvelope:
    """Vectorised short-horizon rollout over a grid of target authorities."""

    def __init__(self, cfg: EnvelopeConfig, dt: float, gamma: float, d_min: float):
        self.cfg = cfg
        self.dt = float(dt)
        self.gamma = float(gamma)
        self.d_min = float(d_min)
        if not (cfg.tie_tol >= 0.0):
            raise ValueError(f"tie_tol must be >= 0, got {cfg.tie_tol!r}")
        if not (0.0 < cfg.grid_step <= 1.0) or abs(1.0 / cfg.grid_step - round(1.0 / cfg.grid_step)) > 1e-9:
            raise ValueError(f"grid_step must divide 1 exactly, got {cfg.grid_step!r}")
        if not (cfg.horizon_s >= dt > 0.0):
            raise ValueError(f"need horizon_s >= dt > 0, got {cfg.horizon_s!r}, {dt!r}")
        if cfg.lead_model not in ("hold", "worst"):
            raise ValueError(f"unknown lead_model {cfg.lead_model!r}")
        if cfg.infeasible_policy not in ("least_violation", "hold_authority"):
            raise ValueError(f"unknown infeasible_policy {cfg.infeasible_policy!r}")
        if not (np.isfinite(self.gamma) and self.gamma >= 0.0 and np.isfinite(self.gamma * self.dt)):
            raise ValueError(f"gamma must be finite and >= 0, got {gamma!r}")
        law = (cfg.kp, cfg.kd, cfg.d0, cfg.tau_h, cfg.a_min, cfg.a_max, cfg.a_lead_worst, cfg.delta)
        if not all(np.isfinite(v) for v in law) or not cfg.a_min < cfg.a_max:
            raise ValueError(f"automation law / margin parameters must be finite with a_min < a_max: {law!r}")
        if cfg.delta < 0.0 or not np.isfinite(self.d_min):
            raise ValueError(f"need delta >= 0 and finite d_min, got delta={cfg.delta!r}, d_min={self.d_min!r}")
        n = int(round(1.0 / cfg.grid_step))
        self.grid = np.linspace(0.0, 1.0, n + 1)
        self.H = max(1, int(round(cfg.horizon_s / dt)))

    def evaluate(self, x_ego: float, v_ego: float, x_lead: float, v_lead: float,
                 a_lead: float, u_human: float, alpha_k: float) -> EnvelopeResult:
        c = self.cfg
        dt, g = self.dt, self.gamma * self.dt
        targets = self.grid
        needed = [x_ego, v_ego, x_lead, v_lead, u_human, alpha_k] + ([a_lead] if c.lead_model == "hold" else [])
        if not np.all(np.isfinite(needed)):
            # no usable state: keep the current authority
            hold = float(np.clip(alpha_k, 0.0, 1.0)) if np.isfinite(alpha_k) else 1.0
            return EnvelopeResult(hold, False, float("nan"), np.full(targets.size, np.nan))
        m = targets.size

        xe = np.full(m, x_ego, dtype=float)
        ve = np.full(m, v_ego, dtype=float)
        xl = float(x_lead)
        vl = float(v_lead)
        # 'hold' uses the last measured lead acceleration, so a new brake shows up one tick later
        al = float(a_lead) if c.lead_model == "hold" else float(c.a_lead_worst)

        psi = np.full(m, np.inf)
        finite = np.ones(m, dtype=bool)
        diff = targets - alpha_k
        for j in range(1, self.H + 1):
            # alpha_k itself is applied on the first step
            alpha_j = alpha_k + np.clip(diff, -(j - 1) * g, (j - 1) * g)
            d = xl - xe
            u_a = np.clip(c.kp * (d - (c.d0 + c.tau_h * ve)) - c.kd * (ve - vl), c.a_min, c.a_max)
            u = alpha_j * u_a + (1.0 - alpha_j) * u_human
            a = np.clip(u, c.a_min, c.a_max)
            xe = xe + ve * dt
            ve = np.maximum(0.0, ve + a * dt)
            xl = xl + vl * dt
            vl = max(0.0, vl + al * dt)
            gap = (xl - xe) - self.d_min
            finite &= np.isfinite(gap) & np.isfinite(ve)
            psi = np.minimum(psi, gap)

        # an overflowed rollout must never count as feasible
        if not (np.all(np.isfinite(psi)) and finite.all()):
            hold = float(np.clip(alpha_k, 0.0, 1.0))
            return EnvelopeResult(hold, False, float("nan"), psi)
        ok = psi >= c.delta
        # a is admissible only if every a' >= a is ok
        upper_ok = np.flip(np.logical_and.accumulate(np.flip(ok)))
        if upper_ok.any():
            idx = int(np.argmax(upper_ok))
            return EnvelopeResult(float(targets[idx]), True, float(psi[idx]), psi)
        # empty envelope: least predicted violation, near-ties broken toward alpha_k,
        # but never swap a target with psi >= delta for one without
        near = np.flatnonzero(psi >= psi.max() - c.tie_tol)
        if psi.max() >= c.delta:
            near = near[psi[near] >= c.delta]
        best = int(near[np.argmin(np.abs(targets[near] - alpha_k))])
        return EnvelopeResult(float(targets[best]), False, float(psi[best]), psi)


def projection_bounds(alpha_k: float, alpha_star: float, emergency: bool, dt: float,
                      gamma: float, alpha_nominal: float = 0.0):
    """Return lo, hi and the name of the term that sets lo. A NaN alpha_star means hold alpha_k."""
    if not (np.isfinite(alpha_k) and 0.0 <= alpha_k <= 1.0):
        raise ValueError(f"current authority must be in [0, 1], got {alpha_k!r}")
    if not all(np.isfinite(v) for v in (dt, gamma, alpha_nominal)):
        raise ValueError(f"dt, gamma and alpha_nominal must be finite, got {(dt, gamma, alpha_nominal)!r}")
    g = float(gamma) * float(dt)
    if not (np.isfinite(g) and g >= 0.0):
        raise ValueError(f"rate step gamma*dt must be finite and >= 0, got {g!r}")
    a_star = float(np.clip(alpha_star, 0.0, 1.0)) if np.isfinite(alpha_star) else float(alpha_k)
    hi = min(1.0, alpha_k + g)
    ramp = alpha_k + float(np.clip(a_star - alpha_k, -g, g))
    terms = {"rate_limit": max(alpha_k - g, 0.0), "envelope": ramp,
             "monotonicity": alpha_k if emergency else 0.0,
             "nominal_floor": min(alpha_nominal, hi)}
    binding = max(terms, key=terms.get)
    lo = min(terms[binding], hi)
    return lo, hi, binding


def anticipatory_projection(alpha_prop: float, alpha_k: float, alpha_star: float,
                            emergency: bool, dt: float, gamma: float,
                            alpha_nominal: float = 0.0) -> float:
    """Clip the proposal into [lo, hi]; a non-finite proposal counts as HOLD."""
    lo, hi, _ = projection_bounds(alpha_k, alpha_star, emergency, dt, gamma, alpha_nominal)
    prop = float(alpha_prop) if np.isfinite(alpha_prop) else float(alpha_k)
    return float(np.clip(prop, lo, hi))


class PredictiveNeSyAllocator:
    """P (mode='project') and R (mode='reject'). R replaces any proposal outside [lo, hi] by the ramp step."""

    def __init__(self, eta: float, gamma: float, dt: float, d_min: float,
                 cfg: Optional[EnvelopeConfig] = None, alpha_nominal: float = 0.0,
                 mode: str = "project"):
        self.eta, self.gamma, self.dt = eta, gamma, dt
        self.alpha_nominal = float(alpha_nominal)
        self.mode = mode
        self.env = PredictiveEnvelope(cfg or EnvelopeConfig(), dt, gamma, d_min)
        self.intervention_count = 0
        self.infeasible_count = 0
        self.intervention_log: List[Dict[str, Any]] = []
        self.alpha_star_trace: List[float] = []

    def update(self, alpha_k: float, intent, emergency: bool, *, x_ego: float, v_ego: float,
               x_lead: float, v_lead: float, a_lead: float, u_human: float, step: int = -1) -> float:
        if not (np.isfinite(alpha_k) and 0.0 <= alpha_k <= 1.0):
            raise ValueError(f"current authority must be in [0, 1], got {alpha_k!r}")
        if intent.intent_type in ("INCREASE", "DECREASE"):
            prop = alpha_k + self.eta * (intent.target_alpha - alpha_k)
        else:
            prop = alpha_k
        prop = float(np.clip(prop, 0.0, 1.0)) if np.isfinite(prop) else float(alpha_k)

        res = self.env.evaluate(x_ego, v_ego, x_lead, v_lead, a_lead, u_human, alpha_k)
        self.alpha_star_trace.append(res.alpha_star)
        if not res.feasible:
            self.infeasible_count += 1

        # hold_authority policy: with an empty envelope, behave as in an emergency
        hold = (not res.feasible) and self.env.cfg.infeasible_policy == "hold_authority"
        required = max(res.alpha_star, alpha_k) if hold else res.alpha_star
        guarded = bool(emergency) or hold

        nxt = anticipatory_projection(prop, alpha_k, required, guarded,
                                      self.dt, self.gamma, self.alpha_nominal)
        if self.mode == "reject" and abs(nxt - prop) > 1e-9:
            g = self.gamma * self.dt
            ramp = alpha_k + float(np.clip(required - alpha_k, -g, g))
            nxt = anticipatory_projection(ramp, alpha_k, required, guarded,
                                          self.dt, self.gamma, self.alpha_nominal)
        self.last_required = required
        self.last_feasible = res.feasible
        self.last_proposed = prop

        if abs(nxt - prop) > 1e-6:
            self.intervention_count += 1
            lo, hi, binding = projection_bounds(alpha_k, required, guarded, self.dt, self.gamma,
                                                self.alpha_nominal)
            if self.mode == "reject":
                reason = "rejected"
            elif nxt >= hi - 1e-12 and prop > hi:
                reason = "rate_limit"
            else:
                reason = binding
            self.intervention_log.append({"step": step, "proposed": prop, "projected": nxt,
                                          "alpha_star": res.alpha_star, "feasible": res.feasible,
                                          "reason": reason})
        return nxt

    def get_intervention_summary(self) -> Dict[str, Any]:
        by_reason: Dict[str, int] = {"envelope": 0, "monotonicity": 0, "rate_limit": 0,
                                     "nominal_floor": 0, "rejected": 0}
        for e in self.intervention_log:
            by_reason[e["reason"]] = by_reason.get(e["reason"], 0) + 1
        return {"total_interventions": self.intervention_count, "by_reason": by_reason,
                "infeasible_ticks": self.infeasible_count}

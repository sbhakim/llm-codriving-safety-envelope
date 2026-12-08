from typing import Optional, Dict, Any, List
import numpy as np
from .llm_interface import AuthorityIntent


def project_invariants(alpha_prop: float, alpha_k: float,
                       emergency: bool, dt: float, gamma: float,
                       alpha_floor: float = 0.0, strict_rate: bool = False) -> float:
    """Clip the proposal to the rate interval, no decrease in an emergency, and at least alpha_floor.

    If the floor cannot be reached in one step, the default lets the floor win (the earlier monitor);
    strict_rate=True keeps the rate bound and reaches the floor over several steps.
    """
    if not (np.isfinite(gamma) and gamma >= 0.0 and np.isfinite(dt) and dt > 0.0):
        raise ValueError(f"need finite gamma >= 0 and dt > 0, got gamma={gamma!r}, dt={dt!r}")
    lo = alpha_k - gamma * dt
    hi = alpha_k + gamma * dt

    if emergency:
        lo = max(lo, alpha_k)

    lo = max(lo, float(alpha_floor))
    lo = max(lo, 0.0)
    hi = min(hi, 1.0)

    if lo > hi:
        if strict_rate:
            lo = hi
        else:
            hi = lo

    return float(np.clip(alpha_prop, lo, hi))


class ClassicalAllocator:
    """B1: rule-based allocator on TTC and distance thresholds."""

    def __init__(self, tau_up: float = 2.5, tau_down: float = 5.0,
                 d_down: float = 25.0, delta_alpha_up: float = 0.05,
                 delta_alpha_down: float = 0.02, alpha_min: float = 0.15,
                 sigma_alpha: float = 0.03,
                 rng: Optional[np.random.Generator] = None,
                 enforce_alpha_min: bool = False):
        self.tau_up = tau_up
        self.tau_down = tau_down
        self.d_down = d_down
        self.delta_alpha_up = delta_alpha_up
        self.delta_alpha_down = delta_alpha_down
        self.alpha_min = alpha_min
        self.sigma_alpha = sigma_alpha
        self.enforce_alpha_min = enforce_alpha_min
        self.rng = rng if rng is not None else np.random.default_rng()

    def update(self, alpha_k: float, ttc: float, distance: float) -> float:
        if ttc < self.tau_up:
            alpha_next = min(1.0, alpha_k + self.delta_alpha_up)
        elif ttc > self.tau_down and distance > self.d_down:
            alpha_next = max(self.alpha_min, alpha_k - self.delta_alpha_down)
        else:
            alpha_next = alpha_k

        alpha_next += self.rng.normal(0.0, self.sigma_alpha)

        floor = self.alpha_min if self.enforce_alpha_min else 0.0
        return float(np.clip(alpha_next, floor, 1.0))


class LLMOnlyAllocator:
    """B2: applies the LLM proposal directly, without a monitor."""

    def __init__(self, eta: float = 0.3, alpha_min: float = 0.0):
        self.eta = eta
        self.alpha_min = float(np.clip(alpha_min, 0.0, 1.0))

    def update(self, alpha_k: float, intent: AuthorityIntent) -> float:
        if intent.intent_type in ['INCREASE', 'DECREASE']:
            alpha_prop = alpha_k + self.eta * (intent.target_alpha - alpha_k)
        else:
            alpha_prop = alpha_k
        return float(np.clip(alpha_prop, self.alpha_min, 1.0))


class NeSyAllocator:
    """B3/B5: invariant monitor of the earlier paper, with emergency and violation floors."""

    def __init__(self, eta: float, gamma: float, dt: float,
                 alpha_floor_emergency: float = 0.80,
                 alpha_floor_violation: float = 0.80,
                 alpha_floor_nominal: float = 0.0,
                 strict_rate: bool = False):
        self.eta = eta
        self.gamma = gamma
        self.dt = dt
        self.alpha_floor_emergency = float(np.clip(alpha_floor_emergency, 0.0, 1.0))
        self.alpha_floor_violation = float(np.clip(alpha_floor_violation, 0.0, 1.0))
        self.alpha_floor_nominal = float(np.clip(alpha_floor_nominal, 0.0, 1.0))
        self.strict_rate = bool(strict_rate)

        self.intervention_count: int = 0
        self.intervention_log: List[Dict[str, Any]] = []
        self._eps: float = 1e-6

    def update(self, alpha_k: float, intent: AuthorityIntent, emergency: bool,
               robustness: float = 0.0, step: int = -1) -> float:
        if intent.intent_type in ['INCREASE', 'DECREASE']:
            alpha_prop = alpha_k + self.eta * (intent.target_alpha - alpha_k)
        else:
            alpha_prop = alpha_k

        alpha_prop = float(np.clip(alpha_prop, 0.0, 1.0))

        violation = (robustness < 0.0)
        alpha_floor = float(self.alpha_floor_nominal)
        if emergency:
            alpha_floor = max(alpha_floor, self.alpha_floor_emergency)
        elif violation:
            alpha_floor = max(alpha_floor, self.alpha_floor_violation)

        # the earlier monitor also blocks decreases while the headway is violated
        emergency_or_violation = bool(emergency) or violation
        alpha_next = project_invariants(
            alpha_prop, alpha_k, emergency_or_violation, self.dt, self.gamma, alpha_floor=alpha_floor,
            strict_rate=self.strict_rate,
        )

        if abs(alpha_next - alpha_prop) > self._eps:
            self.intervention_count += 1

            gamma_dt = float(self.gamma * self.dt)

            # first matching reason wins: floor, then monotonicity, then rate
            reason = "other_projection"
            if (alpha_prop + self._eps) < alpha_floor and (alpha_next + self._eps) >= alpha_floor:
                reason = "safety_floor"
            elif emergency_or_violation and (alpha_prop + self._eps) < alpha_k and (alpha_next + self._eps) >= alpha_k:
                reason = "monotonicity"
            elif abs(alpha_prop - alpha_k) > (gamma_dt + self._eps):
                reason = "rate_limit"

            self.intervention_log.append({
                "step": int(step),
                "proposed": float(alpha_prop),
                "projected": float(alpha_next),
                "delta": float(alpha_next - alpha_prop),
                "reason": reason,
                "emergency": bool(emergency),
                "violation": bool(violation),
                "robustness": float(robustness),
                "alpha_floor": float(alpha_floor),
                "gamma_dt": float(gamma_dt),
                "intent_type": str(intent.intent_type),
                "intent_target": float(intent.target_alpha),
                "intent_confidence": float(intent.confidence),
            })

        return alpha_next

    def get_intervention_summary(self) -> Dict[str, Any]:
        by_reason = {"safety_floor": 0, "monotonicity": 0, "rate_limit": 0, "other_projection": 0}
        deltas = []

        for x in self.intervention_log:
            r = x.get("reason", "other_projection")
            by_reason[r] = by_reason.get(r, 0) + 1
            deltas.append(abs(float(x.get("delta", 0.0))))

        return {
            "total_interventions": int(self.intervention_count),
            "by_reason": by_reason,
            "mean_abs_correction": float(np.mean(deltas)) if deltas else 0.0,
            "max_abs_correction": float(np.max(deltas)) if deltas else 0.0,
        }


class SimplexAllocator:
    """B4: Simplex-style switch. Full automation in an emergency, otherwise the LLM proposal; no rate bound."""

    def __init__(self, eta: float, alpha_min: float = 0.0):
        self.eta = eta
        self.alpha_min = float(np.clip(alpha_min, 0.0, 1.0))

    def update(self, alpha_k: float, intent: AuthorityIntent, emergency: bool) -> float:
        if emergency:
            return 1.0
        if intent.intent_type in ['INCREASE', 'DECREASE']:
            alpha_prop = alpha_k + self.eta * (intent.target_alpha - alpha_k)
        else:
            alpha_prop = alpha_k
        return float(np.clip(alpha_prop, self.alpha_min, 1.0))

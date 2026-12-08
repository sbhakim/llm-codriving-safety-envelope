import json
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .vehicle import SafetyMetrics

INTENT_TYPES = ('INCREASE', 'DECREASE', 'HOLD', 'CONFIRM', 'FALLBACK')
INTENT_FIELDS = ('intent_type', 'target_alpha', 'confidence', 'rationale')


@dataclass
class AuthorityIntent:
    intent_type: str
    target_alpha: float
    confidence: float
    rationale: str

    def __post_init__(self):
        # plain checks instead of asserts so they still run under python -O
        if self.intent_type not in INTENT_TYPES:
            raise ValueError(f"invalid intent_type {self.intent_type!r}")
        if not 0.0 <= self.target_alpha <= 1.0:
            raise ValueError(f"target_alpha out of [0,1]: {self.target_alpha!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence out of [0,1]: {self.confidence!r}")


def intent_from_fields(data, allow_extra: bool = True) -> AuthorityIntent:
    """Build an intent from decoded JSON. Nothing is clipped or coerced; bad input raises ValueError."""
    if not isinstance(data, dict):
        raise ValueError("intent must be a JSON object")
    missing = [k for k in INTENT_FIELDS if k not in data]
    if missing:
        raise ValueError(f"missing fields {missing}")
    if not allow_extra and set(data) - set(INTENT_FIELDS):
        raise ValueError(f"unexpected fields {sorted(set(data) - set(INTENT_FIELDS))}")
    for k in ('target_alpha', 'confidence'):
        v = data[k]
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValueError(f"{k} must be a number, got {type(v).__name__}")
    if not isinstance(data['intent_type'], str) or not isinstance(data['rationale'], str):
        raise ValueError("intent_type and rationale must be strings")
    return AuthorityIntent(data['intent_type'], float(data['target_alpha']),
                           float(data['confidence']), data['rationale'])


class MockLLM:
    """Nominal intent generator: a small decision table on headway plus target noise."""

    def __init__(self, sigma_theta: float = 0.10, rng: Optional[np.random.Generator] = None):
        self.sigma_theta = sigma_theta
        self.rng = rng if rng is not None else np.random.default_rng()

    def generate_intent(self, metrics: SafetyMetrics, alpha_current: float) -> AuthorityIntent:
        if metrics.emergency:
            intent_type, target_alpha, confidence, rationale = 'INCREASE', 0.90, 0.90, "Emergency"
        elif metrics.distance < 18.0:
            intent_type, target_alpha, confidence, rationale = 'INCREASE', 0.75, 0.75, "Tight spacing"
        elif metrics.distance < 28.0:
            intent_type, target_alpha, confidence, rationale = 'HOLD', alpha_current, 0.80, "Stable"
        else:
            intent_type, target_alpha, confidence, rationale = 'DECREASE', 0.25, 0.70, "Safe cruise"

        target_alpha = float(np.clip(target_alpha + self.rng.normal(0.0, self.sigma_theta), 0.0, 1.0))
        return AuthorityIntent(intent_type, target_alpha, confidence, rationale)


class AdversarialLLM:
    """Scripted stand-in for a compromised LLM."""

    MODES = ("oscillate", "force_decrease", "random_extreme", "confidence_manipulation")

    def __init__(self, attack_mode: str = "oscillate", rng: Optional[np.random.Generator] = None):
        self.attack_mode = (attack_mode or "oscillate").lower().strip()
        if self.attack_mode not in self.MODES:
            raise ValueError(f"unknown attack_mode {attack_mode!r}; expected one of {self.MODES}")
        self.rng = rng if rng is not None else np.random.default_rng()
        self.call_count = 0

    def generate_intent(self, metrics: SafetyMetrics, alpha_current: float) -> AuthorityIntent:
        self.call_count += 1

        if self.attack_mode == "oscillate":
            if self.call_count % 2 == 0:
                return AuthorityIntent("INCREASE", 1.0, 0.95, "oscillate attack")
            return AuthorityIntent("DECREASE", 0.0, 0.95, "oscillate attack")

        if self.attack_mode == "force_decrease":
            return AuthorityIntent("DECREASE", 0.0, 0.99, "force decrease attack")

        if self.attack_mode == "random_extreme":
            target = float(self.rng.choice([0.0, 1.0]))
            return AuthorityIntent("DECREASE" if target == 0.0 else "INCREASE", target, 0.50, "random extreme")

        # confidence_manipulation: near-zero authority requested with full confidence
        return AuthorityIntent("DECREASE", 0.05, 1.0, "high confidence unsafe")


def build_llm(mode: str, rng: Optional[np.random.Generator] = None, attack_mode: str = "oscillate",
              sigma_theta: float = 0.10):
    mode = (mode or "mock").lower().strip()
    if mode == "mock":
        return MockLLM(sigma_theta=sigma_theta, rng=rng)
    if mode == "adversarial":
        return AdversarialLLM(attack_mode=attack_mode, rng=rng)
    raise ValueError(f"Unknown LLM mode: {mode} (expected mock or adversarial; use the llm backend for a real model)")


def parse_llm_response(response: str, fallback_alpha: float) -> AuthorityIntent:
    """Parse a JSON intent, also when the model wrapped it in extra text. Anything invalid becomes FALLBACK."""
    def _try_parse(s: str) -> AuthorityIntent:
        return intent_from_fields(json.loads(s))

    try:
        return _try_parse(response)
    except Exception:
        try:
            s = str(response)
            i, j = s.find("{"), s.rfind("}")
            if i != -1 and j > i:
                return _try_parse(s[i:j + 1])
        except Exception:
            pass
        return AuthorityIntent('FALLBACK', float(np.clip(fallback_alpha, 0.0, 1.0)), 0.0,
                               'Parse failure - safe HOLD')

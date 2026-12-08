from typing import List

import numpy as np


def robustness(distance: float, d_min: float) -> float:
    """Robustness of G(d >= d_min) at one sample."""
    return distance - d_min


def compute_rho_min(distances: List[float], d_min: float) -> float:
    return float(np.min([robustness(d, d_min) for d in distances]))


def compute_satisfaction_rate(distances: List[float], d_min: float) -> float:
    """Fraction of samples with rho > 0."""
    if len(distances) == 0:
        return 0.0
    return sum(1 for d in distances if robustness(d, d_min) > 0) / len(distances)

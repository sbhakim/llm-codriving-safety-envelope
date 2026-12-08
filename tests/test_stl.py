import numpy as np
import pytest

from src.stl_monitor import compute_rho_min, compute_satisfaction_rate, robustness


class TestRobustness:

    def test_positive_robustness(self):
        distance = 25.0
        d_min = 10.0

        rho = robustness(distance, d_min)

        assert rho == pytest.approx(15.0)

    def test_zero_robustness(self):
        distance = 10.0
        d_min = 10.0

        rho = robustness(distance, d_min)

        assert rho == pytest.approx(0.0)

    def test_negative_robustness(self):
        distance = 5.0
        d_min = 10.0

        rho = robustness(distance, d_min)

        assert rho == pytest.approx(-5.0)


class TestComputeRhoMin:

    def test_single_distance(self):
        distances = [20.0]
        d_min = 10.0

        rho_min = compute_rho_min(distances, d_min)

        assert rho_min == pytest.approx(10.0)

    def test_all_positive_robustness(self):
        distances = [25.0, 30.0, 20.0, 28.0]
        d_min = 10.0

        rho_min = compute_rho_min(distances, d_min)

        # minimum is 20.0 - 10.0 = 10.0
        assert rho_min == pytest.approx(10.0)

    def test_mixed_robustness(self):
        distances = [25.0, 8.0, 15.0, 12.0]
        d_min = 10.0

        rho_min = compute_rho_min(distances, d_min)

        # minimum is 8.0 - 10.0 = -2.0
        assert rho_min == pytest.approx(-2.0)

    def test_all_negative_robustness(self):
        distances = [5.0, 3.0, 7.0, 2.0]
        d_min = 10.0

        rho_min = compute_rho_min(distances, d_min)

        # minimum is 2.0 - 10.0 = -8.0
        assert rho_min == pytest.approx(-8.0)


class TestComputeSatisfactionRate:

    def test_empty_list(self):
        distances = []
        d_min = 10.0

        sr = compute_satisfaction_rate(distances, d_min)

        assert sr == pytest.approx(0.0)

    def test_all_satisfied(self):
        distances = [15.0, 20.0, 25.0, 18.0]
        d_min = 10.0

        sr = compute_satisfaction_rate(distances, d_min)

        # all have rho > 0, so SR = 1.0
        assert sr == pytest.approx(1.0)

    def test_none_satisfied(self):
        distances = [5.0, 8.0, 3.0, 10.0]  # note: 10.0 gives rho=0, not > 0
        d_min = 10.0

        sr = compute_satisfaction_rate(distances, d_min)

        # none have rho > 0 (strictly), so SR = 0.0
        assert sr == pytest.approx(0.0)

    def test_mixed_satisfaction(self):
        distances = [15.0, 8.0, 20.0, 5.0, 25.0]
        d_min = 10.0

        sr = compute_satisfaction_rate(distances, d_min)

        # 3 out of 5 have rho > 0 (15, 20, 25), so SR = 0.6
        assert sr == pytest.approx(0.6)

    def test_boundary_case_exactly_at_dmin(self):
        # mix including exact boundary
        distances = [10.0, 15.0, 10.0, 20.0]
        d_min = 10.0

        sr = compute_satisfaction_rate(distances, d_min)

        # only 15.0 and 20.0 have rho > 0, so SR = 2/4 = 0.5
        assert sr == pytest.approx(0.5)

    def test_single_distance_satisfied(self):
        distances = [15.0]
        d_min = 10.0

        sr = compute_satisfaction_rate(distances, d_min)

        assert sr == pytest.approx(1.0)

    def test_single_distance_not_satisfied(self):
        distances = [8.0]
        d_min = 10.0

        sr = compute_satisfaction_rate(distances, d_min)

        assert sr == pytest.approx(0.0)


class TestEdgeCases:
    """Edge case and integration tests for monitoring utilities."""

    def test_robustness_with_zero_distance(self):
        distance = 0.0
        d_min = 10.0

        rho = robustness(distance, d_min)

        assert rho == pytest.approx(-10.0)

    def test_robustness_with_negative_distance(self):
        distance = -5.0
        d_min = 10.0

        rho = robustness(distance, d_min)

        assert rho == pytest.approx(-15.0)

    def test_robustness_with_large_values(self):
        distance = 1000.0
        d_min = 10.0

        rho = robustness(distance, d_min)

        assert rho == pytest.approx(990.0)

    def test_compute_rho_min_with_numpy_array(self):
        # list input (function converts internally)
        distances = [25.0, 15.0, 8.0, 30.0]
        d_min = 10.0

        rho_min = compute_rho_min(distances, d_min)

        # minimum is 8.0 - 10.0 = -2.0
        assert rho_min == pytest.approx(-2.0)

    def test_satisfaction_rate_large_trajectory(self):
        # simulate 300-step trajectory (30s @ 0.1s dt)
        np.random.seed(42)
        # Mix of safe (15-25m) and unsafe (5-9m) distances
        safe_distances = np.random.uniform(15.0, 25.0, 200)
        unsafe_distances = np.random.uniform(5.0, 9.0, 100)
        distances = np.concatenate([safe_distances, unsafe_distances]).tolist()
        d_min = 10.0

        sr = compute_satisfaction_rate(distances, d_min)

        # 200 out of 300 safe
        assert sr == pytest.approx(200.0 / 300.0)

    def test_rho_min_all_equal_distances(self):
        distances = [15.0, 15.0, 15.0, 15.0]
        d_min = 10.0

        rho_min = compute_rho_min(distances, d_min)

        assert rho_min == pytest.approx(5.0)

    def test_satisfaction_rate_alternating_pattern(self):
        # alternating 11.0 (safe) and 9.0 (unsafe)
        distances = [11.0, 9.0, 11.0, 9.0, 11.0, 9.0]
        d_min = 10.0

        sr = compute_satisfaction_rate(distances, d_min)

        # 3 out of 6 safe
        assert sr == pytest.approx(0.5)

    def test_consistency_between_metrics(self):
        distances = [25.0, 18.0, 12.0, 8.0, 15.0]
        d_min = 10.0

        rho_min = compute_rho_min(distances, d_min)
        sr = compute_satisfaction_rate(distances, d_min)

        # rho_min should be 8.0 - 10.0 = -2.0 (violation occurred)
        assert rho_min == pytest.approx(-2.0)
        # satisfaction rate: 4/5 have rho > 0 (25, 18, 12, 15), except 8
        assert sr == pytest.approx(0.8)
        # If rho_min < 0, satisfaction_rate must be < 1.0
        assert rho_min < 0.0
        assert sr < 1.0

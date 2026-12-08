import pytest

from src.vehicle import LeadVehicleProfile, VehicleState, compute_metrics, step_dynamics


class TestStepDynamics:

    def test_basic_euler_update(self):
        state = VehicleState(x=0.0, v=10.0, a=0.0, t=0.0)
        u = 2.0
        dt = 0.1

        next_state = step_dynamics(state, u, dt, w=0.0)

        assert next_state.x == pytest.approx(0.0 + 10.0 * 0.1)  # x + v*dt = 1.0
        assert next_state.v == pytest.approx(10.0 + 2.0 * 0.1)  # v + a*dt = 10.2
        assert next_state.a == pytest.approx(2.0)
        assert next_state.t == pytest.approx(0.1)

    def test_velocity_non_negative(self):
        state = VehicleState(x=10.0, v=0.1, a=0.0, t=0.0)
        u = -20.0  # large deceleration (clipped to -6.0)
        dt = 0.1

        next_state = step_dynamics(state, u, dt, w=0.0)

        # velocity should be clipped to 0 (0.1 + (-6.0)*0.1 = -0.5 -> 0.0)
        assert next_state.v == pytest.approx(0.0)
        assert next_state.v >= 0.0

    def test_acceleration_clipping_upper_bound(self):
        state = VehicleState(x=0.0, v=10.0, a=0.0, t=0.0)
        u = 10.0  # exceeds a_max
        dt = 0.1

        next_state = step_dynamics(state, u, dt, w=0.0, a_min=-6.0, a_max=3.0)

        # acceleration clipped to 3.0
        assert next_state.a == pytest.approx(3.0)

    def test_acceleration_clipping_lower_bound(self):
        state = VehicleState(x=0.0, v=10.0, a=0.0, t=0.0)
        u = -10.0  # exceeds a_min
        dt = 0.1

        next_state = step_dynamics(state, u, dt, w=0.0, a_min=-6.0, a_max=3.0)

        # acceleration clipped to -6.0
        assert next_state.a == pytest.approx(-6.0)

    def test_process_noise_added(self):
        state = VehicleState(x=0.0, v=10.0, a=0.0, t=0.0)
        u = 1.0
        w = 0.5
        dt = 0.1

        next_state = step_dynamics(state, u, dt, w=w, a_min=-6.0, a_max=3.0)

        # effective acceleration is u + w = 1.5
        assert next_state.a == pytest.approx(1.5)

    def test_invalid_dt_raises_error(self):
        state = VehicleState(x=0.0, v=10.0, a=0.0, t=0.0)

        # zero dt
        with pytest.raises(ValueError, match="dt must be > 0"):
            step_dynamics(state, u=0.0, dt=0.0)

        # negative dt
        with pytest.raises(ValueError, match="dt must be > 0"):
            step_dynamics(state, u=0.0, dt=-0.1)


class TestComputeMetrics:

    def test_relative_velocity_zero_ttc_infinite(self):
        # vehicles at same speed, ego behind lead
        ego = VehicleState(x=0.0, v=20.0, a=0.0, t=0.0)
        lead = VehicleState(x=30.0, v=20.0, a=0.0, t=0.0)

        metrics = compute_metrics(ego, lead, d_min=10.0, tau_emerg=2.0)

        assert metrics.distance == pytest.approx(30.0)
        assert metrics.relative_v == pytest.approx(0.0)
        assert metrics.ttc == float("inf")
        assert metrics.emergency is False

    def test_relative_velocity_negative_ttc_infinite(self):
        # ego slower, diverging
        ego = VehicleState(x=0.0, v=15.0, a=0.0, t=0.0)
        lead = VehicleState(x=30.0, v=25.0, a=0.0, t=0.0)

        metrics = compute_metrics(ego, lead, d_min=10.0, tau_emerg=2.0)

        assert metrics.relative_v == pytest.approx(-10.0)  # ego slower
        assert metrics.ttc == float("inf")
        assert metrics.emergency is False

    def test_distance_zero_ttc_zero_emergency(self):
        # collision scenario
        ego = VehicleState(x=30.0, v=25.0, a=0.0, t=0.0)
        lead = VehicleState(x=30.0, v=20.0, a=0.0, t=0.0)

        metrics = compute_metrics(ego, lead, d_min=10.0, tau_emerg=2.0)

        assert metrics.distance == pytest.approx(0.0)
        assert metrics.ttc == pytest.approx(0.0)
        assert metrics.emergency is True  # TTC=0 <= tau_emerg

    def test_distance_negative_ttc_zero(self):
        # ego overtook lead
        ego = VehicleState(x=35.0, v=25.0, a=0.0, t=0.0)
        lead = VehicleState(x=30.0, v=20.0, a=0.0, t=0.0)

        metrics = compute_metrics(ego, lead, d_min=10.0, tau_emerg=2.0)

        assert metrics.distance == pytest.approx(-5.0)
        assert metrics.ttc == pytest.approx(0.0)

    def test_ttc_calculation_approaching(self):
        # ego approaching lead
        ego = VehicleState(x=0.0, v=30.0, a=0.0, t=0.0)
        lead = VehicleState(x=20.0, v=20.0, a=0.0, t=0.0)
        epsilon = 0.1

        metrics = compute_metrics(ego, lead, d_min=10.0, tau_emerg=2.0, epsilon=epsilon)

        expected_ttc = 20.0 / max(10.0, epsilon)  # d / delta_v = 20 / 10 = 2.0
        assert metrics.distance == pytest.approx(20.0)
        assert metrics.relative_v == pytest.approx(10.0)
        assert metrics.ttc == pytest.approx(expected_ttc)

    def test_ttc_below_threshold_triggers_emergency(self):
        # approaching with low TTC
        ego = VehicleState(x=0.0, v=25.0, a=0.0, t=0.0)
        lead = VehicleState(x=15.0, v=20.0, a=0.0, t=0.0)
        tau_emerg = 3.0

        metrics = compute_metrics(ego, lead, d_min=10.0, tau_emerg=tau_emerg)

        # TTC = 15 / 5 = 3.0, exactly at threshold
        assert metrics.ttc == pytest.approx(3.0)
        assert metrics.emergency is True

    def test_ttc_above_threshold_no_emergency(self):
        # safe following
        ego = VehicleState(x=0.0, v=25.0, a=0.0, t=0.0)
        lead = VehicleState(x=50.0, v=20.0, a=0.0, t=0.0)
        tau_emerg = 2.0

        metrics = compute_metrics(ego, lead, d_min=10.0, tau_emerg=tau_emerg)

        # TTC = 50 / 5 = 10.0 >> tau_emerg
        assert metrics.ttc == pytest.approx(10.0)
        assert metrics.emergency is False

    def test_robustness_calculation(self):
        ego = VehicleState(x=0.0, v=20.0, a=0.0, t=0.0)
        lead = VehicleState(x=25.0, v=20.0, a=0.0, t=0.0)
        d_min = 10.0

        metrics = compute_metrics(ego, lead, d_min=d_min, tau_emerg=2.0)

        assert metrics.robustness == pytest.approx(25.0 - 10.0)  # 15.0

    def test_invalid_epsilon_raises_error(self):
        ego = VehicleState(x=0.0, v=25.0, a=0.0, t=0.0)
        lead = VehicleState(x=30.0, v=20.0, a=0.0, t=0.0)

        # zero epsilon
        with pytest.raises(ValueError, match="epsilon must be > 0"):
            compute_metrics(ego, lead, epsilon=0.0)

        # negative epsilon
        with pytest.raises(ValueError, match="epsilon must be > 0"):
            compute_metrics(ego, lead, epsilon=-0.1)


class TestLeadVehicleProfile:

    def test_standard_scenario_configuration(self):
        profile = LeadVehicleProfile(scenario="standard")

        assert profile.scenario == "standard"
        assert profile.brake_accel == pytest.approx(-6.5)
        assert profile.brake_intervals == [(10.0, 14.0)]
        assert profile.v_cruise == pytest.approx(30.0)
        assert profile.recover_accel == pytest.approx(2.5)

    def test_severe_scenario_configuration(self):
        profile = LeadVehicleProfile(scenario="severe")

        assert profile.scenario == "severe"
        assert profile.brake_accel == pytest.approx(-6.0)
        assert profile.brake_intervals == [(10.0, 15.0)]

    def test_repeated_scenario_configuration(self):
        profile = LeadVehicleProfile(scenario="repeated")

        assert profile.scenario == "repeated"
        assert profile.brake_accel == pytest.approx(-6.5)
        assert profile.brake_intervals == [(8.0, 11.0), (16.0, 19.0), (24.0, 27.0)]

    def test_invalid_scenario_raises_error(self):
        with pytest.raises(ValueError, match="Unknown scenario"):
            LeadVehicleProfile(scenario="invalid")

    def test_cruise_phase_before_brake(self):
        profile = LeadVehicleProfile(scenario="standard")

        # before braking interval
        assert profile.get_acceleration(t=5.0, v_lead=30.0) == pytest.approx(0.0)

    def test_brake_phase_standard(self):
        profile = LeadVehicleProfile(scenario="standard")

        # during braking (10.0 <= t < 14.0)
        assert profile.get_acceleration(t=10.0, v_lead=30.0) == pytest.approx(-6.5)
        assert profile.get_acceleration(t=12.0, v_lead=25.0) == pytest.approx(-6.5)
        assert profile.get_acceleration(t=13.9, v_lead=20.0) == pytest.approx(-6.5)

    def test_brake_phase_boundary_end(self):
        profile = LeadVehicleProfile(scenario="standard")

        # t=14.0 is NOT in [10.0, 14.0), should recover
        a = profile.get_acceleration(t=14.0, v_lead=25.0)
        assert a == pytest.approx(2.5)  # recovery, not braking

    def test_brake_phase_repeated_multiple_intervals(self):
        profile = LeadVehicleProfile(scenario="repeated")

        # first interval (8.0 <= t < 11.0)
        assert profile.get_acceleration(t=9.0, v_lead=30.0) == pytest.approx(-6.5)

        # second interval (16.0 <= t < 19.0)
        assert profile.get_acceleration(t=17.0, v_lead=25.0) == pytest.approx(-6.5)

        # third interval (24.0 <= t < 27.0)
        assert profile.get_acceleration(t=25.0, v_lead=20.0) == pytest.approx(-6.5)

    def test_recovery_phase_below_cruise(self):
        profile = LeadVehicleProfile(scenario="standard", v_cruise=30.0, recover_accel=2.5)

        # after braking, velocity below cruise
        assert profile.get_acceleration(t=15.0, v_lead=20.0) == pytest.approx(2.5)
        assert profile.get_acceleration(t=20.0, v_lead=28.0) == pytest.approx(2.5)

    def test_recovery_phase_at_cruise(self):
        profile = LeadVehicleProfile(scenario="standard", v_cruise=30.0)

        # velocity at or above cruise speed
        assert profile.get_acceleration(t=20.0, v_lead=30.0) == pytest.approx(0.0)
        assert profile.get_acceleration(t=20.0, v_lead=31.0) == pytest.approx(0.0)

    def test_recovery_between_repeated_intervals(self):
        profile = LeadVehicleProfile(scenario="repeated")

        # between first and second interval (t=12, v<30)
        assert profile.get_acceleration(t=12.0, v_lead=25.0) == pytest.approx(2.5)

        # between second and third interval (t=20, v<30)
        assert profile.get_acceleration(t=20.0, v_lead=22.0) == pytest.approx(2.5)

    def test_feasibility_guardrail_accepts_valid_scenario(self):
        # & act - standard scenario: brake=-6.5, ego_a_min=-6.0, tolerance=0.6
        # -6.5 > -6.0 - 0.6 = -6.6, so feasible
        profile = LeadVehicleProfile(scenario="standard", ego_a_min=-6.0)

        # should not raise
        assert profile.brake_accel == pytest.approx(-6.5)

    def test_feasibility_guardrail_rejects_infeasible_scenario(self):
        # & act & assert
        # brake=-6.5, ego_a_min=-5.0, tolerance=0.6
        # -6.5 < -5.0 - 0.6 = -5.6, so infeasible
        with pytest.raises(ValueError, match="Infeasible"):
            LeadVehicleProfile(scenario="standard", ego_a_min=-5.0, feasibility_tolerance=0.6)

    def test_feasibility_guardrail_with_custom_tolerance(self):
        # brake=-6.5, ego_a_min=-6.0, tolerance=1.0
        # -6.5 > -6.0 - 1.0 = -7.0, so feasible with larger tolerance
        profile = LeadVehicleProfile(
            scenario="standard",
            ego_a_min=-6.0,
            feasibility_tolerance=1.0
        )

        # should not raise
        assert profile.brake_accel == pytest.approx(-6.5)

    def test_describe_method_standard(self):
        profile = LeadVehicleProfile(scenario="standard", v_cruise=30.0, recover_accel=2.5)

        desc = profile.describe()

        assert desc["scenario"] == "standard"
        assert desc["v_cruise"] == pytest.approx(30.0)
        assert desc["recover_accel"] == pytest.approx(2.5)
        assert desc["brake_accel"] == pytest.approx(-6.5)
        assert desc["brake_intervals"] == [(10.0, 14.0)]

    def test_describe_method_repeated(self):
        profile = LeadVehicleProfile(scenario="repeated")

        desc = profile.describe()

        assert desc["scenario"] == "repeated"
        assert desc["brake_intervals"] == [(8.0, 11.0), (16.0, 19.0), (24.0, 27.0)]
        assert desc["brake_accel"] == pytest.approx(-6.5)

# tests/test_monitor.py
"""Tests for pre-rollout trajectory feasibility checks and runtime RNEA monitors."""
import pytest
import torch

import kinfast
from kinfast.collision_world import Sphere
from kinfast.dynamics_rnea import rnea
from kinfast.monitor import ResidualDynamicsMonitor, check_trajectory_feasibility
from kinfast.planning import CollisionChecker
from tests.test_dynamics import DYN_ARM


@pytest.fixture
def arm():
    return kinfast.load_string(DYN_ARM, dtype=torch.float64)


def _smooth_trajectory(arm, T: int = 40, amp: float = 0.25, duration: float = 2.0):
    t = torch.linspace(0.0, duration, T, dtype=torch.float64)
    w = 2.0 * torch.pi / duration
    q = torch.stack([amp * torch.sin(w * t), amp * torch.cos(w * t) - amp], dim=-1)
    if arm.dof > 2:
        pad = torch.zeros(T, arm.dof - 2, dtype=torch.float64)
        q = torch.cat([q, pad], dim=-1)
    qd = torch.gradient(q, spacing=(float(t[1] - t[0]),), dim=0)[0]
    qdd = torch.gradient(qd, spacing=(float(t[1] - t[0]),), dim=0)[0]
    return q, qd, qdd, float(t[1] - t[0])


def test_feasible_trajectory_passes(arm):
    q, qd, qdd, dt = _smooth_trajectory(arm, amp=0.15, duration=3.0)
    res = check_trajectory_feasibility(
        arm.chain, q, qd=qd, qdd=qdd, vel_limit=5.0, effort_limit=200.0
    )
    assert res["feasible"] is True
    assert res["pos_ok"] is True
    assert res["vel_ok"] is True
    assert res["torque_ok"] is True
    assert res["collision_ok"] is True
    assert float(res["max_pos_violation"]) == 0.0
    assert float(res["max_vel_ratio"]) < 1.0
    assert float(res["max_torque_ratio"]) < 1.0
    assert res["tau"].shape == q.shape


def test_position_limit_violation_detected(arm):
    q, qd, qdd, _ = _smooth_trajectory(arm)
    q_bad = q.clone()
    over = 0.35
    q_bad[10, 0] = arm.chain.upper[0] + over
    res = check_trajectory_feasibility(
        arm.chain, q_bad, qd=qd, qdd=qdd, vel_limit=10.0, effort_limit=500.0
    )
    assert res["pos_ok"] is False
    assert res["feasible"] is False
    assert abs(float(res["max_pos_violation"]) - over) < 1e-6


def test_velocity_limit_violation_from_dt(arm):
    # Fast trajectory: dt=0.01s with large amplitude exceeds vel_limit=1.0 rad/s.
    q, _, _, _ = _smooth_trajectory(arm, T=20, amp=0.6, duration=0.2)
    res = check_trajectory_feasibility(
        arm.chain, q, dt=0.2 / 19.0, vel_limit=1.0, effort_limit=1000.0
    )
    assert res["vel_ok"] is False
    assert res["feasible"] is False
    assert float(res["max_vel_ratio"]) > 1.0


def test_rnea_torque_limit_violation_detected(arm):
    q, qd, qdd, _ = _smooth_trajectory(arm, amp=0.1, duration=4.0)
    # Huge acceleration demands torque far above a tight effort limit.
    qdd_spike = qdd.clone()
    qdd_spike[5, 0] = 500.0
    res = check_trajectory_feasibility(
        arm.chain, q, qd=qd, qdd=qdd_spike, vel_limit=10.0, effort_limit=5.0
    )
    assert res["torque_ok"] is False
    assert res["feasible"] is False
    assert float(res["max_torque_ratio"]) > 1.0


def test_collision_violation_detected(arm):
    q, qd, qdd, _ = _smooth_trajectory(arm, amp=0.1, duration=3.0)
    ee_pos = arm.fk(q[len(q) // 2 : len(q) // 2 + 1])[0, :3, 3]
    spheres = arm.sphere_model({arm.ee_link: [(0.0, 0.0, 0.0, 0.08)]})
    obstacle = Sphere(center=ee_pos.tolist(), radius=0.08)
    checker = CollisionChecker(arm, spheres, world=[obstacle], self_collision=False)
    res = check_trajectory_feasibility(
        arm.chain, q, qd=qd, qdd=qdd, vel_limit=10.0, effort_limit=500.0, checker=checker
    )
    assert res["collision_ok"] is False
    assert res["feasible"] is False


def test_residual_monitor_conformal_calibration_and_fault_localization(arm):
    gen = torch.Generator().manual_seed(42)
    n_cal, n_test = 400, 400

    def sample_nominal(n: int):
        q = arm.random_configs(n, dtype=torch.float64)
        qd = 0.5 * torch.randn(n, arm.dof, generator=gen, dtype=torch.float64)
        qdd = 0.5 * torch.randn(n, arm.dof, generator=gen, dtype=torch.float64)
        tau_nom = rnea(arm.chain, q, qd, qdd)
        noise = 0.05 * torch.randn(n, arm.dof, generator=gen, dtype=torch.float64)
        return q, qd, qdd, tau_nom + noise

    mon = ResidualDynamicsMonitor(arm.chain, alpha=0.05)
    with pytest.raises(RuntimeError):
        q0, qd0, qdd0, tau0 = sample_nominal(4)
        mon.score(q0, qd0, qdd0, tau0)

    q_cal, qd_cal, qdd_cal, tau_cal = sample_nominal(n_cal)
    thresh = mon.calibrate(q_cal, qd_cal, qdd_cal, tau_cal)
    assert thresh > 0.0

    # Held-out nominal false-alarm rate should stay near alpha=0.05.
    q_te, qd_te, qdd_te, tau_te = sample_nominal(n_test)
    out_nom = mon.score(q_te, qd_te, qdd_te, tau_te)
    far = float(out_nom["alarm"].float().mean().item())
    assert far <= 0.12

    # Inject a clear torque disturbance on each joint k and verify localization.
    for k in range(arm.dof):
        tau_fault = tau_te[:16].clone()
        tau_fault[:, k] += 5.0
        out_fault = mon.score(q_te[:16], qd_te[:16], qdd_te[:16], tau_fault)
        assert bool(out_fault["alarm"].all().item()) is True
        assert bool((out_fault["top_joint"] == k).all().item()) is True


def test_robot_monitor_wiring(arm):
    q, qd, qdd, _ = _smooth_trajectory(arm, amp=0.1, duration=3.0)
    # Robot.check_trajectory_feasibility reads effort limits from robot.ir automatically.
    res = arm.check_trajectory_feasibility(q, qd=qd, qdd=qdd)
    assert "feasible" in res and "tau" in res
    mon = arm.residual_monitor(alpha=0.1)
    assert isinstance(mon, ResidualDynamicsMonitor)
    assert mon.alpha == pytest.approx(0.1)

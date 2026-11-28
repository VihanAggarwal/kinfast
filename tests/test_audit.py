# tests/test_audit.py
"""Tests for kinfast.audit: Delassus contact-projected inverse inertia,
zero-reset Maxwell-Betti control-Jacobian audits, and Weyl-law latent-geometry
diagnostics.
"""
import math

import pytest
import torch

import kinfast
from kinfast import audit as A
from kinfast import dynamics_rnea as R
from kinfast.compile import compile_robot
from kinfast.jacobian import jacobian
from kinfast.urdf.parse import parse_urdf_string
from tests.test_rnea import DYN_ARM, MIXED, _sample


def _chain(xml, dtype=torch.float64):
    return compile_robot(parse_urdf_string(xml), dtype=dtype)


def test_delassus_matches_crba_inverse_and_is_spd():
    chain = _chain(MIXED)
    q, _, _ = _sample(chain, 6, seed=1)
    M = R.crba(chain, q)
    M_inv = A.delassus_inverse_inertia(chain, q, eps=0.0)
    eye = torch.eye(chain.dof, dtype=torch.float64).unsqueeze(0).expand_as(M)
    assert torch.allclose(M @ M_inv, eye, atol=1e-10)
    assert torch.allclose(M_inv, M_inv.transpose(-1, -2), atol=1e-12)
    assert (torch.linalg.eigvalsh(M_inv) > 0.0).all()


def test_delassus_contact_projection_nullspace_and_psd():
    """With a pinned contact link, J_c M_proj^{-1} = 0 and M_proj^{-1} stays PSD."""
    chain = _chain(MIXED)
    q, _, _ = _sample(chain, 5, seed=2)
    lid = chain.link_names.index("d")
    M_proj = A.delassus_inverse_inertia(chain, q, contact_links=["d"], eps=1e-10)
    Jc = jacobian(chain, q, lid)[:, :3, :]
    assert torch.allclose(M_proj, M_proj.transpose(-1, -2), atol=1e-12)
    assert (torch.linalg.eigvalsh(M_proj) >= -1e-9).all()
    assert (Jc @ M_proj).abs().max() < 1e-7
    # Contact projection cannot increase kinetic mobility: M^{-1} - M_proj^{-1} >= 0.
    M_inv = A.delassus_inverse_inertia(chain, q, eps=1e-10)
    assert (torch.linalg.eigvalsh(M_inv - M_proj) >= -1e-9).all()


def test_delassus_gradient_matches_finite_differences():
    chain = _chain(DYN_ARM)
    q, _, _ = _sample(chain, 1, seed=3)
    w = torch.randn(chain.dof, chain.dof, generator=torch.Generator().manual_seed(9),
                    dtype=torch.float64)

    def loss(qv):
        return (A.delassus_inverse_inertia(chain, qv, contact_links=["l2"], eps=1e-6)[0] * w).sum()

    qg = q.clone().requires_grad_(True)
    loss(qg).backward()
    eps = 1e-6
    fd = torch.zeros_like(q)
    for k in range(chain.dof):
        d = torch.zeros_like(q)
        d[0, k] = eps
        fd[0, k] = (loss(q + d) - loss(q - d)) / (2 * eps)
    assert torch.allclose(qg.grad, fd, atol=1e-5)


def test_maxwell_betti_lower_bound_holds_for_arbitrary_perturbations():
    """psd_distance(B_hat) <= ||B_hat - B*||_F for any B* in the PSD cone."""
    chain = _chain(MIXED)
    q, _, _ = _sample(chain, 16, seed=4)
    dt = 0.02
    B_true = dt * A.delassus_inverse_inertia(chain, q, eps=1e-8)

    g = torch.Generator().manual_seed(5)
    B_hat = B_true + 0.05 * torch.randn(B_true.shape, generator=g, dtype=torch.float64)
    res = A.audit_control_jacobian(B_hat, chain=chain, q=q, dt=dt, eps=1e-8)
    true_err = torch.linalg.norm(B_hat - B_true, ord="fro", dim=(-1, -2))
    assert (res["psd_distance"] <= true_err + 1e-12).all()

    # Exact B_true has zero error, unit mag_ratio, unit cosine, zero PSD distance.
    exact = A.audit_control_jacobian(B_true, chain=chain, q=q, dt=dt, eps=1e-8)
    assert exact["psd_distance"].max() < 1e-12
    assert exact["rel_error"].max() < 1e-10
    assert torch.allclose(exact["mag_ratio"], torch.ones_like(exact["mag_ratio"]), atol=1e-10)
    assert torch.allclose(exact["cosine"], torch.ones_like(exact["cosine"]), atol=1e-10)


def test_audit_catches_silent_zero_jacobian_and_handles_gear_ratios():
    """B_hat = 0 passes PSD symmetry, so URDF scale (mag_ratio) must flag it."""
    chain = _chain(MIXED)
    q, _, _ = _sample(chain, 4, seed=6)
    dt = 0.02
    gear = torch.tensor([120.0, 90.0, 60.0, 30.0], dtype=torch.float64)
    B_true = dt * A.delassus_inverse_inertia(chain, q, eps=1e-8) * gear.reshape(1, 1, -1)

    # With gear ratios passed, B_true still has zero PSD distance and zero error.
    ok = A.audit_control_jacobian(B_true, chain=chain, q=q, dt=dt, gear=gear, eps=1e-8)
    assert ok["psd_distance"].max() < 1e-11
    assert ok["rel_error"].max() < 1e-10

    # A confounded imitation model with B_hat = 0.03 * B_true passes PSD symmetry
    # yet is caught immediately by mag_ratio = 0.03 and rel_error = 0.97.
    blind = A.audit_control_jacobian(0.03 * B_true, chain=chain, q=q, dt=dt, gear=gear, eps=1e-8)
    assert blind["psd_distance"].max() < 1e-11
    assert torch.allclose(blind["mag_ratio"], torch.full_like(blind["mag_ratio"], 0.03), atol=1e-6)
    assert torch.allclose(blind["rel_error"], torch.full_like(blind["rel_error"], 0.97), atol=1e-6)


def test_latent_geometry_zero_for_affine_and_grows_with_dz_on_moment_curve():
    """Affine encoders have zero bending; isotropic trigonometric moment curves
    exhibit strict monotonic curvature growth with d_z as predicted by Weyl's law."""
    g = torch.Generator().manual_seed(7)
    s = torch.randn(512, 4, generator=g, dtype=torch.float64)
    s_next = s + 0.05 * torch.randn(512, 4, generator=g, dtype=torch.float64)
    W = torch.randn(4, 16, generator=g, dtype=torch.float64)
    affine = lambda x: x @ W

    aff_res = A.audit_latent_geometry(affine, s, s_next=s_next, eps=1e-2, max_secant_samples=8,
                                      generator=torch.Generator().manual_seed(0))
    assert aff_res["bending_ratio"].item() < 1e-12
    assert aff_res["secant_off_manifold"].item() < 1e-10

    # 1D circle embedded as an isotropic trigonometric moment curve in R^{2k}:
    # E(theta) = sqrt(2) [cos(theta), sin(theta), ..., cos(k theta), sin(k theta)]
    # achieves Cov(E) = I_{2k} with bending ratio growing monotonically in k.
    theta = torch.linspace(0.0, 2.0 * math.pi, 1024, dtype=torch.float64)[:-1].unsqueeze(1)
    bends = []
    for k in (1, 2, 4, 8):
        freqs = torch.arange(1, k + 1, dtype=torch.float64).unsqueeze(0)

        def moment_enc(t, f=freqs):
            ang = t * f
            return math.sqrt(2.0) * torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)

        res = A.audit_latent_geometry(moment_enc, theta, eps=1e-3,
                                      generator=torch.Generator().manual_seed(11))
        assert abs(res["effective_rank"].item() - 2 * k) < 0.05
        bends.append(res["bending_ratio"].item())
    assert bends[0] < bends[1] < bends[2] < bends[3]


def test_encoder_flatness_loss_is_differentiable():
    net = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.SiLU(), torch.nn.Linear(32, 16))
    s = torch.randn(32, 4)
    loss = A.encoder_flatness_loss(net, s, eps=5e-2, generator=torch.Generator().manual_seed(0))
    loss.backward()
    assert loss.item() > 0.0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_robot_convenience_wiring_for_rnea_and_audit():
    robot = kinfast.load_string(DYN_ARM, dtype=torch.float64)
    q = robot.random_configs(3, dtype=torch.float64)
    qd = torch.randn(3, robot.dof, dtype=torch.float64)
    qdd = torch.randn(3, robot.dof, dtype=torch.float64)
    assert torch.allclose(robot.rnea(q, qd, qdd), robot.inverse_dynamics(q, qd, qdd), atol=1e-8)
    assert torch.allclose(robot.crba(q), robot.mass_matrix(q), atol=1e-8)
    M_inv = robot.delassus_inverse_inertia(q)
    assert M_inv.shape == (3, robot.dof, robot.dof)
    rep = robot.audit_control_jacobian(0.02 * M_inv, q, dt=0.02)
    assert rep["rel_error"].max() < 1e-9

# src/kinfast/monitor.py
"""Pre-rollout trajectory feasibility checks and runtime RNEA residual monitors.

Learned policies (VLAs, diffusion policies, world-model planners) often propose
action chunks that look smooth in joint space yet violate velocity limits,
exceed actuator effort limits under gravity and inertia, or collide with the
environment. Once deployed, hardware drift, payload changes, or actuator faults
also break the nominal dynamics.

This module provides two lightweight, zero-training verifiers built directly on
kinfast's compiled kinematics and O(n) recursive Newton-Euler dynamics:

  check_trajectory_feasibility  pre-rollout gate for joint, velocity, torque,
                                and optional collision constraints
  ResidualDynamicsMonitor       split-conformal per-joint RNEA residual monitor
                                for runtime anomaly detection and fault
                                localization
"""
from __future__ import annotations

import torch

from kinfast.compile import CompiledChain
from kinfast.dynamics_rnea import rnea


def _resolve_limit(limit, dof: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
    if limit is None:
        return None
    t = torch.as_tensor(limit, dtype=dtype, device=device)
    if t.dim() == 0:
        t = t.expand(dof)
    if t.shape != (dof,):
        raise ValueError(f"limit must be scalar or shape ({dof},), got {tuple(t.shape)}")
    return t


def check_trajectory_feasibility(
    chain: CompiledChain,
    q: torch.Tensor,
    qd: torch.Tensor | None = None,
    qdd: torch.Tensor | None = None,
    dt: float | None = None,
    vel_limit=None,
    effort_limit=None,
    checker=None,
    gravity=True,
    tol: float = 1e-6,
) -> dict[str, torch.Tensor | bool]:
    """Check a proposed trajectory (T, dof) against joint, velocity, torque, and collision limits.

    Evaluates the entire horizon in one batched pass before execution on
    hardware. If `qd` or `qdd` are omitted and `dt` is given, they are
    estimated by finite differences along the trajectory. Velocity limits
    default to `chain.vmax` (entries <= 0 are treated as unconstrained).
    Torque demand is evaluated with O(n) `rnea(chain, q, qd, qdd)` whenever
    the chain has nonzero mass or inertia, and compared against `effort_limit`
    when provided (entries <= 0 or non-finite are treated as unconstrained).
    If a `CollisionChecker` (or callable returning a `(T,)` bool tensor) is
    passed as `checker`, clearance along the horizon is checked as well.
    """
    if q.dim() != 2 or q.shape[1] != chain.dof:
        raise ValueError(f"q must have shape (T, {chain.dof}), got {tuple(q.shape)}")
    T = q.shape[0]
    dtype, device = q.dtype, q.device

    lo = chain.lower.to(device=device, dtype=dtype)
    hi = chain.upper.to(device=device, dtype=dtype)
    pos_low_viol = torch.clamp(lo - q, min=0.0)
    pos_high_viol = torch.clamp(q - hi, min=0.0)
    max_pos_violation = torch.maximum(pos_low_viol, pos_high_viol).max()
    pos_ok = bool(max_pos_violation.item() <= tol)

    if qd is None and dt is not None and T >= 2:
        qd = torch.gradient(q, spacing=(float(dt),), dim=0)[0]
    if qdd is None and qd is not None and dt is not None and T >= 2:
        qdd = torch.gradient(qd, spacing=(float(dt),), dim=0)[0]

    vel_lim = _resolve_limit(vel_limit, chain.dof, dtype, device)
    if vel_lim is None:
        vel_lim = chain.vmax.to(device=device, dtype=dtype)
    has_vel_lim = torch.isfinite(vel_lim) & (vel_lim > 0)
    if qd is not None and has_vel_lim.any():
        vel_ratio = qd[:, has_vel_lim].abs() / vel_lim[has_vel_lim]
        max_vel_ratio = vel_ratio.max()
        vel_ok = bool(max_vel_ratio.item() <= 1.0 + tol)
    else:
        max_vel_ratio = torch.zeros((), dtype=dtype, device=device)
        vel_ok = True

    eff_lim = _resolve_limit(effort_limit, chain.dof, dtype, device)
    has_inertia = bool(
        (chain.link_mass.abs().sum() > 0) or (chain.link_inertia.abs().sum() > 0)
    )
    if has_inertia:
        qd_use = torch.zeros_like(q) if qd is None else qd.to(device=device, dtype=dtype)
        qdd_use = torch.zeros_like(q) if qdd is None else qdd.to(device=device, dtype=dtype)
        tau = rnea(chain, q, qd_use, qdd_use, gravity=gravity)
    else:
        tau = None

    if tau is not None and eff_lim is not None:
        has_eff_lim = torch.isfinite(eff_lim) & (eff_lim > 0)
        if has_eff_lim.any():
            torque_ratio = tau[:, has_eff_lim].abs() / eff_lim[has_eff_lim]
            max_torque_ratio = torque_ratio.max()
            torque_ok = bool(max_torque_ratio.item() <= 1.0 + tol)
        else:
            max_torque_ratio = torch.zeros((), dtype=dtype, device=device)
            torque_ok = True
    else:
        max_torque_ratio = torch.zeros((), dtype=dtype, device=device)
        torque_ok = True

    if checker is not None:
        res = checker(q)
        collision_ok = bool(torch.as_tensor(res).all().item())
    else:
        collision_ok = True

    out: dict[str, torch.Tensor | bool] = {
        "feasible": bool(pos_ok and vel_ok and torque_ok and collision_ok),
        "pos_ok": pos_ok,
        "vel_ok": vel_ok,
        "torque_ok": torque_ok,
        "collision_ok": collision_ok,
        "max_pos_violation": max_pos_violation,
        "max_vel_ratio": max_vel_ratio,
        "max_torque_ratio": max_torque_ratio,
    }
    if tau is not None:
        out["tau"] = tau
    return out


class ResidualDynamicsMonitor:
    """Split-conformal runtime monitor over O(n) RNEA torque residuals.

    Compares measured or commanded joint torques `tau` against rigid-body
    inverse dynamics `rnea(chain, q, qd, qdd)`. On a nominal calibration set
    the per-joint residual scale and split-conformal quantile threshold are
    fitted for a target miscoverage rate `alpha` (giving a distribution-free
    false-alarm bound <= alpha under exchangeability). At runtime, `score`
    flags dynamics shift (payload change, actuator degradation, unexpected
    contact) and identifies the joint with the largest normalized residual.
    """

    def __init__(self, chain: CompiledChain, alpha: float = 0.05, gravity=True):
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.chain = chain
        self.alpha = float(alpha)
        self.gravity = gravity
        self.scale: torch.Tensor | None = None
        self.threshold: float | None = None

    def residual(self, q: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Per-joint Newton-Euler torque residual tau - rnea(q, qd, qdd). Shape (B, dof)."""
        tau_nom = rnea(self.chain, q, qd, qdd, gravity=self.gravity)
        return tau.to(device=q.device, dtype=q.dtype) - tau_nom

    def calibrate(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        qdd: torch.Tensor,
        tau: torch.Tensor,
        eps: float = 1e-4,
    ) -> float:
        """Fit per-joint normalization and split-conformal threshold on nominal data."""
        with torch.no_grad():
            res = self.residual(q, qd, qdd, tau)
            scale = res.std(dim=0).clamp_min(eps)
            scores = torch.linalg.norm(res / scale.unsqueeze(0), dim=-1)
            n = scores.numel()
            if n == 0:
                raise ValueError("calibration set must be non-empty")
            # Finite-sample split-conformal quantile: ceil((n+1)*(1-alpha))/n.
            level = min(1.0, ((n + 1) * (1.0 - self.alpha)) / n)
            sorted_s, _ = torch.sort(scores)
            idx = min(n - 1, max(0, int(torch.ceil(torch.tensor(level * n)).item()) - 1))
            self.scale = scale
            self.threshold = float(sorted_s[idx].item())
        return self.threshold

    def score(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        qdd: torch.Tensor,
        tau: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Score runtime states, flag conformal alarms, and localize the top drifting joint."""
        if self.scale is None or self.threshold is None:
            raise RuntimeError("call calibrate() before score()")
        res = self.residual(q, qd, qdd, tau)
        scale = self.scale.to(device=res.device, dtype=res.dtype)
        normed = (res / scale.unsqueeze(0)).abs()
        total = torch.linalg.norm(normed, dim=-1)
        alarm = total > self.threshold
        top_joint = normed.argmax(dim=-1)
        return {
            "residual": res,
            "normalized_residual": normed,
            "score": total,
            "alarm": alarm,
            "top_joint": top_joint,
        }

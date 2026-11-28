# src/kinfast/audit.py
"""Zero-reset physics and latent-geometry audits for learned robot world models.

Learned robot world models can achieve very low one-step prediction error while
still failing on counterfactual action perturbations (ignoring actions on
imitation data, or drifting off the encoded manifold during latent rollouts).
This module provides differentiable, reset-free diagnostics built on kinfast's
O(n) rigid-body dynamics:

  delassus_inverse_inertia  M(q)^{-1} and contact-projected M_proj^{-1}(q)
  audit_control_jacobian    Maxwell-Betti PSD lower bound + URDF scale check
  encoder_flatness_loss     scale-invariant extrinsic bending ratio for E(s)
  audit_latent_geometry     effective rank, bending ratio, secant off-manifold

Everything is batched, differentiable, and follows the caller's dtype/device.
"""
from __future__ import annotations

import torch

from kinfast.compile import CompiledChain
from kinfast.dynamics_rnea import crba
from kinfast.jacobian import jacobian


def _resolve_link_ids(chain: CompiledChain, contact_links) -> list[int]:
    ids = []
    for lk in contact_links:
        if isinstance(lk, int):
            ids.append(lk)
        else:
            ids.append(chain.link_names.index(lk))
    return ids


def delassus_inverse_inertia(
    chain: CompiledChain,
    q: torch.Tensor,
    contact_links: list[int | str] | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Inverse mass matrix M(q)^{-1}, optionally projected onto contact nullspace.

    Returns (B, dof, dof). Without `contact_links`, this is the symmetric
    positive-definite inverse of `crba(chain, q)`. With `contact_links`, the
    linear velocity Jacobians J_c of those links are stacked and projected out
    through the Delassus matrix G_c = J_c M^{-1} J_c^T:

        M_proj^{-1} = M^{-1} - M^{-1} J_c^T (G_c + eps I)^{-1} J_c M^{-1}

    which remains symmetric positive semidefinite and satisfies J_c M_proj^{-1}
    = 0 in the limit eps -> 0.
    """
    if chain.dof == 0:
        return torch.zeros(q.shape[0], 0, 0, dtype=q.dtype, device=q.device)
    M = crba(chain, q)
    eye_q = torch.eye(chain.dof, dtype=q.dtype, device=q.device).unsqueeze(0)
    L = torch.linalg.cholesky(M + eps * eye_q)
    M_inv = torch.cholesky_inverse(L)
    M_inv = 0.5 * (M_inv + M_inv.transpose(-1, -2))

    if not contact_links:
        return M_inv

    link_ids = _resolve_link_ids(chain, contact_links)
    J_blocks = [jacobian(chain, q, lid)[:, :3, :] for lid in link_ids]
    Jc = torch.cat(J_blocks, dim=1)                                 # (B, 3k, dof)
    Minv_JcT = M_inv @ Jc.transpose(-1, -2)                         # (B, dof, 3k)
    G = Jc @ Minv_JcT                                               # (B, 3k, 3k)
    eye_c = torch.eye(G.shape[-1], dtype=q.dtype, device=q.device).unsqueeze(0)
    corr = Minv_JcT @ torch.linalg.solve(G + eps * eye_c, Minv_JcT.transpose(-1, -2))
    M_proj = M_inv - corr
    return 0.5 * (M_proj + M_proj.transpose(-1, -2))


def audit_control_jacobian(
    B_hat: torch.Tensor,
    chain: CompiledChain | None = None,
    q: torch.Tensor | None = None,
    dt: float | None = None,
    gear: torch.Tensor | None = None,
    contact_links: list[int | str] | None = None,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Reset-free counterfactual audit of a learned 1-step control Jacobian.

    `B_hat` has shape (B, dof, dof) or (dof, dof) and represents d(qd')/d(u)
    for a learned dynamics model. For any rigid body with unit gear gains under
    frictionless or sticking contact, the true Jacobian B* = dt M_proj^{-1}(q)
    lies in the symmetric positive semidefinite (PSD) cone (Maxwell-Betti
    reciprocity). By Frobenius orthogonality of symmetric and skew-symmetric
    matrices, the distance from B_hat to the PSD cone is an exact, reset-free
    lower bound on ||B_hat - B*||_F without knowing M(q) or resetting the robot:

        psd_distance = sqrt(||B_skew||_F^2 + ||(B_sym)_-||_F^2) <= ||B_hat - B*||_F

    Because B_hat = 0 trivially satisfies PSD symmetry while ignoring actions,
    supplying `chain`, `q`, and `dt` (plus optional per-joint `gear` gains)
    adds an analytical scale and direction comparison against kinfast's exact
    B*(q) = dt M_proj^{-1}(q) diag(gear).
    """
    single = B_hat.dim() == 2
    B = B_hat.unsqueeze(0) if single else B_hat
    if B.dim() != 3 or B.shape[-1] != B.shape[-2]:
        raise ValueError(f"B_hat must have shape (B, dof, dof) or (dof, dof), got {tuple(B_hat.shape)}")

    # Unscale gear gains if provided so the PSD cone check applies to B_hat G^{-1}.
    B_phys = B
    if gear is not None:
        g = gear.to(device=B.device, dtype=B.dtype).reshape(1, 1, -1)
        B_phys = B / g

    B_sym = 0.5 * (B_phys + B_phys.transpose(-1, -2))
    B_skew = 0.5 * (B_phys - B_phys.transpose(-1, -2))
    eigs = torch.linalg.eigvalsh(B_sym)
    neg_eigs = torch.clamp(eigs, max=0.0)

    skew_sq = (B_skew * B_skew).sum(dim=(-1, -2))
    neg_sq = (neg_eigs * neg_eigs).sum(dim=-1)
    psd_dist = torch.sqrt(torch.clamp(skew_sq + neg_sq, min=0.0))
    b_norm = torch.linalg.norm(B_phys, ord="fro", dim=(-1, -2))
    rel_asym = torch.linalg.norm(B_skew, ord="fro", dim=(-1, -2)) / (b_norm + 1e-12)
    min_eig = eigs[..., 0]

    out: dict[str, torch.Tensor] = {
        "psd_distance": psd_dist,
        "rel_asymmetry": rel_asym,
        "min_sym_eig": min_eig,
    }

    if chain is not None and q is not None and dt is not None:
        q_in = q.unsqueeze(0) if q.dim() == 1 else q
        M_inv = delassus_inverse_inertia(chain, q_in, contact_links=contact_links, eps=eps)
        B_ref = float(dt) * M_inv.to(device=B.device, dtype=B.dtype)
        if gear is not None:
            g = gear.to(device=B.device, dtype=B.dtype).reshape(1, 1, -1)
            B_ref = B_ref * g
        ref_norm = torch.linalg.norm(B_ref, ord="fro", dim=(-1, -2))
        hat_norm = torch.linalg.norm(B, ord="fro", dim=(-1, -2))
        err_norm = torch.linalg.norm(B - B_ref, ord="fro", dim=(-1, -2))
        dot = (B * B_ref).sum(dim=(-1, -2))
        out["rel_error"] = err_norm / (ref_norm + 1e-12)
        out["mag_ratio"] = hat_norm / (ref_norm + 1e-12)
        out["cosine"] = dot / (hat_norm * ref_norm + 1e-12)
        out["B_ref"] = B_ref

    if single:
        out = {k: v.squeeze(0) for k, v in out.items()}
    return out


def encoder_flatness_loss(
    encode_fn,
    s: torch.Tensor,
    eps: float = 1e-2,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Scale-invariant extrinsic bending ratio for a latent encoder E: R^n -> R^{d_z}.

    Computes E[||E(s+e) - 2 E(s) + E(s-e)||^2] / (E[||E(s+e) - E(s-e)||^2] + 1e-8)
    for isotropic finite-difference probes e of scale `eps` (normalized by the
    per-dimension standard deviation of `s`). Zero for any affine embedding and
    strictly positive whenever an over-parameterized encoder (d_z > n) folds
    the state manifold to fill extra latent dimensions. Differentiable in `E`.
    """
    if s.dim() != 2:
        raise ValueError(f"s must have shape (B, n), got {tuple(s.shape)}")
    s_std = s.detach().std(dim=0, keepdim=True).clamp_min(1e-6)
    noise = torch.randn(s.shape, dtype=s.dtype, device=s.device, generator=generator)
    delta = noise * (eps * s_std)
    z0 = encode_fn(s)
    zp = encode_fn(s + delta)
    zm = encode_fn(s - delta)
    bend = ((zp - 2.0 * z0 + zm) ** 2).sum(dim=-1).mean()
    tang = ((zp - zm) ** 2).sum(dim=-1).mean() + 1e-8
    return bend / tang


def audit_latent_geometry(
    encode_fn,
    s: torch.Tensor,
    s_next: torch.Tensor | None = None,
    eps: float = 1e-2,
    max_secant_samples: int = 32,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Audit effective rank, extrinsic curvature, and secant off-manifold drift.

    For an encoder E: R^n -> R^{d_z} trained with isotropic anti-collapse
    regularizers (VICReg, SIGReg) when d_z > n, Weyl's law forces the relative
    bending energy to grow as Omega(d_z^{2/n}), pushing finite latent steps
    into the unsupervised (d_z - n)-dimensional normal bundle. This helper
    reports:

      effective_rank       participation ratio of Cov(E(s))
      bending_ratio        scale-invariant second-difference ratio from
                           `encoder_flatness_loss`
      secant_off_manifold  (when `s_next` is given) mean fraction of
                           E(s_next) - E(s) orthogonal to range(dE/ds)
    """
    if s.dim() != 2:
        raise ValueError(f"s must have shape (B, n), got {tuple(s.shape)}")
    with torch.no_grad():
        z = encode_fn(s)
        zc = z - z.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / max(z.shape[0] - 1, 1)
        eigs = torch.clamp(torch.linalg.eigvalsh(cov), min=0.0)
        eff_rank = (eigs.sum() ** 2) / ((eigs * eigs).sum() + 1e-12)
        bending = encoder_flatness_loss(encode_fn, s, eps=eps, generator=generator)

    out: dict[str, torch.Tensor] = {
        "effective_rank": eff_rank,
        "bending_ratio": bending,
    }

    if s_next is not None:
        if s_next.shape != s.shape:
            raise ValueError(f"s_next must match s shape {tuple(s.shape)}, got {tuple(s_next.shape)}")
        k = min(s.shape[0], max_secant_samples)
        fracs = []
        for i in range(k):
            si = s[i]
            J = torch.autograd.functional.jacobian(
                lambda x: encode_fn(x.unsqueeze(0)).squeeze(0), si
            ).detach()
            Q, _ = torch.linalg.qr(J)                               # (d_z, min(d_z, n))
            with torch.no_grad():
                dz = encode_fn(s_next[i:i + 1]).squeeze(0) - encode_fn(s[i:i + 1]).squeeze(0)
                dz_perp = dz - Q @ (Q.T @ dz)
                fracs.append(torch.linalg.norm(dz_perp) / (torch.linalg.norm(dz) + 1e-12))
        out["secant_off_manifold"] = torch.stack(fracs).mean()

    return out

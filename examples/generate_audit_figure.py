"""Generate the figure in docs/WORLD_MODEL_AUDITS.md. The README pictures are in render_robots.py.

Run from the repository root:
    python -m examples.generate_audit_figure
"""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import kinfast
from kinfast.dynamics_rnea import rnea
from tests.test_dynamics import DYN_ARM

OUT_DIR = os.path.join(os.path.dirname(__file__), "assets")
os.makedirs(OUT_DIR, exist_ok=True)


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0f172a",
        "axes.labelcolor": "#1e293b",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def make_audit_and_monitor_figure():
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=200)

    # Panel 1: Live ResidualDynamicsMonitor run on DYN_ARM
    arm = kinfast.load_string(DYN_ARM, dtype=torch.float64)
    gen = torch.Generator().manual_seed(7)

    def sample_nominal(n: int):
        q = arm.random_configs(n, dtype=torch.float64)
        qd = 0.5 * torch.randn(n, arm.dof, generator=gen, dtype=torch.float64)
        qdd = 0.5 * torch.randn(n, arm.dof, generator=gen, dtype=torch.float64)
        tau = rnea(arm.chain, q, qd, qdd) + 0.05 * torch.randn(n, arm.dof, generator=gen, dtype=torch.float64)
        return q, qd, qdd, tau

    mon = arm.residual_monitor(alpha=0.05)
    q_c, qd_c, qdd_c, tau_c = sample_nominal(400)
    thresh = mon.calibrate(q_c, qd_c, qdd_c, tau_c)

    T = 100
    t = np.arange(T)
    q_r, qd_r, qdd_r, tau_r = sample_nominal(T)
    fault_start = 60
    tau_r[fault_start:, 1] += 0.45
    status = mon.score(q_r, qd_r, qdd_r, tau_r)
    scores = status["score"].detach().cpu().numpy()

    ax1.axvspan(fault_start, T - 1, color="#fee2e2", alpha=0.65, label="Injected fault on joint 1")
    ax1.plot(t, scores, color="#0f172a", linewidth=1.6, label="Normalized RNEA residual")
    ax1.axhline(thresh, color="#dc2626", linestyle="--", linewidth=1.3, label=f"Conformal threshold (alpha=0.05)")
    ax1.set_xlabel("Control step", fontsize=9.5)
    ax1.set_ylabel("Normalized torque residual", fontsize=9.5)
    ax1.set_title("Runtime RNEA fault monitor (kinfast.monitor)", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax1.set_xlim(0, T - 1)
    ax1.annotate(
        "alarm=True\ntop_joint=1",
        xy=(fault_start + 3, scores[fault_start + 3]),
        xytext=(fault_start - 32, max(scores) * 0.56),
        fontsize=8.2, fontweight="bold", color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2),
    )

    # Panel 2: Verified Hopper-v5 Weyl-law scaling table (jepa_vicreg)
    dz = np.array([11, 16, 32, 64, 128, 256])
    sec_curv = np.array([0.000, 0.139, 0.198, 0.226, 0.296, 0.353])
    off_m = np.array([0.0, 14.4, 37.0, 48.6, 63.3, 72.1])

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#2563eb")

    l1 = ax2.plot(dz, sec_curv, "o-", color="#d97706", linewidth=2.0, markersize=5.5, label="Secant bending (SecCurv)")
    l2 = ax2_r.plot(dz, off_m, "s--", color="#2563eb", linewidth=2.0, markersize=5.5, label="Off-manifold drift H=10 (%)")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(dz)
    ax2.set_xticklabels([str(d) for d in dz], fontsize=8.8)
    ax2.set_xlabel("Isotropic latent dimension d_z (Hopper-v5, n=11)", fontsize=9.5)
    ax2.set_ylabel("Extrinsic bending ratio (SecCurv)", color="#b45309", fontsize=9.5)
    ax2_r.set_ylabel("Off-manifold rollout drift (%)", color="#1d4ed8", fontsize=9.5)
    ax2.set_title("Weyl-law curvature growth in JEPA world models", fontsize=10.5, fontweight="bold")

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, frameon=False, fontsize=8.0, loc="upper left")

    fig.tight_layout(w_pad=2.4)
    out = os.path.join(OUT_DIR, "audit_and_monitor.png")
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    make_audit_and_monitor_figure()

"""Generate the reproducible figures used in README.md and docs/WORLD_MODEL_AUDITS.md.

Run from the repository root:
    python examples/generate_readme_figures.py
"""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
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


def make_architecture_figure():
    _style()
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=200)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    ax.text(
        5.25, 4.30,
        "kinfast: one CompiledChain across four differentiable layers",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a",
    )

    layers = [
        (
            "Layer 1: Parse, Repair & Convert",
            "URDF / xacro / MJCF / SDF (no ROS)  |  <mimic> reduction  |  inertia & limit repair  |  verified MJCF export",
            "kinfast.load()   robot.summary()   robot.lint()   kinfast.to_mjcf()",
            "#eff6ff", "#2563eb", 3.12,
        ),
        (
            "Layer 2: Batched & Compiled Kinematics + O(n) Dynamics",
            "Batched PyTorch FK, Jacobians, multi-restart IK  |  ~15 us scalar codegen  |  autograd-free O(n) RNEA & CRBA",
            "robot.fk()   robot.ik()   robot.compile()   robot.rnea()   robot.crba()",
            "#ecfdf5", "#059669", 2.12,
        ),
        (
            "Layer 3: Motion, Collision & Control",
            "Differentiable sphere/world SDF  |  collision-aware IK  |  batched RRT-Connect  |  TOPP path timing",
            "robot.plan()   robot.time_path()   robot.point_to_point()   kinfast.control",
            "#fffbeb", "#d97706", 1.12,
        ),
        (
            "Layer 4: Verification, World-Model Audits & Runtime Monitoring",
            "Pre-rollout joint/vel/torque/collision gate  |  split-conformal RNEA fault monitor  |  Delassus & Weyl audits",
            "robot.check_trajectory_feasibility()   robot.residual_monitor()   robot.audit_control_jacobian()",
            "#fef2f2", "#dc2626", 0.12,
        ),
    ]

    for title, desc, api, bg, accent, y in layers:
        box = FancyBboxPatch(
            (0.30, y), 9.90, 0.80,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=bg, edgecolor=accent, linewidth=1.6,
        )
        ax.add_patch(box)
        bar = FancyBboxPatch(
            (0.30, y), 0.14, 0.80,
            boxstyle="round,pad=0.0,rounding_size=0.05",
            facecolor=accent, edgecolor=accent, linewidth=0.0,
        )
        ax.add_patch(bar)
        ax.text(0.62, y + 0.56, title, fontsize=10.5, fontweight="bold", color="#0f172a", va="center")
        ax.text(0.62, y + 0.33, desc, fontsize=8.6, color="#334155", va="center")
        ax.text(0.62, y + 0.12, api, fontsize=8.0, family="DejaVu Sans Mono", color=accent, va="center")

    for y_top in (3.10, 2.10, 1.10):
        ax.annotate(
            "", xy=(5.25, y_top - 0.16), xytext=(5.25, y_top),
            arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=1.4),
        )

    out = os.path.join(OUT_DIR, "architecture.png")
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def make_speed_figure():
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=200)

    # Panel 1: Single-query CPU latency (Panda, public API)
    ops = ["FK\n(all 13 frames)", "Geometric\nJacobian"]
    torch_us = [680.0, 1160.0]
    compiled_us = [15.0, 15.0]
    x = np.arange(len(ops))
    w = 0.34

    b1 = ax1.bar(x - w / 2, torch_us, w, label="Batched torch path", color="#94a3b8")
    b2 = ax1.bar(x + w / 2, compiled_us, w, label="robot.compile()", color="#2563eb")
    ax1.axhline(1000.0, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.text(1.42, 760.0, "1 kHz budget (1000 us)", color="#dc2626", fontsize=8.0, ha="right", va="top")
    ax1.set_yscale("log")
    ax1.set_ylim(5, 3500)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ops, fontsize=9.5)
    ax1.set_ylabel("Latency per query (us, log scale)", fontsize=9.5)
    ax1.set_title("Single-query CPU latency (Franka Panda)", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    for bar, val in zip(b1, torch_us):
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:.0f} us", ha="center", fontsize=8.2, color="#475569")
    for bar, val, sp in zip(b2, compiled_us, ["46x", "80x"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.18, f"{val:.0f} us\n({sp})", ha="center", fontsize=8.2, fontweight="bold", color="#1d4ed8")

    # Panel 2: O(n) RNEA & CRBA vs Jacobian-based dynamics (28-dof chain, batch 8)
    dyn_ops = ["Mass matrix\nM(q)", "Inverse dynamics\ntau(q, qd, qdd)"]
    jac_ms = [44.40, 743.03]
    rnea_ms = [9.02, 7.50]
    x2 = np.arange(len(dyn_ops))

    b3 = ax2.bar(x2 - w / 2, jac_ms, w, label="Jacobian-based dynamics", color="#94a3b8")
    b4 = ax2.bar(x2 + w / 2, rnea_ms, w, label="O(n) CRBA / RNEA", color="#059669")
    ax2.set_yscale("log")
    ax2.set_ylim(2, 2200)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(dyn_ops, fontsize=9.5)
    ax2.set_ylabel("Batch-8 runtime (ms, log scale)", fontsize=9.5)
    ax2.set_title("O(n) dynamics speedup (28-dof chain, CPU)", fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    for bar, val in zip(b3, jac_ms):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:.1f} ms", ha="center", fontsize=8.2, color="#475569")
    for bar, val, sp in zip(b4, rnea_ms, ["4.9x", "99x"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.18, f"{val:.1f} ms\n({sp})", ha="center", fontsize=8.2, fontweight="bold", color="#047857")

    fig.tight_layout(w_pad=2.4)
    out = os.path.join(OUT_DIR, "speed_overview.png")
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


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
    make_architecture_figure()
    make_speed_figure()
    make_audit_and_monitor_figure()

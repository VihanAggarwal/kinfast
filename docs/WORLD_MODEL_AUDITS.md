# Physics-Grounded Audits and Runtime Monitoring for Learned Robot Models

Prediction MSE on held-out trajectories is a poor proxy for whether a learned
world model, VLA, or diffusion policy is safe to control with. A model can
memorize the closed-loop distribution of an expert policy, report near-zero
one-step state error, and still fail completely when a planner perturbs an
action or when hardware dynamics shift at deployment.

`kinfast.audit` and `kinfast.monitor` turn a robot's URDF/MJCF kinematics and
O(n) rigid-body dynamics into zero-training verification gates for learned
models and trajectories.

![Runtime RNEA fault monitor and Weyl-law curvature growth](../examples/assets/audit_and_monitor.png)

## 1. Action-Sensitivity Blindness and Reset-Free Jacobian Audits

On `Hopper-v5` (11-dimensional state, 40k transitions), an MLP dynamics model
trained on expert imitation trajectories reached `train_MSE = 0.000004` and
one-step state error `0.0036` (2.4x lower than a model trained with `noise_0.2`
action exploration). Yet when evaluated on counterfactual action perturbations,
its one-step action-perturbation error was `AP(H=1) = 0.9791` with a control
Jacobian magnitude ratio of `0.035` (96.5% blind to actions). Training on
`noise_0.2` exploration data fixed state-space action sensitivity (`AP(H=1) =
0.0170`, `AP(H=10) = 0.0825`, `mag_ratio = 0.999`).

Evaluating `AP` directly usually requires resetting a simulator to counterfactual
states. Rigid-body mechanics provides two reset-free checks on a model's
one-step control Jacobian `B_hat = d(qd_{t+1})/d(u_t)`:

1. **Maxwell-Betti PSD cone lower bound (model-free).** For any rigid-body
   system with symmetric positive definite mass matrix `M(q)`, velocity
   response to generalized forces `M(q)^{-1}` is symmetric positive
   semidefinite. Under bilateral contact constraints `J_c(q) qd = 0`, the
   Delassus-projected inverse inertia
   `M_proj^{-1}(q) = M^{-1} - M^{-1} J_c^T (J_c M^{-1} J_c^T + eps I)^{-1} J_c M^{-1}`
   remains symmetric positive semidefinite. Therefore, the Frobenius distance
   from `B_hat` to the symmetric PSD cone `S_+^m` is an exact lower bound on
   the true Jacobian error without resetting any simulator:
   `||B_hat - B*||_F >= dist_F(B_hat, S_+^m)`.
2. **URDF-grounded scale and direction check (catches silent blindness).**
   The PSD cone bound alone has a blind spot: the zero matrix `B_hat = 0`
   lies in `S_+^m` and passes with distance `0`. Comparing `B_hat` against
   `kinfast`'s analytical `dt * M_proj^{-1}(q) * diag(gear)` catches silent
   action blindness immediately via `mag_ratio`, `rel_error`, and `cosine`.

```python
import kinfast

robot = kinfast.load("panda.urdf")
report = robot.audit_control_jacobian(
    B_hat,                      # (B, dof, dof) learned d(qd_{t+1})/d(u_t)
    q,                          # (B, dof) joint positions
    dt=0.02,
    contact_links=["panda_hand"],
)
print(report["psd_dist"].mean(), report["mag_ratio"].mean(), report["rel_error"].mean())
```

## 2. Dimension-Curvature Scaling Inversion in Isotropic JEPA World Models

Many latent world models (VICReg, Barlow Twins, LeJEPA/SIGReg) regularize an
encoder `E: S^n -> R^{d_z}` toward isotropic covariance `Cov(E(s)) = I_{d_z}`
with `d_z >> n`. By Courant-Fischer and Weyl's eigenvalue asymptotics on the
underlying `n`-dimensional physical state manifold `S^n`, any `C^2` encoder
achieving isotropic covariance in `d_z > n` dimensions must use higher-frequency
eigenfunctions, forcing its scale-invariant extrinsic bending ratio to grow as:

`E[||Delta_S E||_2^2] / E[||D E||_F^2] >= Omega(d_z^{2/n})`.

This produces a counterintuitive scaling inversion: as `d_z` grows, linear
state probes improve (high-frequency features make linear readout easier),
while the embedded state manifold bends more sharply, multi-step latent
rollouts drift off-manifold, and counterfactual action sensitivity degrades.

Verified on `Hopper-v5` (`n = 11`, 40k `noise_0.2` transitions, `jepa_vicreg`):

| `d_z` | Secant bending (`SecCurv`) | Off-manifold drift (`OffM`, H=10) |
|---|---|---|
| 11 | 0.000 | 0.0% |
| 16 | 0.139 | 14.4% |
| 32 | 0.198 | 37.0% |
| 64 | 0.226 | 48.6% |
| 128 | 0.296 | 63.3% |
| 256 | 0.353 | 72.1% |

Across `d_z = 11 -> 256`:
- Linear state `Probe RMSE` improved from `0.0498` to `0.0243`.
- Probe-free latent action-perturbation error worsened 4.1x at `H=1`
  (`0.143 -> 0.591`) and 3.1x at `H=10` (`0.261 -> 0.803`).
- Linear-probe `AP(H=10)` worsened 8.7x at `reg = 1e-1` (`0.3075 -> 2.6701`,
  and `10.534` at `reg = 1e-3`).

`kinfast.audit.audit_latent_geometry` measures effective rank, scale-invariant
extrinsic bending, and secant off-manifold drift directly on any PyTorch
encoder, and `kinfast.audit.encoder_flatness_loss` exposes the same bending
ratio as a differentiable regularizer:

```python
from kinfast import audit

geom = audit.audit_latent_geometry(encoder, s, s_next=s_next)
print(geom["effective_rank"], geom["bending_ratio"], geom["off_manifold_drift"])

# Optional differentiable penalty during representation training:
loss_flat = audit.encoder_flatness_loss(encoder, s, eps=1e-2)
```

### Caveats worth stating

1. **Flatness regularization alone can over-collapse.** In our `Hopper-v5`
   ablation, adding a heavy curvature penalty (`curv_loss = 1.0`) cut `SecCurv`
   by 10x (`0.360 -> 0.036`) and `LatAP(H=10)` by 2.9x (`0.803 -> 0.274`),
   but collapsed effective rank to `2.0` and reduced supervised-reward MPC
   return (`12.7` vs `53.7` for an inverse-dynamics-regularized JEPA). Use
   `audit_latent_geometry` to monitor `effective_rank` alongside `bending_ratio`
   rather than pushing `bending_ratio` to zero blindly.
2. **Supervised reward heads can mask curvature.** On `Hopper-v5`, MPC with a
   learned reward MLP did not degrade between `d_z = 16` (`45.5`) and `d_z =
   256` (`47.6`), because a nonlinear reward head can read out from
   high-frequency features even when the latent manifold is curved. The
   degradation shows up in counterfactual action perturbations, off-manifold
   drift, and out-of-distribution planning.

## 3. Pre-Rollout Feasibility Gates and Runtime Residual Monitoring

Before sending a learned action chunk or planned trajectory to hardware, many
deployment failures are physical rather than semantic: joint-limit clips,
velocity spikes, torque saturation under gravity and inertia, or obstacle
collisions. After deployment starts, payload changes, actuator degradation, or
unmodeled contact show up as residuals against rigid-body inverse dynamics.

`kinfast.monitor` provides two zero-training checks built on O(n) `rnea` and
batched collision checking:

```python
# 1. Pre-rollout gate: check a proposed trajectory (T, dof) in one batched pass
gate = robot.check_trajectory_feasibility(q_plan, dt=0.02, checker=checker)
if not gate["feasible"]:
    print(gate["pos_ok"], gate["vel_ok"], gate["torque_ok"], gate["collision_ok"])

# 2. Runtime monitor: split-conformal calibration over O(n) RNEA torque residuals
mon = robot.residual_monitor(alpha=0.05)
mon.calibrate(q_cal, qd_cal, qdd_cal, tau_cal)
status = mon.score(q_now, qd_now, qdd_now, tau_now)
if status["alarm"].any():
    print("dynamics shift localized to joint:", status["top_joint"])
```

Under exchangeability on nominal operation, the split-conformal threshold
controls the finite-sample false-alarm rate at `<= alpha` without assuming
Gaussian torque noise, while `top_joint` localizes single-actuator faults or
external disturbances to the offending joint index.

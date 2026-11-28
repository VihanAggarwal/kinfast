# kinfast

[![tests](https://github.com/VihanAggarwal/kinfast/actions/workflows/tests.yml/badge.svg)](https://github.com/VihanAggarwal/kinfast/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VihanAggarwal/kinfast/blob/main/examples/kinfast_quickstart.ipynb)

A differentiable physics and verification stack for robot kinematics, O(n)
rigid-body dynamics, motion planning, and learned-model auditing in PyTorch.
Loads URDF, xacro, MJCF, and SDF without ROS, runs thousands of configurations
in one batched call, compiles a robot to straight-line code for ~15 us control
loops, and uses the same compiled model to gate trajectories and audit learned
world models before deployment.

[Architecture](#architecture) | [Quickstart](#quickstart) | [Speed](#speed) | [Motion & Workspace](#motion-collision-and-workspace) | [Verification & Audits](#verification-world-model-audits-and-runtime-monitoring) | [Robots](#robots-that-load) | [API Reference](docs/API.md)

---

## Architecture

Every module in `kinfast` operates on one compiled `CompiledChain` tensor
representation, so the model you load once drives kinematics, O(n) dynamics,
planning, and verification without format conversions or drift between tools.

![kinfast 4-layer architecture](examples/assets/architecture.png)

| Layer | What it does | Entry points |
|---|---|---|
| **1. Parse, repair, convert** | Load URDF, xacro, MJCF, SDF without ROS; reduce `<mimic>` joints; repair bad inertias/limits; export verified MJCF | `kinfast.load`, `robot.summary`, `robot.lint`, `kinfast.to_mjcf` |
| **2. Kinematics & O(n) dynamics** | Batched differentiable FK, Jacobians, multi-restart IK; ~15 us compiled scalar codegen; autograd-free O(n) RNEA & CRBA | `robot.fk`, `robot.jacobian`, `robot.ik`, `robot.compile`, `robot.rnea`, `robot.crba` |
| **3. Motion, collision, control** | Differentiable sphere/world distance fields, collision-aware IK, batched RRT-Connect, time-optimal path timing, closed-loop control | `robot.plan`, `robot.time_path`, `robot.point_to_point`, `kinfast.control` |
| **4. Verification & world-model audits** | Pre-rollout joint/velocity/torque/collision gates, split-conformal RNEA residual monitors, reset-free control-Jacobian & latent-geometry audits | `robot.check_trajectory_feasibility`, `robot.residual_monitor`, `robot.audit_control_jacobian`, `kinfast.audit` |

## Quickstart

```bash
pip install -e ".[dev]"
```

Python 3.10+, PyTorch 2.x. Nothing from ROS is in the dependency tree.

```python
import kinfast

robot = kinfast.load("panda.urdf")     # URDF, xacro, MJCF or SDF, auto-detected
print(robot.summary())                 # links, joints, limits, and any repairs

q = robot.random_configs(10_000)       # (10000, dof), inside the joint limits
poses = robot.fk(q)                    # (10000, 4, 4), differentiable
q_sol, info = robot.ik(poses, restarts=8)
```

From the same `robot` object, the other three layers are one call each:

```python
# Layer 2: O(n) dynamics and ~15 us compiled control-loop kinematics
tau = robot.rnea(q, qd, qdd)                      # O(n) inverse dynamics, no autograd
M = robot.crba(q)                                 # composite-rigid-body mass matrix
fast = robot.compile()                            # ~15 us FK/Jacobian for 1 kHz loops
kinfast.to_mjcf("panda.urdf", out="panda.xml")    # URDF to MuJoCo, verified

# Layer 3: batched collision-free planning and time-optimal timing
plan = robot.plan(q_start, q_goal, checker)
t, q_traj, qd_traj, qdd_traj, info = robot.time_path(plan.path)

# Layer 4: pre-rollout feasibility gate, runtime monitor, and world-model audit
gate = robot.check_trajectory_feasibility(q_traj, qd=qd_traj, qdd=qdd_traj, checker=checker)
mon = robot.residual_monitor(alpha=0.05)          # split-conformal RNEA fault monitor
report = robot.audit_control_jacobian(B_hat, q, dt=0.02)
```

There is a [quickstart notebook](examples/kinfast_quickstart.ipynb) that runs
in Colab with nothing installed locally, [docs/API.md](docs/API.md) lists every
public function, and `python -m kinfast.studio` opens a desktop window with the
arm, a slider per joint, and benchmarks you can run on your own machine.

## Speed

![Single-query codegen and O(n) dynamics speedups](examples/assets/speed_overview.png)

Two regimes with different answers:

- **Single-query control loops (`robot.compile()`):** A control loop asking for
  one FK pays roughly 400 us of framework overhead for ~200 flops of real math
  in any tensor library. `robot.compile()` generates straight-line Python code
  for your specific robot at load time (unrolled tree, folded constant origins,
  zero-multiplies eliminated), cutting Franka Panda FK from **680 us to 15 us
  (46x)** and the geometric Jacobian from **1160 us to 15 us (80x)**. A 1 kHz
  loop spends ~3% of its budget on kinematics.
- **O(n) dynamics (`robot.rnea`, `robot.crba`):** Recursive Newton-Euler
  inverse dynamics and the composite-rigid-body mass matrix run with no
  autograd inside `torch.inference_mode()`, giving a **99x speedup** on
  inverse dynamics (`743.0 ms -> 7.5 ms`) and **4.9x** on mass matrices
  (`44.4 ms -> 9.0 ms`) on a 28-dof chain (batch 8, CPU) while staying
  differentiable when gradients are enabled.
- **Batched throughput:** 10,000 position IK targets with 4 restarts each solve
  in about 7 s on a laptop CPU.

<details>
<summary>Full batched CPU benchmark table vs pytorch_kinematics &amp; methodology notes</summary>

Batched (real Panda, CPU, median of 7, `python examples/benchmark.py`):

| batch | kinfast FK | pytorch_kinematics FK | kinfast Jacobian | pk Jacobian |
|---|---|---|---|---|
| 1 | 0.50 ms | 0.38 ms | 0.72 ms | 0.47 ms |
| 100 | 1.21 ms | 1.03 ms | 1.65 ms | 1.54 ms |
| 10,000 | 17.2 ms | 12.2 ms | 19.1 ms | 15.2 ms |

Read that table carefully, because the two columns are not doing the same work.
kinfast returns all 13 link frames as a `(B, 13, 4, 4)` tensor; pk is measured
on its fastest end-effector-only path, and about a third of the kinfast time at
batch 10k is materializing that output. The internal path that IK and Jacobians
use skips the assembly and runs about 10 ms at batch 10k, under pk's ee-only
time while carrying every link. cuRobo's CUDA kernels beat all of this on raw
throughput, so the claim is competitive, not fastest.

Single-query compiled caveat: the compiled call returns assembled 4x4
transforms, matching the tensor path. A lower-level entry point returns a flat
list of floats in ~5 us, which is excluded from the table above so both sides
measure the same work. Inspect the generated source with `fast.source`. For
CUDA, `python examples/gpu_benchmark.py` writes `examples/assets/BENCHMARK_GPU.md`,
and `pytest tests/test_gpu.py` checks CPU/GPU parity across every module.

</details>

## Motion, collision, and workspace

```python
t, qt, qdt, qddt, T = robot.point_to_point(a, b)   # limit-safe trapezoid
t, q, qd, qdd, info = robot.time_path(path)        # time-optimal along a path

from kinfast.planning import CollisionChecker, rrt_connect
from kinfast.collision_world import Sphere
checker = CollisionChecker(robot, robot.sphere_model({"panda_hand": [(0, 0, 0, 0.05)]}),
                           world=[Sphere(center=[0.4, 0.0, 0.5], radius=0.15)])
plan = rrt_connect(robot.chain, q_start, q_goal, checker)
t, q, qd, qdd, T = plan.to_trajectory(robot)
```

Because both FK and the sphere/world distance fields are differentiable and
batched, RRT-Connect checks an entire interpolated edge in a single tensor call
(a typical SO-101 solve checks ~8,000 configurations in ~150 calls), and
gradient-based collision-aware IK (`python examples/collision_aware_ik.py`)
bends the arm around obstacles to reach the same target.

![collision-aware IK](examples/assets/collision_ik.png)

Monte Carlo reachability and workspace clouds (`robot.workspace()`,
`robot.reachability()`) run at batched FK speed (below: SO-101 reachable
workspace from [docs/SO101_TUTORIAL.md](docs/SO101_TUTORIAL.md)):

![SO-101 reachable workspace](examples/assets/so101_workspace.png)

## Verification, world-model audits, and runtime monitoring

Two verification modules sit directly on top of O(n) RNEA, CRBA, and batched
collision checking, turning any URDF/MJCF into a deployment gate for learned
policies, VLAs, and world models:

![Runtime RNEA fault monitor and Weyl-law curvature growth](examples/assets/audit_and_monitor.png)

```python
from kinfast import audit

# 1. Pre-rollout gate: catch joint, velocity, RNEA torque, and collision violations
gate = robot.check_trajectory_feasibility(q_plan, dt=0.02, checker=checker)

# 2. Runtime monitor: split-conformal RNEA torque residual monitor with joint localization
mon = robot.residual_monitor(alpha=0.05)
mon.calibrate(q_cal, qd_cal, qdd_cal, tau_cal)
status = mon.score(q_now, qd_now, qdd_now, tau_now)   # status["alarm"], status["top_joint"]

# 3. Reset-free world-model audits (control Jacobian + latent-manifold geometry)
M_inv = robot.delassus_inverse_inertia(q, contact_links=["panda_hand"])
report = robot.audit_control_jacobian(B_hat, q, dt=0.02)
geom = audit.audit_latent_geometry(encoder, s, s_next=s_next)
```

- **`check_trajectory_feasibility`**: separates repairable physical violations
  (joint limits, velocity limits, O(n) RNEA effort saturation, obstacle
  clearance) from policy errors in one batched pass before hardware rollout.
- **`ResidualDynamicsMonitor`**: calibrates a distribution-free split-conformal
  threshold over O(n) RNEA torque residuals `tau - rnea(q, qd, qdd)` and
  localizes runtime dynamics shift (payload change, actuator degradation,
  unmodeled contact) to the offending joint (`top_joint`).
- **`audit_control_jacobian`**: checks a learned world model's one-step action
  Jacobian `d(qd')/d(u)` without resetting a simulator, combining the
  model-free Maxwell-Betti PSD cone lower bound with the URDF-grounded scale
  `dt * M_proj^{-1}(q) * diag(gear)` (catching imitation-trained models that
  achieve near-zero prediction MSE while ignoring actions).
- **`audit_latent_geometry` / `encoder_flatness_loss`**: measures effective
  rank, scale-invariant extrinsic bending, and secant off-manifold drift for
  over-parameterized latent encoders (such as isotropic JEPA world models).

See [docs/WORLD_MODEL_AUDITS.md](docs/WORLD_MODEL_AUDITS.md) for the verified
`Hopper-v5` results, the Weyl-law dimension-curvature scaling table, and honest
caveats on flatness regularization and reward heads.

## Robots that load

19 of 20 production models from the
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) parse
(including the 29-dof Unitree G1, ANYmal C, Spot, 24-dof Shadow Hand, ALOHA,
and Stretch; only Cassie raises a clear error for unsupported ball joints), and
all 13 unmodified public URDFs in the gallery round-trip batched IK at 100%
(`python examples/gallery.py --fetch`, full results in
`examples/assets/GALLERY.md`).

<details>
<summary>13-robot URDF gallery table (FK latency &amp; IK round-trip accuracy)</summary>

| robot | dof | FK per config (CPU) | IK round trip, <5cm |
|---|---|---|---|
| Franka Panda | 8 | 5.5 us | 100% |
| KUKA iiwa | 7 | 4.8 us | 100% |
| UR5 | 6 | 4.1 us | 100% |
| xArm6 | 6 | 4.0 us | 100% |
| SO-101 (the LeRobot arm) | 6 | 8.7 us | 100% |
| SO-100 | 6 | 8.2 us | 100% |
| Unitree A1 | 12 | 6.7 us | 100% |
| Laikago | 12 | 5.1 us | 100% |
| Minitaur | 16 | 9.4 us | 100% |
| Husky, Racecar, R2D2, cartpole | | | 100% |

Some are messier than they look. The Husky URDF ships with unexpanded ROS
substitution args like `$(optenv HUSKY_IMU_XYZ 0.19 0 0.149)` sitting in
numeric fields. The Panda declares its second finger as a `<mimic>` of the
first, so it has eight actuated joints and not nine. Bad inertias, inverted
limits, unnormalized axes and missing limit tags are repaired at load, and
`robot.summary()` prints what changed.

</details>

If you have an SO-101, see the walkthrough in
[docs/SO101_TUTORIAL.md](docs/SO101_TUTORIAL.md).

## Accuracy and independent oracles

Everything in the test suite is checked against an independent oracle rather
than against the library itself:

- **FK vs `pytorch_kinematics`** on Franka Panda (512 random configs): max
  position diff `1.3e-7 m`, max rotation diff `3.0e-7` (float32 rounding;
  `tests/test_cross_validation.py`).
- **MJCF FK & dynamics vs MuJoCo** (`mj_fullM`, `qfrc_bias`, rotated
  off-center inertial frames, UR5e, degree/euler/wxyz/anchor/defaults traps).
- **URDF -> MJCF converter** verified in reverse by loading emitted MJCF into
  MuJoCo and matching FK against the source URDF.
- **Analytical checks**: Jacobians against float64 central differences on all
  6 rows, gravity torque against numerical potential-energy gradient, free-fall
  energy conservation, closed-loop controller tracking, Delassus contact
  nullspace identities and finite-difference gradients, and split-conformal
  false-alarm bounds on held-out dynamics trajectories.

## Looking at a robot

```bash
python -m kinfast.studio                     # picks a robot it can find
python -m kinfast.studio --robot so101
python -m kinfast.studio --list              # what is available
python -m kinfast.studio --robot panda --save studio.png   # headless
```

A desktop window with the arm on the left, a slider per joint, and interactive
benchmark/IK/planning/workspace buttons on the right (needs matplotlib, which
the core library does not).

## What it is not

Not a physics simulator, so there is no contact. Use MuJoCo or Genesis for
that, and use this underneath for kinematics, rigid-body dynamics, and
verification gates. Not hard real-time.

MJCF support covers bodies, joints (hinge and slide, including anchors and
stacked joints), inertials, and defaults classes. Ball and free joints are not
supported; a free base loads as fixed with a note. Dynamics needs inertial tags
in the model to mean anything.

`<mimic>` joints reduce the model to its true actuated coordinates, chains of
mimics compose, and the relation survives conversion to MJCF as an equality
constraint. Because MuJoCo and PyBullet ignore `<mimic>` on URDF import, use
`chain.expand_q` when comparing against either.

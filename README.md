# kinfast

[![tests](https://github.com/VihanAggarwal/kinfast/actions/workflows/tests.yml/badge.svg)](https://github.com/VihanAggarwal/kinfast/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VihanAggarwal/kinfast/blob/main/examples/kinfast_quickstart.ipynb)

A differentiable physics and verification stack for robot kinematics, O(n)
rigid-body dynamics, motion planning, and learned-model auditing in PyTorch.
Loads URDF, xacro, MJCF, and SDF without ROS, runs thousands of configurations
in one batched call, compiles a robot to straight-line code for microsecond
control loops, and uses the same compiled model to gate trajectories and audit
learned world models before deployment.

## Architecture: one compiled chain, four layers

Every module in `kinfast` operates on the same compiled `CompiledChain` tensor
representation, so the model you load once drives kinematics, dynamics,
planning, and verification without format conversions or drift between tools:

| Layer | What it does | Entry points |
|---|---|---|
| **1. Parse, repair, convert** | Load URDF, xacro, MJCF, SDF without ROS; reduce `<mimic>` joints; repair bad inertias/limits; export verified MJCF | `kinfast.load`, `robot.summary`, `robot.lint`, `kinfast.to_mjcf` |
| **2. Kinematics & O(n) dynamics** | Batched differentiable FK, Jacobians, multi-restart IK; ~15 us compiled scalar codegen; autograd-free O(n) RNEA & CRBA | `robot.fk`, `robot.jacobian`, `robot.ik`, `robot.compile`, `robot.rnea`, `robot.crba` |
| **3. Motion, collision, control** | Differentiable sphere/world distance fields, collision-aware IK, batched RRT-Connect, time-optimal path timing, closed-loop control | `robot.plan`, `robot.time_path`, `robot.point_to_point`, `kinfast.control` |
| **4. Verification & world-model audits** | Pre-rollout joint/velocity/torque/collision gates, split-conformal RNEA residual monitors, reset-free control-Jacobian & latent-geometry audits | `robot.check_trajectory_feasibility`, `robot.residual_monitor`, `robot.audit_control_jacobian`, `kinfast.audit` |

## Start here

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

## Why it exists

Getting an arbitrary URDF into anything has been the worst part of every
robotics project I have worked on. The fast options are a fight to set up and
the simple ones are narrow. Once you have a clean, fast, batched PyTorch model
of the robot's exact kinematics and O(n) rigid-body dynamics, the same engine
naturally powers not just FK/IK and planning, but also the physics-grounded
checks that learned policies and world models usually lack before hardware
deployment. If your robot description does not load, that is a bug and I would
like the file.

## Accuracy

Everything below is checked against something that is not this library.

FK is cross-checked against
[pytorch_kinematics](https://github.com/UM-ARM-Lab/pytorch_kinematics) on the
real Franka Panda: over 512 random configurations the largest position
difference is 1.3e-7 m and the largest rotation difference 3.0e-7, which is
float32 rounding. See `tests/test_cross_validation.py`.

MJCF models are compared body by body against MuJoCo's own forward kinematics
at random configurations. The test models are picked to hit the format's
traps: angles are degrees by default, euler is intrinsic xyz where URDF is
extrinsic, quaternions are wxyz, joint `pos` is a rotation anchor with no URDF
equivalent, and `<default>` classes inherit down the body tree.

Dynamics is compared against MuJoCo's `mj_fullM` and `qfrc_bias` at random
states, on a hand-built arm with rotated off-center inertial frames and on the
real UR5e. That test is why both parsers rotate inertia tensors out of their
inertial frames, and why the repair pass flags inertias that violate the
triangle inequality.

The converter is verified in reverse: the emitted MuJoCo model is loaded by
MuJoCo and its FK compared against kinfast's FK of the source URDF.

Also checked against independent oracles rather than against the library
itself: Jacobians against float64 central differences on all six rows, gravity
torque against the numerical gradient of potential energy, energy conservation
in free fall, controllers by whether they track in closed loop, manipulability
against the textbook 2R result, Delassus contact-projected inverse inertia
against float64 finite-difference gradients and contact nullspace identities,
and split-conformal false-alarm bounds on held-out dynamics trajectories.

At scale, 19 of 20 production models from the
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) parse,
including the 29-dof Unitree G1, ANYmal C, Spot, the 24-dof Shadow Hand,
ALOHA and Stretch. The one failure is Cassie, whose ball joints raise a clear
error rather than loading wrong.

## Robots that load

Thirteen unmodified URDFs pulled straight from public repos. All load, and
batched IK round-trips at 100% on each (`python examples/gallery.py --fetch`,
full results in `examples/assets/GALLERY.md`):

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

If you have an SO-101 there is a walkthrough for that arm in
[docs/SO101_TUTORIAL.md](docs/SO101_TUTORIAL.md).

## Speed

Two regimes with different answers.

Batched (real Panda, CPU, median of 7, `python examples/benchmark.py`):

| batch | kinfast FK | pytorch_kinematics FK | kinfast Jacobian | pk Jacobian |
|---|---|---|---|---|
| 1 | 0.50 ms | 0.38 ms | 0.72 ms | 0.47 ms |
| 100 | 1.21 ms | 1.03 ms | 1.65 ms | 1.54 ms |
| 10,000 | 17.2 ms | 12.2 ms | 19.1 ms | 15.2 ms |

Read that table carefully, because the two columns are not doing the same
work. kinfast returns all 13 link frames as a (B, 13, 4, 4) tensor; pk is
measured on its fastest end-effector-only path, and about a third of the
kinfast time at batch 10k is materializing that output. The internal path that
IK and Jacobians use skips the assembly and runs about 10 ms at batch 10k,
under pk's ee-only time while carrying every link. That is why batched IK is
the strong suit: 10,000 position targets with 4 restarts each solve in about
7 s on a laptop CPU. cuRobo's CUDA kernels beat all of this on raw throughput,
so the claim is competitive, not fastest.

Single query is the more interesting case. A control loop asking for one FK
pays roughly 400 us of framework overhead for about 200 flops of real math, in
any tensor library. `robot.compile()` removes the framework by generating
straight-line code for your specific robot at load time, with the tree
unrolled, constant origins folded in, and every multiply by zero from an
axis-aligned joint deleted during generation. Measured on the Panda, public
API on both sides:

| op, one query, CPU | compiled | torch path |
|---|---|---|
| FK, all 13 frames | 15 us | 680 us |
| geometric Jacobian | 15 us | 1160 us |

That is 46x on FK and 80x on the Jacobian, and it moves a controller's
kinematics tick from about 540 Hz to about 34 kHz, so a 1 kHz loop spends
around 3% of its budget on kinematics.

One caveat worth stating, since it is easy to overstate this number. The
compiled call returns assembled 4x4 transforms, the same thing the tensor path
returns. There is a lower-level entry point that hands back a flat list of
floats and takes about 5 us, but comparing that against an assembled tensor
would be measuring different work, so the table above does not. The generated
source is a plain Python function you can read (`fast.source`), and it is
tested against the batched path on all thirteen gallery robots. Per-robot
codegen is not new, Pinocchio has had CppADCodeGen paths for years. This
version just needs nothing beyond `pip install`.

Numbers above are from a laptop CPU. For CUDA, `python examples/gpu_benchmark.py`
writes `examples/assets/BENCHMARK_GPU.md` using the same methodology, and
`pytest tests/test_gpu.py` checks that every module gives the same answers on
the GPU as on the CPU.

## Motion, collision, and control

```python
t, qt, qdt, qddt, T = robot.point_to_point(a, b)   # limit-safe trapezoid
t, q, qd, qdd, info = robot.time_path(path)        # time-optimal along a path

from kinfast import control
ts, qs, qds = control.simulate(robot.chain, q0, qd0, controller, dt=1e-3, steps=1000)

from kinfast import analysis
ws = analysis.workspace(robot.chain, robot.link_id(robot.ee_link))

from kinfast.planning import CollisionChecker, rrt_connect
from kinfast.collision_world import Sphere
checker = CollisionChecker(robot, robot.sphere_model({"panda_hand": [(0, 0, 0, 0.05)]}),
                           world=[Sphere(center=[0.4, 0.0, 0.5], radius=0.15)])
plan = rrt_connect(robot.chain, q_start, q_goal, checker)
t, q, qd, qdd, T = plan.to_trajectory(robot)
```

The planner is RRT-Connect with shortcut smoothing, built the way the rest of
the library is: an edge between two configurations is interpolated into a
tensor and checked in one batched collision call rather than one call per step
along it. A typical SO-101 solve checks about eight thousand configurations in
roughly a hundred and fifty calls.

The collision-aware IK demo is worth a look
(`python examples/collision_aware_ik.py`). Plain IK reaches straight through an
obstacle; the gradient version bends the arm around it to the same target,
because both the FK and the distance field are differentiable.

![collision-aware IK](examples/assets/collision_ik.png)

## Verification, world-model audits, and runtime monitoring

`robot.rnea(q, qd, qdd)` and `robot.crba(q)` run O(n) recursive Newton-Euler
inverse dynamics and the composite-rigid-body mass matrix with no autograd, so
they work inside `torch.inference_mode()` and run about 90x faster than the
Jacobian-based inverse dynamics on a 28-dof chain while staying differentiable.

Two verification modules sit directly on top of RNEA, CRBA, and batched
collision checking, turning a URDF/MJCF into a deployment gate for learned
policies, VLAs, and world models:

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

- `check_trajectory_feasibility` separates repairable physical violations
  (joint limits, velocity limits, O(n) RNEA effort saturation, obstacle
  clearance) from policy errors in one batched pass before hardware rollout.
- `ResidualDynamicsMonitor` calibrates a distribution-free split-conformal
  threshold over O(n) RNEA torque residuals `tau - rnea(q, qd, qdd)` and
  localizes runtime dynamics shift (payload change, actuator degradation,
  unmodeled contact) to the offending joint.
- `audit_control_jacobian` checks a learned world model's one-step action
  Jacobian `d(qd')/d(u)` without resetting a simulator, combining the
  model-free Maxwell-Betti PSD cone lower bound with the URDF-grounded scale
  `dt * M_proj^{-1}(q) * diag(gear)` (which catches imitation-trained models
  that achieve near-zero prediction MSE while ignoring actions).
- `audit_latent_geometry` and `encoder_flatness_loss` measure effective rank,
  scale-invariant extrinsic bending, and secant off-manifold drift for
  over-parameterized latent encoders (such as isotropic JEPA world models).

See [docs/WORLD_MODEL_AUDITS.md](docs/WORLD_MODEL_AUDITS.md) for the empirical
results on `Hopper-v5`, the Weyl-law dimension-curvature scaling table, and the
caveats on flatness regularization and reward heads.

## Looking at a robot

```bash
python -m kinfast.studio                     # picks a robot it can find
python -m kinfast.studio --robot so101
python -m kinfast.studio --list              # what is available
python -m kinfast.studio --robot panda --save studio.png   # headless
```

A window with the arm on the left and a slider per joint. The benchmark panels
on the right stay empty until you press "run benchmarks", because those
numbers are measured on your machine when you ask, not read from a table.
"solve ik" picks a reachable pose, throws it away and asks the library to find
it again. "plan around" drops an obstacle on the straight line to a random
goal and walks the arm along a path that avoids it. "workspace" samples where
the arm can reach.

Needs matplotlib, which the library itself does not.

## What it is not

Not a physics simulator, so there is no contact. Use MuJoCo or Genesis for
that, and use this underneath for the kinematics, rigid-body dynamics, and
verification gates. Not hard real-time.

MJCF support covers bodies, joints (hinge and slide, including anchors and
stacked joints), inertials and defaults classes. Ball and free joints are not
supported; a free base loads as fixed with a note. Dynamics needs inertial
tags in the model to mean anything.

Joints driven by other joints are handled: `<mimic>` reduces the model to the
coordinates it actually has, chains of mimics compose, and the relation
survives conversion to MJCF as an equality constraint. Note that MuJoCo and
PyBullet both ignore the tag on URDF import, so if you are comparing against
either, use `chain.expand_q` to get one value per joint.

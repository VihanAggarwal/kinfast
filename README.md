# kinfast

[![tests](https://github.com/VihanAggarwal/kinfast/actions/workflows/tests.yml/badge.svg)](https://github.com/VihanAggarwal/kinfast/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VihanAggarwal/kinfast/blob/main/examples/kinfast_quickstart.ipynb)

Robot kinematics, dynamics and motion planning in PyTorch. Give it a robot file
(URDF, xacro, MJCF or SDF, no ROS needed) and it solves one arm or ten thousand
in the same call.

![144 UR5e arms, each solved for its own target](examples/assets/render_field.png)

*144 UR5e arms, each at its own orange target, taken from one batch of 1,710 solved together.*

## Install

```bash
git clone https://github.com/VihanAggarwal/kinfast
cd kinfast
pip install -e ".[dev]"
```

Python 3.10+ and PyTorch 2.1+.

## Use

```python
import kinfast

robot = kinfast.load("panda.urdf")
print(robot.summary())                       # links, joints, limits, anything it had to repair

q = robot.random_configs(10_000)             # (10000, dof), inside the joint limits
poses = robot.fk(q)                          # (10000, 4, 4), differentiable
q_sol, info = robot.ik(poses, restarts=8)    # 10,000 IK problems, one call

tau = robot.rnea(q, qd, qdd)                 # joint torques
M = robot.crba(q)                            # mass matrix
fast = robot.compile()                       # plain Python FK for one robot, ~15 us a call
```

Try it without installing anything in the
[Colab notebook](https://colab.research.google.com/github/VihanAggarwal/kinfast/blob/main/examples/kinfast_quickstart.ipynb),
or run `python -m kinfast.studio` for a window with a slider per joint.

## What it does

| | |
|---|---|
| ![Eight joint solutions for one pose](examples/assets/render_solutions.png) | **Inverse kinematics.** 4,000 random starts for one gripper pose, solved together. They land on eight different arm shapes, and all eight are drawn here. |
| ![An arm reaching around a ball](examples/assets/render_collision.png) | **Collision-aware IK and planning.** The red arm is plain IK, straight through the ball. The white arm reaches the same point and stays clear. RRT-Connect and time-optimal trajectories use the same distance checks. |
| ![Reachable workspace of a UR5e, cut open](examples/assets/render_workspace.png) | **Workspace maps.** Every point the wrist can reach, cut open. Yellow is where the arm moves freely, blue is close to a singularity. |

It also has:

- **Dynamics**: O(n) inverse dynamics and mass matrix, checked against MuJoCo.
- **File conversion**: `kinfast.to_mjcf("panda.urdf", out="panda.xml")`, with bad inertias, flipped limits and `<mimic>` joints handled at load.
- **Safety checks**: test a trajectory for joint, speed, torque and collision limits before running it, and watch for faults while it runs. See [docs/WORLD_MODEL_AUDITS.md](docs/WORLD_MODEL_AUDITS.md).

## Speed

Laptop CPU.

| | before | kinfast | |
|---|---|---|---|
| FK, one Panda pose, `robot.compile()` | 680 us | 15 us | 46x |
| Jacobian, one Panda pose, `robot.compile()` | 1160 us | 15 us | 80x |
| Inverse dynamics, 28 joints, batch of 8 | 743 ms | 7.5 ms | 99x |
| Mass matrix, 28 joints, batch of 8 | 44.4 ms | 9.0 ms | 4.9x |

"Before" is kinfast's own general-purpose path, not another library. For big
batches it is in the same range as `pytorch_kinematics` and somewhat slower on
FK: 17.2 ms against 12.2 ms for 10,000 poses, though kinfast returns all 13 link
frames and `pytorch_kinematics` returns one. On a GPU, cuRobo is faster than
both. Full tables are in [BENCHMARK.md](examples/assets/BENCHMARK.md); rerun
them with `python examples/benchmark.py`.

## Robots it has been run on

- 19 of 20 models tried from the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), including Unitree G1, ANYmal C, Spot and Shadow Hand. Cassie fails, because ball joints are not supported. [Results](examples/assets/MENAGERIE.md)
- 13 public URDFs, unmodified: Panda, KUKA iiwa, UR5, xArm6, SO-100, SO-101, A1, Laikago, Minitaur, Husky and others. [Results](examples/assets/GALLERY.md)

Have an SO-101? Start with [the tutorial](docs/SO101_TUTORIAL.md). For a
quadruped, see [docs/QUADRUPED.md](docs/QUADRUPED.md).

## How it is tested

About 970 tests, and the important ones compare against something that is not kinfast:

- FK against `pytorch_kinematics`: 1.3e-7 m worst case over 512 random Panda poses
- FK and dynamics against MuJoCo
- Jacobians against finite differences
- Converted MJCF files loaded back into MuJoCo and compared with the original URDF

## Limits

- Not a simulator. There is no contact, so use MuJoCo or Genesis for that.
- Not hard real-time.
- No ball or free joints. A floating base loads as fixed, with a note.
- Dynamics are only as good as the inertias in the robot file.
- MuJoCo and PyBullet ignore `<mimic>` in URDFs, so use `chain.expand_q` when comparing with them.

## More

[API reference](docs/API.md) | [GPU notes](docs/GPU.md) | [Changelog](CHANGELOG.md) | [MIT license](LICENSE)

The pictures come from `python examples/render_robots.py`. kinfast computes every
pose and MuJoCo only draws them, using the UR5e model from the MuJoCo Menagerie.

"""Draw the README pictures: every joint angle comes from kinfast, MuJoCo only renders it.

    python examples/menagerie.py --fetch     # once, downloads the UR5e meshes
    pip install mujoco pillow
    python examples/render_robots.py         # writes field, solutions, collision, workspace
    python examples/render_robots.py field --frames out/   # the solve as numbered frames
"""
import argparse
import math
import os

import mujoco
import numpy as np
import torch
from PIL import Image

import kinfast

HERE = os.path.dirname(os.path.abspath(__file__))
ORANGE = (1.0, 0.45, 0.08, 1.0)


class Studio:
    """One UR5e model drawn as many times as needed, in one scene."""

    def __init__(self, menagerie, w=1600, h=900, shadows=1.5, floor=(.17, .18, .20, 1)):
        self.path = os.path.join(menagerie, "universal_robots_ur5e", "ur5e.xml")
        spec = mujoco.MjSpec.from_file(self.path)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = w, h
        spec.visual.quality.offsamples, spec.visual.quality.shadowsize = 8, 8192
        spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [.28] * 3, [.32] * 3
        spec.visual.headlight.specular = [0] * 3
        spec.visual.rgba.haze = [.09, .10, .12, 1]
        spec.visual.global_.fovy, spec.visual.map.shadowclip = 27, shadows
        spec.visual.map.znear, spec.visual.map.zfar = .01, 60
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[.16, .18, .21], rgb2=[.05, .055, .065], width=512, height=512)
        for light in list(spec.lights):
            spec.delete(light)
        spec.worldbody.add_light(pos=[-3, -4, 7], dir=[.4, .5, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                                 diffuse=[.75, .73, .70], castshadow=True)
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05], rgba=floor, group=5)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, h, w, max_geom=60000)
        self.first = mujoco.MjvOption()
        self.first.geomgroup[5] = 1
        self.rest, self.pert = mujoco.MjvOption(), mujoco.MjvPerturb()
        self.robot = kinfast.load(self.path)
        names = [self.m.joint(i).name for i in range(self.m.njnt)]
        assert names == list(self.robot.joint_names), "joint order differs between MuJoCo and kinfast"

    def arm(self, q, at=(0, 0), tint=None, alpha=1.0, first=False, cam=None):
        self.m.body("base").pos[:2] = at
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        scn = self.r.scene
        a = 0 if first else scn.ngeom
        if first:
            self.r.update_scene(self.d, camera=cam, scene_option=self.first)
        else:
            mujoco.mjv_addGeoms(self.m, self.d, self.rest, self.pert, mujoco.mjtCatBit.mjCAT_ALL, scn)
        for g in scn.geoms[a:scn.ngeom]:
            if g.type != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if tint is not None and g.rgba[2] > .5:   # the light and blue shells, not the dark joints
                g.rgba[:3] = tint
            g.rgba[3] = alpha

    def ball(self, p, radius, rgba):
        scn = self.r.scene
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius),
                            np.asarray(p, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scn.ngeom += 1

    def shot(self):
        return self.r.render().copy()


def camera(look, dist, az, el):
    c = mujoco.MjvCamera()
    c.lookat[:], c.distance, c.azimuth, c.elevation = look, dist, az, el
    return c


def clear_of_floor(robot, q, z=.09):
    """True where every link from the elbow outwards stays above z."""
    return robot.fk_all(q)[:, 4:, 2, 3].amin(1) > z


def field(st, side=12, steps=48):
    """A batch of arms, each with its own target, stepped through one batched IK call at a time."""
    rb, n = st.robot, side * side
    torch.manual_seed(3)
    goal = rb.random_configs(6000)
    goal = goal[clear_of_floor(rb, goal, .25)]
    target = rb.fk(goal)
    q = torch.tensor([[0., -1.57, 1.57, -1.57, -1.57, 0.]]).repeat(len(target), 1)
    q[:, 0] = torch.atan2(target[:, 1, 3], target[:, 0, 3]) + math.pi
    path = [q]
    for _ in range(steps):
        q, info = rb.ik(target, q0=q, iters=1, step=.16)
        path.append(q)
    q, info = rb.ik(target, q0=q, iters=60)
    path = torch.stack(path)
    err = (rb.fk(q)[:, :3, 3] - target[:, :3, 3]).norm(dim=1)
    above = torch.stack([clear_of_floor(rb, p) for p in path]).all(0)
    print(f"field: {len(q)} targets from one start pose, {(err < 1e-3).float().mean():.1%} solved to 1 mm without restarts")
    keep = torch.nonzero((err < 1e-3) & above & ((path[-1] - path[0]).abs().amax(1) < 3.2))[:n, 0]
    assert len(keep) == n, len(keep)
    path = torch.cat([path[:, keep], q[None, keep]]).numpy()
    tip = (target[keep, :3, 3] + .16 * target[keep, :3, 1]).numpy()  # just off the flange, so it can be seen
    at = np.stack(np.meshgrid(np.arange(side), np.arange(side)), -1).reshape(-1, 2) * 1.25
    at = at - at.mean(0)
    cam = camera([0.1, 0.1, .3], 15.5, 124, -21)

    def frame(k):
        for i in range(n):
            st.arm(path[k, i], at[i], first=i == 0, cam=cam)
            st.ball(tip[i] + [*at[i], 0], .05, ORANGE)
        return st.shot()
    return frame, len(path)


def solutions(st):
    """Every distinct way the arm can hold one pose, found by restarting from random seeds in one batch."""
    rb = st.robot
    torch.manual_seed(1)
    target = rb.fk(torch.tensor([[.35, -1.75, 1.75, -1.3, -1.2, .4]]))
    q, info = rb.ik(target.repeat(4000, 1, 1), q0=rb.random_configs(4000), iters=200)
    q = q[info["final_error"] < 1e-3]
    q = torch.atan2(q.sin(), q.cos())
    uniq = []
    for x in q:
        if all(torch.atan2((x - u).sin(), (x - u).cos()).abs().max() > .05 for u in uniq):
            uniq.append(x)
    print(f"solutions: {len(uniq)} distinct joint solutions for one pose from 4000 seeds")
    uniq = [u for u in uniq if clear_of_floor(rb, u[None], 0.02)[0]]
    print(f"           {len(uniq)} of them stay above the table")
    tint = [(.96, .55, .20), (.36, .66, .95), (.50, .82, .46), (.93, .42, .50), (.80, .66, .95), (.96, .80, .30), (.45, .85, .85), (.85, .85, .85)]
    cam = camera([-.16, -.02, .36], 2.3, 150, -12)
    for i, u in enumerate(uniq):
        st.arm(u.numpy(), tint=tint[i % 8], first=i == 0, cam=cam)
    return st.shot()


def collision(st):
    """The same target twice: plain IK runs through the ball, collision-aware IK goes around it."""
    from kinfast.collision import collision_aware_ik, distance_to_obstacles
    rb = st.robot
    line = lambda y, L, k, r: [(0., y, float(z), r) for z in np.linspace(0, L, k)]
    model = rb.sphere_model({"upper_arm_link": line(0., .425, 7, .07), "forearm_link": line(0., .392, 7, .06),
                             "wrist_1_link": [(0., .06, 0., .06)], "wrist_2_link": [(0., 0., .05, .06)]})
    plain = torch.tensor([[0., -1.75, 1.75, -1.45, -1.57, 0.]])
    frames = rb.fk_all(plain)
    li = rb.link_id("wrist_3_link")
    target = frames[:, li, :3, 3]
    c = (frames[:, rb.link_id("forearm_link"), :3, 3] * .55 + frames[:, rb.link_id("wrist_1_link"), :3, 3] * .45)
    rad = torch.tensor([.13])
    seeds = plain + .9 * torch.randn(48, 6, generator=torch.Generator().manual_seed(0))
    safe, info = collision_aware_ik(model, target.expand(48, 3), seeds, li, c, rad)
    ok = (info["pos_error"] < 2e-3) & (info["clearance"] > .015) & clear_of_floor(rb, safe, .12)
    dist = (safe - plain).abs().sum(1).masked_fill(~ok, 1e9)
    best = safe[dist.argmin()]
    print(f"collision: plain clearance {distance_to_obstacles(model, plain, c, rad).item():+.3f} m, "
          f"collision-aware {info['clearance'][dist.argmin()].item():+.3f} m, "
          f"tip error {info['pos_error'][dist.argmin()].item() * 1000:.1f} mm ({int(ok.sum())}/48 seeds worked)")
    cam = camera([-.3, .0, .38], 2.45, 62, -12)
    st.arm(best.detach().numpy(), first=True, cam=cam)
    st.arm(plain[0].numpy(), tint=(.95, .25, .22), alpha=.38)
    st.ball(c[0].numpy(), .13, ORANGE)
    st.ball(target[0].numpy(), .03, (1, 1, 1, 1))
    return st.shot()


def workspace(st, n=40000):
    """Where the wrist can go, cut open, coloured by how freely it can still move there."""
    rb = st.robot
    torch.manual_seed(0)
    q = rb.random_configs(n * 3)
    p = rb.fk(q)[:, :3, 3]
    w = rb.manipulability(q)
    keep = (p[:, 2] > .02) & (p[:, 1] > .1)
    p, w = p[keep][:n].numpy(), w[keep][:n].detach().numpy()
    w = np.clip(w / np.quantile(w, .97), 0, 1)
    stops = np.array([[.20, .24, .55], [.16, .52, .70], [.35, .78, .55], [.98, .84, .28]])
    rgb = np.stack([np.interp(w, np.linspace(0, 1, 4), stops[:, k]) for k in range(3)], 1)
    st.arm([0, -2.0, 1.7, -1.3, -1.57, 0], first=True, cam=camera([0, .2, .42], 3.7, 78, -13))
    for a, b in zip(p, rgb):
        st.ball(a, .0075, (*b, 1))
    print(f"workspace: {len(p)} of {n * 3} sampled poses shown")
    return st.shot()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*", default=["field", "solutions", "collision", "workspace"])
    ap.add_argument("--menagerie", default=os.path.join(HERE, "assets", "menagerie"))
    ap.add_argument("--out", default=os.path.join(HERE, "assets"))
    ap.add_argument("--frames", help="also write every step of the field solve to this folder")
    ap.add_argument("--size", default="1600x900")
    a = ap.parse_args()
    for name in a.what:
        st = Studio(a.menagerie, *map(int, a.size.split("x")), shadows=11 if name == "field" else 1.5)
        if name == "field":
            frame, k = field(st)
            im = frame(k - 1)
            if a.frames:
                os.makedirs(a.frames, exist_ok=True)
                for i in range(k):
                    Image.fromarray(frame(i)).save(os.path.join(a.frames, f"{i:03d}.png"))
        else:
            im = {"solutions": solutions, "collision": collision, "workspace": workspace}[name](st)
        Image.fromarray(im).save(os.path.join(a.out, f"render_{name}.png"))
        st.r.close()


if __name__ == "__main__":
    main()

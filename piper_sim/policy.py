"""Policies for the two-arm PIPER sim.

A policy sees an observation and returns an action, at CONTROL_HZ:

    obs = {
        "time": float,                               # s
        "qpos": {"a": [6 joint rad + gripper m], "b": [...]},
        "images": {"cam3": HxWx3 uint8, "a/wrist": ..., "b/wrist": ...},   # only if policy.needs_images
        "depth":  {"cam3": HxW float32 metres, ...},  # only if policy.needs_depth; 0 = no reading
        "objects": {"can_a": [x, y, z], ...},         # privileged; a learned policy should not use it
        "baskets": {"a": [x, y, z], "b": [...]},
    }
    action = {"a": [6 joint targets rad + gripper opening m], "b": [...]}

That is the same layout as LeRobot's observation.state / action (6 joints + gripper per arm), so a trained model
only has to implement act(). To plug one in, subclass Policy in a file and point the viewer at it.
"""
import numpy as np
import mujoco

CONTROL_HZ = 20
GRIP_OPEN, GRIP_CLOSED = 0.035, 0.0
HOME = np.array([0, 1.57, -1.3485, 0, 0, 0])


class Policy:
    name = "base"
    needs_images = False   # RGB from the 3 cameras
    needs_depth = False    # depth from the same 3 cameras (they are RGB-D)

    def reset(self, model, data):
        pass

    def act(self, obs):
        raise NotImplementedError

    def status(self):
        return ""


class HoldPolicy(Policy):
    """Keeps both arms at home with the gripper open. Useful to check the loop runs."""
    name = "hold (home)"

    def act(self, obs):
        return {arm: list(HOME) + [GRIP_OPEN] for arm in ("a", "b")}


class ArmIK:
    """Damped least-squares IK for one arm's grasp point (site '<arm>/tcp'): position + gripper pointing down."""

    def __init__(self, model, arm):
        self.m = model
        self.d = mujoco.MjData(model)          # scratch data, never stepped
        self.site = model.site(f"{arm}/tcp").id
        self.body6 = model.body(f"{arm}/link6").id
        jids = [model.joint(f"{arm}/joint{j}").id for j in range(1, 7)]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.lo, self.hi = model.jnt_range[jids].T

    def solve(self, q0, target, iters=30, rot_w=0.3):
        d, q = self.d, np.array(q0, float)
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        down = np.array([0, 0, -1.0])
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            pos = d.site_xpos[self.site]
            z6 = d.xmat[self.body6].reshape(3, 3)[:, 2]
            e_pos = np.asarray(target) - pos
            e_rot = np.cross(z6, down)
            if np.linalg.norm(e_pos) < 1e-3 and np.linalg.norm(e_rot) < 1e-2:
                break
            mujoco.mj_jacSite(self.m, d, jacp, jacr, self.site)
            P = np.eye(3) - np.outer(z6, z6)          # yaw about the gripper axis is free
            J = np.vstack([jacp[:, self.dadr], rot_w * (P @ jacr[:, self.dadr])])
            e = np.concatenate([e_pos, rot_w * e_rot])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return q, float(np.linalg.norm(e_pos))


class ScriptedPickPlace(Policy):
    """Each arm puts its can, then its ball, into its basket. Uses true object positions (privileged).

    Plans grasp-point waypoints and turns each into joint targets with IK, moving in straight lines at SPEED.
    """
    name = "scripted pick & place"
    SPEED = 0.20          # m/s along a straight segment
    ABOVE = 0.12          # approach height above the grasp point
    CARRY_Z = 0.30        # height for moving between object and basket
    DROP_Z = 0.22         # release height over the basket

    def reset(self, model, data):
        self.m = model
        self.ik = {arm: ArmIK(model, arm) for arm in ("a", "b")}
        self.plan = {arm: [] for arm in ("a", "b")}
        self.cur = {}
        self.q = {}
        self.grip = {arm: GRIP_OPEN for arm in ("a", "b")}
        self.phase = {arm: "start" for arm in ("a", "b")}
        self.started = False
        for arm in ("a", "b"):
            self.q[arm] = np.array([data.qpos[a] for a in self.ik[arm].qadr])
            self.cur[arm] = data.site(f"{arm}/tcp").xpos.copy()

    def _build_plan(self, arm, obs):
        steps = []
        basket = np.array(obs["baskets"][arm])
        for obj in (f"can_{arm}", f"ball_{arm}"):
            p = np.array(obs["objects"][obj])
            grasp = np.array([p[0], p[1], max(p[2], 0.04)])
            steps += [
                ("open", None, f"{obj}: open"),
                ("move", grasp + [0, 0, self.ABOVE], f"{obj}: above"),
                ("move", grasp, f"{obj}: down"),
                ("close", None, f"{obj}: grip"),
                ("move", grasp + [0, 0, self.CARRY_Z - grasp[2]], f"{obj}: lift"),
                ("move", np.array([basket[0], basket[1], self.CARRY_Z]), f"{obj}: to basket"),
                ("move", np.array([basket[0], basket[1], self.DROP_Z]), f"{obj}: lower"),
                ("open", None, f"{obj}: release"),
                ("move", np.array([basket[0], basket[1], self.CARRY_Z]), f"{obj}: up"),
            ]
        steps.append(("home", None, "home"))
        return steps

    def act(self, obs):
        if not self.started:
            for arm in ("a", "b"):
                self.plan[arm] = self._build_plan(arm, obs)
            self.started = True
        dt = 1.0 / CONTROL_HZ
        out = {}
        for arm in ("a", "b"):
            out[arm] = self._step_arm(arm, dt)
        return out

    def _step_arm(self, arm, dt):
        plan = self.plan[arm]
        if plan:
            kind, goal, label = plan[0]
            self.phase[arm] = label
            if kind in ("open", "close"):
                self.grip[arm] = GRIP_OPEN if kind == "open" else GRIP_CLOSED
                plan[0] = ("wait", 0.6, label)
            elif kind == "wait":
                goal -= dt
                if goal > 0:
                    plan[0] = ("wait", goal, label)
                else:
                    plan.pop(0)
            elif kind == "move":
                delta = goal - self.cur[arm]
                dist = np.linalg.norm(delta)
                step = self.SPEED * dt
                if dist <= step:
                    self.cur[arm] = goal.copy()
                    plan.pop(0)
                else:
                    self.cur[arm] = self.cur[arm] + delta / dist * step
                self.q[arm], _ = self.ik[arm].solve(self.q[arm], self.cur[arm])
            elif kind == "home":
                self.q[arm] = self.q[arm] + np.clip(HOME - self.q[arm], -0.05, 0.05)
                if np.abs(HOME - self.q[arm]).max() < 1e-3:
                    plan.pop(0)
        else:
            self.phase[arm] = "done"
        return list(self.q[arm]) + [self.grip[arm]]

    def status(self):
        return " | ".join(f"{arm.upper()}: {self.phase[arm]}" for arm in ("a", "b"))


POLICIES = {"scripted": ScriptedPickPlace, "hold": HoldPolicy}


def load_policy(name):
    """'scripted', 'hold', or 'path/to/file.py:ClassName' for your own (e.g. a trained model wrapper)."""
    if name in POLICIES:
        return POLICIES[name]()
    if ":" in name:
        import importlib.util
        path, cls = name.rsplit(":", 1)
        spec = importlib.util.spec_from_file_location("user_policy", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, cls)()
    raise ValueError(f"unknown policy {name!r}")

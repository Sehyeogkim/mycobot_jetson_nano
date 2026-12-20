"""One recording session for a task (profiles.py: box_ball = Task 1, bag_pack = Task 2): the same schema, cameras
and tick for teleop and scripted demos.

A control tick (20 Hz, CONTROL_HZ) is: observe (images + state at t) -> action at t -> record the pair -> apply the
action and step physics 1/20 s. So row t holds the observation the action was chosen from, as LeRobot expects.

Dataset features (all float32; joint angles rad, gripper opening m, positions m in the world frame):
    observation.state              14  per arm a/b: joint1..joint6, gripper opening (finger joint7)
    observation.tcp                 6  actual grasp-point (tcp site) xyz of arm a, then arm b
    observation.environment_state   n  privileged task state, per task (profiles.py env_state_names), e.g.
                                       box_ball: ball xyz, box xyz, box yaw, lid hinge angle (8); for analysis /
                                       state-based policies; a vision policy should not use it
    action                         14  per arm: joint1..6 targets, gripper command (0 closed .. 0.035 open)
    action.tcp_target               6  the Cartesian tcp target the joint targets were solved for (a, then b)
    observation.images.cam3        180x320 RGB (rendered 360x640, area-downsampled 2x, like a scaled D435 stream)
    observation.images.a_wrist     240x320 RGB
    observation.images.b_wrist     240x320 RGB
"""
import pathlib
import sys

import mujoco
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "tasks"))
sys.path.insert(0, str(HERE))
from base import WaypointArm  # noqa: E402
from lerobot_writer import LeRobotWriter, vector_feature  # noqa: E402
from policy import CONTROL_HZ, GRIP_CLOSED, GRIP_OPEN  # noqa: E402
import profiles  # noqa: E402

ARMS = ("a", "b")
CAMS = {"cam3": (180, 320), "a_wrist": (240, 320), "b_wrist": (240, 320)}     # dataset image sizes (h, w)
DISPLAY = {"cam3": (360, 640), "a_wrist": (240, 320), "b_wrist": (240, 320)}  # what the operator sees
MJ_CAM = {"cam3": "cam3", "a_wrist": "a/wrist", "b_wrist": "b/wrist"}
JOINTS = [f"{a}/{j}" for a in ARMS for j in [f"joint{i}" for i in range(1, 7)] + ["gripper"]]
DEFAULT_TASK = "box_ball"


def vectors(profile):
    return {
        "observation.state": vector_feature(JOINTS),
        "observation.tcp": vector_feature([f"{a}/tcp_{c}" for a in ARMS for c in "xyz"]),
        "observation.environment_state": vector_feature(list(profile.env_state_names)),
        "action": vector_feature(JOINTS),
        "action.tcp_target": vector_feature([f"{a}/tcp_target_{c}" for a in ARMS for c in "xyz"]),
    }


def open_writer(profile, root=None):
    return LeRobotWriter(root or profile.root, CONTROL_HZ, vectors(profile), CAMS)


class TeleopArm(WaypointArm):
    """WaypointArm + a wrist yaw that turns smoothly (YAW_RATE) toward yaw_goal, for tasks with a wrist toggle
    (the IK keeps the fingers closing along (cos yaw, sin yaw)). yaw None: the IK leaves the yaw free."""
    YAW_RATE = np.pi / 2          # rad/s: a 90 deg turn takes 1 s

    def __init__(self, arm, ik, q, cur, yaw=None):
        super().__init__(arm, ik, q, cur)
        self.yaw = self.yaw_goal = yaw

    def servo(self, v_xyz, grip, base_xy, dt=None, actual=None, max_lead=0.03):
        dt = dt or 1.0 / CONTROL_HZ
        if self.yaw is not None and self.yaw != self.yaw_goal:
            self.yaw += float(np.clip(self.yaw_goal - self.yaw, -self.YAW_RATE * dt, self.YAW_RATE * dt))
            self.ik.u = np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0])
        return super().servo(v_xyz, grip, base_xy, dt=dt, actual=actual, max_lead=max_lead)


class Session:
    def __init__(self, task=DEFAULT_TASK, seed=0, sensor_fx=False, writer=None):
        self.profile = profiles.get(task) if isinstance(task, str) else task
        self.task = self.profile.make_task()
        self.env = self.profile.make_env(self.task, seed, sensor_fx)
        self.m, self.d = self.env.m, self.env.d
        self.writer = writer
        self.base_xy = {a: self.d.body(f"{a}/base_link").xpos[:2].copy() for a in ARMS}
        self.log = []
        self.reset(seed)

    @property
    def task_text(self):
        return self.profile.task_text

    def reset(self, seed):
        """New scene for `seed`, both arms placed in the READY pose (gripper down, hand at READY_TCP), settled."""
        if self.writer and self.writer.recording:
            self.writer.discard()
        self.seed = seed
        self.env.reset(seed)
        self.env.running = False
        self.arms = {}
        ready = self.profile.ready_tcp
        for a in ARMS:
            yaw = self.profile.wrist[a][0] if self.profile.wrist else None
            ik = self.profile.make_ik(self.m, a, yaw)
            target = [self.base_xy[a][0], ready[0], ready[1]]
            q = np.array([self.d.qpos[i] for i in ik.qadr])
            for _ in range(10):                                   # from HOME the wrist has to turn over: iterate
                q, err = ik.solve(q, target, iters=50)
            self.d.qpos[ik.qadr] = q
            self.d.qvel[ik.dadr] = 0
            self.arms[a] = TeleopArm(a, ik, q, target, yaw)
            self.env.apply({a: list(q) + [GRIP_OPEN]})
        mujoco.mj_forward(self.m, self.d)
        self.env.step(0.5)                                          # settle (running is False: physics only)
        self.d.time = 0.0
        for a in ARMS:                                              # start from where the hand really is
            self.arms[a].cur = self.d.site(f"{a}/tcp").xpos.copy()
        self.profile.on_reset(self)

    def toggle_wrist(self, arms):
        """Turn the wrist of `arms` 90 deg (between the profile's two finger directions). False if the task has none."""
        if not self.profile.wrist:
            return False
        for a in arms:
            y0, y1 = self.profile.wrist[a]
            arm = self.arms[a]
            arm.yaw_goal = y1 if abs(arm.yaw_goal - y0) < 1e-6 else y0
        return True

    # ---- observation
    def images(self, display=False):
        """Rendered camera images. display=True: the operator's sizes; else the dataset sizes."""
        out = {}
        for k, cam in MJ_CAM.items():
            img = self.env.render(cam, size=DISPLAY[k])
            if not display and DISPLAY[k] != CAMS[k]:
                h, w = CAMS[k]
                img = np.asarray(Image.fromarray(img).resize((w, h), Image.BOX))
            out[k] = img
        return out

    @staticmethod
    def to_dataset(display_imgs):
        out = {}
        for k, img in display_imgs.items():
            if img.shape[:2] != CAMS[k]:
                h, w = CAMS[k]
                img = np.asarray(Image.fromarray(img).resize((w, h), Image.BOX))
            out[k] = img
        return out

    def state(self):
        d = self.d
        q = []
        for a in ARMS:
            q += [float(d.joint(f"{a}/joint{j}").qpos[0]) for j in range(1, 8)]
        tcp = np.concatenate([d.site(f"{a}/tcp").xpos for a in ARMS])
        return np.array(q), tcp, self.profile.env_state(self.m, d, self.task)

    def success(self):
        return self.task.success(self.m, self.d)

    # ---- one control tick
    def tick(self, action, images=None, tcp_target=None):
        """Record (if a writer is recording) the current observation with `action`, then apply it and step."""
        if self.writer and self.writer.recording:
            q, tcp, env_state = self.state()
            act = np.concatenate([action[a] for a in ARMS])
            tgt = (np.concatenate([self.arms[a].cur for a in ARMS]) if tcp_target is None
                   else np.asarray(tcp_target, float))
            imgs = self.to_dataset(images) if images is not None else self.images()
            self._step(action)
            ok, _ = self.success()
            self.writer.add_frame(imgs, {"observation.state": q, "observation.tcp": tcp,
                                         "observation.environment_state": env_state, "action": act,
                                         "action.tcp_target": tgt}, ok)
        else:
            self._step(action)

    def _step(self, action):
        self.env.apply(action)
        self.env.step(1.0 / CONTROL_HZ)
        msg = self.profile.after_step(self)
        if msg:
            self.log.append(msg)

    def hold(self, arm):
        a = self.arms[arm]
        return list(a.q) + [a.grip]

    def teleop_action(self, cmd):
        """cmd = {arm: (v_xyz, grip_closed)} from inputs.Mapper; arms not in cmd hold still."""
        out = {}
        for a in ARMS:
            if a in cmd:
                v, closed = cmd[a]
                out[a] = self.arms[a].servo(v, GRIP_CLOSED if closed else GRIP_OPEN, self.base_xy[a],
                                            actual=self.d.site(f"{a}/tcp").xpos)
            else:
                out[a] = self.hold(a)
        return out

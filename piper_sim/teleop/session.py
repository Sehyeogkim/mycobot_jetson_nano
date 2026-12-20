"""One recording session for Task 1 (box_ball): the same schema, cameras and tick for teleop and scripted demos.

A control tick (20 Hz, CONTROL_HZ) is: observe (images + state at t) -> action at t -> record the pair -> apply the
action and step physics 1/20 s. So row t holds the observation the action was chosen from, as LeRobot expects.

Dataset features (all float32; joint angles rad, gripper opening m, positions m in the world frame):
    observation.state              14  per arm a/b: joint1..joint6, gripper opening (finger joint7)
    observation.tcp                 6  actual grasp-point (tcp site) xyz of arm a, then arm b
    observation.environment_state   8  ball xyz, box xyz, box yaw, lid hinge angle (privileged; for analysis /
                                       state-based policies; a vision policy should not use it)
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
from base import TaskEnv, WaypointArm  # noqa: E402
from box_ball import BoxBallTask  # noqa: E402
from lerobot_writer import LeRobotWriter, vector_feature  # noqa: E402
from policy import CONTROL_HZ, GRIP_CLOSED, GRIP_OPEN, ArmIK  # noqa: E402

ARMS = ("a", "b")
TASK_TEXT = "put the tennis ball into the box and close the box"
CAMS = {"cam3": (180, 320), "a_wrist": (240, 320), "b_wrist": (240, 320)}     # dataset image sizes (h, w)
DISPLAY = {"cam3": (360, 640), "a_wrist": (240, 320), "b_wrist": (240, 320)}  # what the operator sees
MJ_CAM = {"cam3": "cam3", "a_wrist": "a/wrist", "b_wrist": "b/wrist"}
JOINTS = [f"{a}/{j}" for a in ARMS for j in [f"joint{i}" for i in range(1, 7)] + ["gripper"]]
VECTORS = {
    "observation.state": vector_feature(JOINTS),
    "observation.tcp": vector_feature([f"{a}/tcp_{c}" for a in ARMS for c in "xyz"]),
    "observation.environment_state": vector_feature(["ball_x", "ball_y", "ball_z", "box_x", "box_y", "box_z",
                                                     "box_yaw", "lid_angle"]),
    "action": vector_feature(JOINTS),
    "action.tcp_target": vector_feature([f"{a}/tcp_target_{c}" for a in ARMS for c in "xyz"]),
}
DEFAULT_ROOT = HERE.parent / "datasets" / "box_ball"
READY_TCP = (-0.05, 0.30)   # every episode starts with both hands here (world y, z; x = the arm's base x), pointing down


def open_writer(root=DEFAULT_ROOT):
    return LeRobotWriter(root, CONTROL_HZ, VECTORS, CAMS)


class Session:
    def __init__(self, seed=0, sensor_fx=False, writer=None):
        self.task = BoxBallTask()
        self.env = TaskEnv(self.task, seed=seed, sensor_fx=sensor_fx)
        self.m, self.d = self.env.m, self.env.d
        self.writer = writer
        self.base_xy = {a: self.d.body(f"{a}/base_link").xpos[:2].copy() for a in ARMS}
        self.reset(seed)

    def reset(self, seed):
        """New scene for `seed`, both arms placed in the READY pose (gripper down, hand at READY_TCP), settled."""
        if self.writer and self.writer.recording:
            self.writer.discard()
        self.seed = seed
        self.env.reset(seed)
        self.env.running = False
        self.arms = {}
        for a in ARMS:
            ik = ArmIK(self.m, a)
            target = [self.base_xy[a][0], READY_TCP[0], READY_TCP[1]]
            q = np.array([self.d.qpos[i] for i in ik.qadr])
            for _ in range(10):                                   # from HOME the wrist has to turn over: iterate
                q, err = ik.solve(q, target, iters=50)
            self.d.qpos[ik.qadr] = q
            self.d.qvel[ik.dadr] = 0
            self.arms[a] = WaypointArm(a, ik, q, target)
            self.env.apply({a: list(q) + [GRIP_OPEN]})
        mujoco.mj_forward(self.m, self.d)
        self.env.step(0.5)                                          # settle (running is False: physics only)
        self.d.time = 0.0
        for a in ARMS:                                              # start from where the hand really is
            self.arms[a].cur = self.d.site(f"{a}/tcp").xpos.copy()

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
        box = d.body("box")
        yaw = float(np.arctan2(box.xmat[3], box.xmat[0]))
        env_state = np.concatenate([d.body("ball").xpos, box.xpos, [yaw, d.joint("lid_hinge").qpos[0]]])
        return np.array(q), tcp, env_state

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
            self.env.apply(action)
            self.env.step(1.0 / CONTROL_HZ)
            ok, _ = self.success()
            self.writer.add_frame(imgs, {"observation.state": q, "observation.tcp": tcp,
                                         "observation.environment_state": env_state, "action": act,
                                         "action.tcp_target": tgt}, ok)
        else:
            self.env.apply(action)
            self.env.step(1.0 / CONTROL_HZ)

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

"""Generic task template for the 2-arm PIPER sim. Nothing in here knows about boxes, balls or baskets.

A task is a small class (see `Task`) that
  1. adds its props to the shared scene (`build(spec)`, called on a copy of build_scene.build() with the basket-task
     props removed: room, floor, cars, arms and cameras stay exactly as in scene.xml),
  2. randomises them per seed (`randomize(model, data, rng)`),
  3. judges success from ground truth (`success(model, data) -> (bool, details)`),
  4. supplies a scripted policy (`policy()`), with the same obs/action layout as policy.py.

`TaskEnv` is a SimEnv (same rendering, sensor_fx, policy loop) that compiles the task scene in memory instead of
loading scene.xml, and reports the task's own objects in obs. `run_episode` / `evaluate` / `Recorder` are shared.

No shared file is modified: SimEnv, ArmIK, HOME etc. are imported and reused as is.
"""
import json
import pathlib
import subprocess
import sys

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SIM = HERE.parent
sys.path.insert(0, str(SIM))
import build_scene  # noqa: E402
from policy import CONTROL_HZ, GRIP_OPEN, HOME  # noqa: E402
from sim_env import ARMS, SimEnv  # noqa: E402
from sensor_fx import SensorFX, enabled_from_env  # noqa: E402

BASKET_PROPS = [f"{kind}_{arm}" for kind in ("basket", "can", "ball") for arm in ARMS]


def base_spec(keep=()):
    """build_scene.build() minus the basket task's props (baskets, cans, balls) except those named in keep.
    Scene hook: a task gets this spec and adds its own bodies, materials and contact pairs."""
    spec = build_scene.build()
    for name in BASKET_PROPS:
        if name not in keep:
            spec.delete(spec.body(name))
    return spec


class Task:
    """Override the methods below. `objects` = body names reported in obs['objects'] (privileged positions)."""
    name = "base"
    objects = ()
    episode_seconds = 30.0

    def build(self, spec):
        return spec

    def make_spec(self):
        return self.build(base_spec())

    def randomize(self, model, data, rng):
        pass

    def extra_obs(self, model, data):
        """Task-specific privileged state (e.g. a hinge angle), reported as obs['task']."""
        return {}

    def success(self, model, data):
        return False, {}

    def policy(self):
        raise NotImplementedError

    def write_scene(self, path):
        """Save the task scene as MJCF (for the viewer / inspection). Asset paths are made relative to path."""
        path = pathlib.Path(path)
        xml = self.make_spec().to_xml()
        import os
        rel = lambda p: os.path.relpath(p, path.parent)  # noqa: E731
        xml = xml.replace(str(build_scene.PIPER_XML.parent / "assets"), rel(build_scene.PIPER_XML.parent / "assets"))
        xml = xml.replace(str(build_scene.TEXTURES), rel(build_scene.TEXTURES))
        path.write_text(xml)
        return path


def set_free_pose(model, data, body, pos, yaw=0.0):
    """Place a free-jointed body at pos with a yaw about world z."""
    j = model.body(body).jntadr[0]
    a = model.jnt_qposadr[j]
    data.qpos[a:a + 3] = pos
    data.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.qvel[model.jnt_dofadr[j]:model.jnt_dofadr[j] + 6] = 0


class TaskEnv(SimEnv):
    """SimEnv on a task's scene. Same render / render_depth / sensor_fx / step / apply."""

    def __init__(self, task, seed=0, sensor_fx=None, fx_seed=0):
        self.task = task
        self.m = task.make_spec().compile()
        self.d = mujoco.MjData(self.m)
        self.sensor_fx = enabled_from_env() if sensor_fx is None else bool(sensor_fx)
        self.fx = SensorFX(seed=fx_seed)
        self._renderers = {}
        self.policy = None
        self.running = False
        self.seed = seed
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        mujoco.mj_resetData(self.m, self.d)
        for arm in ARMS:
            for j, v in enumerate(HOME, 1):
                self.d.joint(f"{arm}/joint{j}").qpos = v
        self.apply({arm: list(HOME) + [GRIP_OPEN] for arm in ARMS})
        self.task.randomize(self.m, self.d, np.random.default_rng(self.seed))
        mujoco.mj_forward(self.m, self.d)
        for _ in range(int(0.5 / self.m.opt.timestep)):        # let props settle before the policy starts
            mujoco.mj_step(self.m, self.d)
        self.d.time = 0.0
        self.running = False
        self.next_ctrl = 0.0

    def obs(self, with_images=False, with_depth=False):
        o = {"time": self.d.time, "qpos": {}, "objects": {}, "poses": {}}
        for arm in ARMS:
            q = [float(self.d.joint(f"{arm}/joint{j}").qpos[0]) for j in range(1, 7)]
            o["qpos"][arm] = q + [float(self.d.joint(f"{arm}/joint7").qpos[0])]
        for name in self.task.objects:
            o["objects"][name] = self.d.body(name).xpos.tolist()
            o["poses"][name] = (self.d.body(name).xpos.tolist(), self.d.body(name).xmat.reshape(3, 3).tolist())
        o["task"] = self.task.extra_obs(self.m, self.d)
        if with_images:
            from sim_env import POLICY_CAMS
            o["images"] = {c: self.render(c) for c in POLICY_CAMS}
        if with_depth:
            from sim_env import POLICY_CAMS
            o["depth"] = {c: self.render_depth(c) for c in POLICY_CAMS}
        return o

    def start(self, policy=None):
        self.policy = policy or self.task.policy()
        self.policy.reset(self.m, self.d)
        self.running = True
        self.next_ctrl = self.d.time

    def status(self):
        ok, info = self.task.success(self.m, self.d)
        return {"running": self.running, "policy": self.policy.name if self.policy else None,
                "phase": self.policy.status() if self.policy else "", "success": ok, **info}


class Recorder:
    """cam3 (top, 640x360) over both wrist cameras (320x240 each) -> one mp4 via ffmpeg, at `fps` sim-time frames."""

    def __init__(self, env, path, fps=20, speed=1.0):
        self.env, self.path, self.dt = env, pathlib.Path(path), 1.0 / fps
        self.next_t = 0.0
        self.proc = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x600",
             "-r", str(fps * speed), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
             str(self.path)], stdin=subprocess.PIPE)

    def frame(self):
        e = self.env
        top = e.render("cam3", size=(360, 640))
        bottom = np.hstack([e.render("a/wrist"), e.render("b/wrist")])
        return np.vstack([top, bottom])

    def maybe(self):
        if self.env.d.time + 1e-9 >= self.next_t:
            self.proc.stdin.write(self.frame().tobytes())
            self.next_t += self.dt

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


def run_episode(task, seed, sensor_fx=False, video=None, seconds=None, env=None, verbose=False):
    """One episode: reset with seed, run the task's scripted policy, judge success. Returns a result dict."""
    env = env or TaskEnv(task, seed=seed, sensor_fx=sensor_fx)
    env.reset(seed)
    env.start()
    rec = Recorder(env, video) if video else None
    seconds = seconds or task.episode_seconds
    chunk = 0.05
    last_phase = None
    while env.d.time < seconds:
        env.step(chunk)
        if rec:
            rec.maybe()
        if verbose:
            ph = env.policy.status()
            if ph != last_phase:
                print(f"  t={env.d.time:5.2f}  {ph}")
                last_phase = ph
        if getattr(env.policy, "finished", False) and env.d.time > getattr(env.policy, "finished_at", 0) + 1.0:
            break
    if rec:
        rec.close()
    ok, info = task.success(env.m, env.d)
    ik = {a: round(arm.max_err * 1000, 1) for a, arm in getattr(env.policy, "arms", {}).items()}
    return {"seed": seed, "success": ok, "sim_seconds": round(env.d.time, 2), **info, "max_ik_err_mm": ik}


def evaluate(task, seeds, sensor_fx=False, out=None):
    env = TaskEnv(task, seed=seeds[0], sensor_fx=sensor_fx)
    results = []
    for s in seeds:
        r = run_episode(task, s, env=env)
        results.append(r)
        print(json.dumps(r))
    rate = sum(r["success"] for r in results) / len(results)
    summary = {"task": task.name, "episodes": len(results), "success_rate": rate, "results": results}
    if out:
        pathlib.Path(out).write_text(json.dumps(summary, indent=1))
    print(f"{task.name}: success {sum(r['success'] for r in results)}/{len(results)} = {rate:.0%}")
    return summary


class WaypointArm:
    """Generic per-arm step machine used by scripted task policies: a list of steps executed at CONTROL_HZ.

    Steps: ("move", xyz, label) straight line at speed; ("grip", width_m, label); ("wait", seconds, label);
           ("until", callable(obs) -> bool, label); ("home", None, label); ("call", callable(obs) -> [steps], label)
           expands into more steps at run time (lets a plan read the scene when it gets there).
    """

    def __init__(self, arm, ik, q0, tcp0, speed=0.2):
        self.arm, self.ik, self.q, self.cur = arm, ik, np.array(q0, float), np.array(tcp0, float)
        self.speed, self.grip, self.plan, self.phase, self.err = speed, GRIP_OPEN, [], "start", 0.0
        self.max_err = 0.0          # worst IK error on arriving at a waypoint (m): > ~5 mm = target out of reach

    @property
    def done(self):
        return not self.plan

    # ---- teleop: Cartesian velocity servo on the same target + IK (cur += v * dt)
    WORKSPACE = dict(z=(0.025, 0.45), reach=0.55)   # tcp z range (m), max horizontal distance from the arm base; IK guard does the rest

    def servo(self, v_xyz, grip, base_xy, dt=None, actual=None, max_lead=0.03):
        """One control tick of velocity teleop: move the Cartesian target by v*dt (m/s), clamp it to the workspace,
        solve IK, set the gripper (m). If IK can't reach the new target within 1 cm (e.g. the wrist can't point
        down there), the target stays where it was, so it never runs away from the arm. If `actual` (the real tcp
        position) is given and the hand is blocked (target more than max_lead ahead of it), the target only moves
        in ways that don't increase the lead."""
        dt = dt or 1.0 / CONTROL_HZ
        W = self.WORKSPACE
        tgt = self.cur + np.asarray(v_xyz, float) * dt
        # Clamp to the workspace, but never push a target that starts outside it (e.g. HOME is 0.68 m up):
        # it may still move back toward the workspace.
        tgt[2] = np.clip(tgt[2], min(W["z"][0], self.cur[2]), max(W["z"][1], self.cur[2]))
        base_xy = np.asarray(base_xy, float)
        off = tgt[:2] - base_xy
        r, r0 = np.linalg.norm(off), np.linalg.norm(self.cur[:2] - base_xy)
        lim = max(W["reach"], r0)
        if r > lim:
            tgt[:2] = base_xy + off / r * lim
        if actual is not None:
            lead, lead0 = np.linalg.norm(tgt - actual), np.linalg.norm(self.cur - actual)
            if lead > max_lead and lead > lead0:
                tgt = self.cur.copy()
        q, err = self.ik.solve(self.q, tgt)
        if err > 0.01:                         # unreachable (e.g. wrist can't point down there): don't move further
            q, err = self.ik.solve(self.q, self.cur)
            tgt = self.cur
        self.q, self.err, self.cur, self.grip = q, err, tgt, grip
        self.phase = "teleop"
        return list(self.q) + [self.grip]

    def step(self, obs):
        dt = 1.0 / CONTROL_HZ
        while self.plan:
            kind, goal, label = self.plan[0][:3]
            self.phase = label
            if kind == "call":
                self.plan[0:1] = goal(obs)
                continue
            if kind == "grip":
                self.grip = goal
                self.plan[0] = ("wait", 0.6, label)
            elif kind == "wait":
                if goal - dt > 0:
                    self.plan[0] = ("wait", goal - dt, label)
                else:
                    self.plan.pop(0)
            elif kind == "until":
                if goal(obs):
                    self.plan.pop(0)
                    continue
            elif kind == "move":
                speed = self.plan[0][3] if len(self.plan[0]) > 3 else self.speed
                delta = np.asarray(goal) - self.cur
                dist = np.linalg.norm(delta)
                arrived = dist <= speed * dt
                if arrived:
                    self.cur = np.asarray(goal, float).copy()
                    self.plan.pop(0)
                else:
                    self.cur = self.cur + delta / dist * speed * dt
                self.q, self.err = self.ik.solve(self.q, self.cur)
                if arrived:
                    self.max_err = max(self.max_err, self.err)
            elif kind == "home":
                self.q = self.q + np.clip(HOME - self.q, -0.05, 0.05)
                if np.abs(HOME - self.q).max() < 1e-3:
                    self.plan.pop(0)
            break
        if not self.plan:
            self.phase = "done"
        return list(self.q) + [self.grip]

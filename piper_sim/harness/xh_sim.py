"""X-Harness-style task harness for the two-arm PIPER sim, ported from the real-robot harness
(WEMINE robot/jetson_nano/harness/xh.py, branch jetson_nano_jeff; HANDOFF.md §6).

Layers, as on the real robot:
  L1 perception : cam3 (the D435 between the cars) RGB + depth. The VLM only points at pixels; tools turn a
                  pixel into 3D by back-projecting the sim depth through the camera intrinsics, then into the
                  arm's base frame. The VLM never outputs a 3D pose.
  L2 code       : programs with set_task / get_action / update_step (programs/put_in_basket.py).
  L3 runtime    : closed loop in Python with no VLM calls. ProgramError -> status "rescue" + snapshot, and only
                  then the VLM is called again (re-point at what is left). InfrastructureError -> halt.
  L4 robot      : SimRobot, the same calls as robot_server.py (absolute targets in the base frame, mm,
                  refuses unreachable targets), driven by IK on the sim arm.

    python piper_sim/harness/xh_sim.py run --arm a --seed 3            # one arm, mock VLM, writes an episode
    python piper_sim/harness/xh_sim.py eval --episodes 20 --noise 6 --miss 0.15 --sensor-fx
    python piper_sim/harness/xh_sim.py cost                             # dry-run cost per backend, no calls
"""
import argparse
import importlib.util
import json
import pathlib
import subprocess
import sys
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = pathlib.Path(__file__).parent
SIM = HERE.parent
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(HERE))
sys.modules.setdefault("xh_sim", sys.modules[__name__])   # programs do `from xh_sim import ProgramError`

from policy import ArmIK, CONTROL_HZ, GRIP_OPEN, HOME  # noqa: E402
from sim_env import SimEnv  # noqa: E402

EPISODES = HERE / "episodes"
CAMERA = "cam3"
VLM_SIZE = (360, 640)          # (h, w) of the frame the VLM points on, and of the depth used to back-project
VIDEO_SIZE = (360, 640)
VIDEO_DT = 0.25                # s of sim time between video frames
TASK = "put the can and the ball into the basket"


class InfrastructureError(RuntimeError):
    """Sim / renderer / backend fault: halt, never scored as a policy failure."""


class ProgramError(RuntimeError):
    """The program failed in a way the VLM may rescue (unreachable mark, missed grasp, dropped object)."""


# ---------------------------------------------------------------- L1 camera model
class Camera:
    """Pinhole model of a MuJoCo camera at a given image size (square pixels, fovy from the model)."""

    def __init__(self, m, d, name, size):
        self.h, self.w = size
        cid = m.camera(name).id
        self.f = (self.h / 2) / np.tan(np.radians(m.cam_fovy[cid]) / 2)
        self.pos = d.cam_xpos[cid].copy()
        self.R = d.cam_xmat[cid].reshape(3, 3).copy()     # columns: camera x (right), y (up), z (backwards)

    def project(self, p):
        """World point -> (u, v) pixel (u right, v down, pixel centres at +0.5)."""
        c = self.R.T @ (np.asarray(p) - self.pos)
        return (self.w / 2 + self.f * c[0] / -c[2], self.h / 2 - self.f * c[1] / -c[2])

    def ray(self, u, v):
        """Unit ray direction (world) through pixel (u, v)."""
        c = np.array([(u - self.w / 2) / self.f, -(v - self.h / 2) / self.f, -1.0])
        r = self.R @ c
        return r / np.linalg.norm(r)

    def backproject(self, u, v, depth):
        """Pixel + depth along the optical axis (m) -> world point."""
        c = np.array([(u - self.w / 2) / self.f * depth, -(v - self.h / 2) / self.f * depth, -depth])
        return self.pos + self.R @ c

    def info(self):
        return {"width": self.w, "height": self.h, "f_px": round(self.f, 2), "cx": self.w / 2, "cy": self.h / 2}


# ---------------------------------------------------------------- episode log
class EpisodeLog:
    def __init__(self, name, record_video=True):
        self.dir = EPISODES / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "steps.jsonl"
        self.path.write_text("")
        self.n_snap = 0
        self.video = [] if record_video else None

    def event(self, e):
        e = {"wall": round(time.time(), 3), **e}
        with open(self.path, "a") as f:
            f.write(json.dumps(e, default=_json_default) + "\n")

    def snapshot(self, img, label, marks=None):
        self.n_snap += 1
        im = Image.fromarray(img)
        if marks:
            dr = ImageDraw.Draw(im)
            for name, (u, v) in marks.items():
                dr.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(0, 255, 255), width=2)
                dr.text((u + 7, v - 7), name, fill=(0, 255, 255))
        name = f"{self.n_snap:02d}_{label}.jpg"
        im.save(self.dir / name, quality=85)
        return name

    def write_video(self, fps=int(round(1 / VIDEO_DT * 2))):
        """mp4 at 2x sim speed via ffmpeg (h264). Skipped if ffmpeg is missing."""
        if not self.video:
            return None
        h, w = self.video[0].shape[:2]
        out = self.dir / "episode.mp4"
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", str(out)]
        try:
            p = subprocess.run(cmd, input=b"".join(f.tobytes() for f in self.video), capture_output=True)
        except FileNotFoundError:
            return None
        return out.name if p.returncode == 0 else None


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ---------------------------------------------------------------- L4 robot
class SimRobot:
    """One sim arm behind the real robot server's interface. Units mm, base frame of `<arm>/base_link`
    (+x toward the task zone, z up from the base, the floor is at z = -310 mm)."""

    SPEED = 0.20           # m/s along a straight segment (same as the scripted policy)
    SETTLE_S = 0.3
    MAX_ERR_MM = 15
    FLOOR_CLEAR_MM = 15    # refuse grasp-point targets lower than this above the floor (like XH_Z_MIN)
    MAX_REACH_MM = 560     # refuse targets farther than this from the base axis (reach.py: ~57 cm pointing down)

    def __init__(self, env, arm, log=None, recorder=None):
        self.env, self.m, self.d, self.arm = env, env.m, env.d, arm
        self.log, self.recorder = log, recorder
        self.ik = ArmIK(self.m, arm)
        self.q = np.array([self.d.qpos[a] for a in self.ik.qadr])
        self.grip = float(self.d.actuator(f"{arm}/gripper").ctrl[0])
        b = self.d.body(f"{arm}/base_link")
        self.base_pos, self.base_R = b.xpos.copy(), b.xmat.reshape(3, 3).copy()
        self.floor_z_mm = -self.base_pos[2] * 1000

    # frames
    def to_base(self, p_world):
        return self.base_R.T @ (np.asarray(p_world) - self.base_pos) * 1000

    def to_world(self, p_mm):
        return self.base_pos + self.base_R @ (np.asarray(p_mm, float) / 1000)

    # time
    def _tick(self, seconds):
        n = max(1, int(round(seconds * CONTROL_HZ)))
        for _ in range(n):
            self.env.apply({self.arm: list(self.q) + [self.grip]})
            t_end = self.d.time + 1.0 / CONTROL_HZ
            while self.d.time < t_end:
                mujoco.mj_step(self.m, self.d)
            if self.recorder:
                self.recorder()

    def _tcp(self):
        return self.d.site(f"{self.arm}/tcp").xpos.copy()

    def _call(self, tool, args, out):
        if self.log:
            self.log.event({"tool": tool, "arm": self.arm, "args": args, "result": out})
        return out

    # API
    def state(self):
        return self._call("state", {}, {"xyz_mm": self.to_base(self._tcp()).round(1).tolist(),
                                        "gripper": self.gripper_value()})

    def gripper_value(self):
        """0 = closed, 100 = fully open (finger travel), like the real gripper reading."""
        return round(float(self.d.joint(f"{self.arm}/joint7").qpos[0]) / GRIP_OPEN * 100, 1)

    def move_xyz(self, x, y, z):
        args = {"x": x, "y": y, "z": z}
        goal = self.to_world([x, y, z])
        if z - self.floor_z_mm < self.FLOOR_CLEAR_MM or np.hypot(x, y) > self.MAX_REACH_MM:
            self._call("move_xyz", args, {"refused": "outside workspace"})
            raise ProgramError(f"move_xyz({x:.0f}, {y:.0f}, {z:.0f}) refused: outside workspace")
        q_goal, err = self.ik.solve(self.q, goal, iters=100)
        if err > 0.01:
            self._call("move_xyz", args, {"refused": f"no IK solution ({err * 1000:.0f} mm)"})
            raise ProgramError(f"move_xyz({x:.0f}, {y:.0f}, {z:.0f}) refused: unreachable")
        start = self._tcp()
        cur = self.ik_target = start
        dist = np.linalg.norm(goal - start)
        n = max(1, int(np.ceil(dist / (self.SPEED / CONTROL_HZ))))
        for i in range(1, n + 1):
            cur = start + (goal - start) * i / n
            self.q, _ = self.ik.solve(self.q, cur)
            self._tick(1.0 / CONTROL_HZ)
        self._tick(self.SETTLE_S)
        e = self.to_base(self._tcp()) - np.array([x, y, z])
        out = {"reached": self.to_base(self._tcp()).round(1).tolist(), "error_mm": e.round(1).tolist(),
               "settled": bool(np.abs(e).max() <= self.MAX_ERR_MM)}
        return self._call("move_xyz", args, out)

    def gripper(self, value):
        self.grip = float(np.clip(value, 0, 100)) / 100 * GRIP_OPEN
        self._tick(0.6)
        return self._call("gripper", {"value": value}, {"reached": self.gripper_value()})

    def home(self):
        target = np.array(HOME, float)
        while np.abs(target - self.q).max() > 1e-3:
            self.q = self.q + np.clip(target - self.q, -0.05, 0.05)
            self._tick(1.0 / CONTROL_HZ)
        self._tick(self.SETTLE_S)
        return self._call("home", {}, {"ok": True})


# ---------------------------------------------------------------- L1/L2 tools for programs
class Tools:
    def __init__(self, env, robot, log):
        self.env, self.robot, self.log = env, robot, log
        self.cam = None
        self.depth = None

    def capture(self):
        """Grab the RGB frame the VLM sees and the matching depth (with sensor effects if they are on)."""
        rgb = self.env.render(CAMERA, size=VLM_SIZE)
        self.depth = self.env.render_depth(CAMERA, size=VLM_SIZE)
        self.cam = Camera(self.env.m, self.env.d, CAMERA, VLM_SIZE)
        return rgb

    def pixel_to_base(self, u, v, win=3):
        """Back-project pixel (u, v) of the last captured frame to the arm base frame (mm).
        Uses the median of the valid depth readings in a (2*win+1)^2 window; ProgramError if none."""
        if self.depth is None:
            raise InfrastructureError("pixel_to_base before capture()")
        h, w = self.depth.shape
        iu, iv = int(u), int(v)
        if not (0 <= iu < w and 0 <= iv < h):
            raise ProgramError(f"mark ({u:.0f}, {v:.0f}) is outside the image")
        patch = self.depth[max(0, iv - win):iv + win + 1, max(0, iu - win):iu + win + 1]
        valid = patch[patch > 0]
        if valid.size < 3:
            raise ProgramError(f"no depth reading around mark ({u:.0f}, {v:.0f})")
        z = float(np.median(valid))
        world = self.cam.backproject(u, v, z)
        return self.robot.to_base(world), self.robot.to_base(self.cam.pos + self.cam.ray(u, v)) - \
            self.robot.to_base(self.cam.pos)

    def pixel_to_plane(self, u, v, height_mm):
        """Intersect the camera ray through (u, v) with the horizontal plane `height_mm` above the floor
        (base frame, mm). For flat things whose height is known (the basket floor), no depth needed."""
        if self.cam is None:
            raise InfrastructureError("pixel_to_plane before capture()")
        d = self.cam.ray(u, v)
        z = height_mm / 1000
        if d[2] >= -1e-6:
            raise ProgramError(f"mark ({u:.0f}, {v:.0f}) does not look down at the floor")
        world = self.cam.pos + d * (z - self.cam.pos[2]) / d[2]
        return self.robot.to_base(world)

    def snap_to_object(self, near_mm, radius_px=40, z_band_mm=(15, 130), keep_out=None, cluster_mm=45):
        """Closed-loop perception without the VLM: capture a fresh frame, project `near_mm` (base frame) into it,
        and find the nearest thing standing 15-130 mm off the floor within `radius_px`. Returns
        (centre_xy_mm, top_height_above_floor_mm) or None. `keep_out` = ((x0, x1), (y0, y1)) base-frame box to
        ignore (the basket). The arm at approach height is above the band, so it is not picked up."""
        self.capture()
        floor = self.robot.floor_z_mm
        u0, v0 = self.cam.project(self.robot.to_world(near_mm))
        h, w = self.depth.shape
        us, vs = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        sel = ((us - u0) ** 2 + (vs - v0) ** 2 < radius_px ** 2) & (self.depth > 0)
        if not sel.any():
            return None
        uu, vv, dd = us[sel], vs[sel], self.depth[sel]
        f, cx, cy = self.cam.f, self.cam.w / 2, self.cam.h / 2
        cam_pts = np.stack([(uu - cx) / f * dd, -(vv - cy) / f * dd, -dd], 1)
        world = self.cam.pos + cam_pts @ self.cam.R.T
        base = (world - self.robot.base_pos) @ self.robot.base_R * 1000
        hgt = base[:, 2] - floor
        ok = (hgt > z_band_mm[0]) & (hgt < z_band_mm[1])
        if keep_out is not None:
            (x0, x1), (y0, y1) = keep_out
            ok &= ~((base[:, 0] > x0) & (base[:, 0] < x1) & (base[:, 1] > y0) & (base[:, 1] < y1))
        if ok.sum() < 5:
            return None
        pts, hgt, pd = base[ok], hgt[ok], (uu[ok] - u0) ** 2 + (vv[ok] - v0) ** 2
        seed = pts[np.argmin(pd)]
        cl = np.linalg.norm(pts[:, :2] - seed[:2], axis=1) < cluster_mm
        out = (pts[cl, :2].mean(0), float(np.percentile(hgt[cl], 90)))
        self.log.event({"tool": "snap_to_object", "near_mm": near_mm, "found_xy_mm": out[0], "top_mm": out[1],
                        "pixels": int(cl.sum())})
        return out


# ---------------------------------------------------------------- episode setup and runner
def randomize_objects(env, rng, jitter_x=0.03, jitter_y=0.02, min_gap=0.075):
    """Move each arm's can and ball by a random offset around their LAYOUT spots (upright, at rest)."""
    for arm in "ab":
        base = {o: env.d.body(f"{o}_{arm}").xpos.copy() for o in ("can", "ball")}
        while True:
            off = {o: np.array([rng.uniform(-jitter_x, jitter_x), rng.uniform(-jitter_y, jitter_y), 0])
                   for o in base}
            if np.linalg.norm((base["can"] + off["can"] - base["ball"] - off["ball"])[:2]) > min_gap:
                break
        for o in base:
            adr = env.m.joint(env.m.body(f"{o}_{arm}").jntadr[0]).qposadr[0]
            env.d.qpos[adr:adr + 3] = base[o] + off[o]
            env.d.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(env.m, env.d)
    for _ in range(250):                      # 0.5 s to settle
        mujoco.mj_step(env.m, env.d)


def load_program(path):
    spec = importlib.util.spec_from_file_location("policy_program", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Program


def ask_vlm(vlm, tools, log, arm, labels, purpose, context=""):
    rgb = tools.capture()
    t0 = time.time()
    try:
        res = vlm.point(rgb, arm, labels, tools.cam, context=context)
    except InfrastructureError:
        raise
    except Exception as e:                    # any backend failure is infrastructure, not a policy failure
        raise InfrastructureError(f"VLM backend {vlm.name}: {type(e).__name__}: {e}")
    marks = {k: tuple(v) for k, v in res["points"].items()}
    snap = log.snapshot(rgb, f"{purpose}_{arm}", marks)
    log.event({"vlm": vlm.name, "arm": arm, "purpose": purpose, "labels": labels, "context": context,
               "marks_px": marks, "usage": res.get("usage", {}), "latency_s": round(time.time() - t0, 3),
               "frame": snap, "camera": tools.cam.info()})
    return marks


def run_arm(env, vlm, arm, log, program_cls, max_rescues=2, max_steps=80, recorder=None):
    """Run the program for one arm. Returns a result dict (status success / failed / rescue_exhausted / halt)."""
    robot = SimRobot(env, arm, log, recorder)
    tools = Tools(env, robot, log)
    placed, rescues, calls = [], 0, 0
    labels = ["can", "ball", "basket"]
    try:
        marks = ask_vlm(vlm, tools, log, arm, labels, "start")
        calls += 1
        while True:
            prog = program_cls()
            try:
                prog.set_task(TASK, tools, {"marks": marks, "skip": list(placed)})
                for step in range(max_steps):
                    action = prog.get_action()
                    if action.get("done"):
                        result = {"status": "success" if action.get("success") else "failed",
                                  "reason": action.get("reason")}
                        break
                    prog.update_step(action["run"](), tools)
                else:
                    raise ProgramError(f"no decision after {max_steps} steps")
                placed = list(prog.placed)
                break
            except ProgramError as e:
                placed = list(prog.placed) if hasattr(prog, "placed") else placed
                log.event({"status": "rescue", "arm": arm, "reason": str(e), "placed": placed})
                rescues += 1
                if rescues > max_rescues:
                    result = {"status": "rescue_exhausted", "reason": str(e)}
                    break
                robot.gripper(100)               # let go of anything half-held and clear the camera's view
                robot.home()
                left = [o for o in ("can", "ball") if o not in placed]
                marks = ask_vlm(vlm, tools, log, arm, left + ["basket"], "rescue", context=str(e))
                calls += 1
    except InfrastructureError as e:
        result = {"status": "halt", "reason": str(e)}
    result.update({"arm": arm, "rescues": max(0, rescues), "vlm_calls": calls, "program_placed": placed})
    in_basket = {o: env.in_basket(f"{o}_{arm}") for o in ("can", "ball")}
    result["in_basket"] = in_basket
    result["task_success"] = all(in_basket.values())
    log.event({"result": result})
    return result


def run_episode(name, vlm, seed, sensor_fx, arms=("a", "b"), program="put_in_basket", video=True):
    env = SimEnv(sensor_fx=sensor_fx, fx_seed=seed)
    rng = np.random.default_rng(seed)
    randomize_objects(env, rng)
    if hasattr(vlm, "bind"):
        vlm.bind(env, np.random.default_rng(seed + 10_000))
    log = EpisodeLog(name, record_video=video)
    vid_r = None
    if video:
        vid_r = mujoco.Renderer(env.m, height=VIDEO_SIZE[0], width=VIDEO_SIZE[1])
        opt = mujoco.MjvOption()
        opt.sitegroup[:] = 0
        state = {"next": 0.0}

        def recorder():
            if env.d.time >= state["next"]:
                vid_r.update_scene(env.d, camera=CAMERA, scene_option=opt)
                img = vid_r.render()
                log.video.append(env.fx.rgb(img) if env.sensor_fx else img)
                state["next"] += VIDEO_DT
    else:
        recorder = None
    log.event({"task": TASK, "seed": seed, "sensor_fx": sensor_fx, "vlm": vlm.describe(), "program": program,
               "objects_start_cm": {o: (env.d.body(o).xpos * 100).round(1) for o in
                                    ("can_a", "ball_a", "can_b", "ball_b")}})
    prog_cls = load_program(HERE / "programs" / f"{program}.py")
    t0 = time.time()
    results = [run_arm(env, vlm, arm, log, prog_cls, recorder=recorder) for arm in arms]
    for arm in arms:                                     # let things settle, then judge from ground truth
        SimRobot(env, arm)._tick(0.5)
    for r in results:
        r["in_basket"] = {o: env.in_basket(f"{o}_{r['arm']}") for o in ("can", "ball")}
        r["task_success"] = all(r["in_basket"].values())
    summary = {"episode": name, "seed": seed, "sensor_fx": sensor_fx, "vlm": vlm.describe(),
               "arms": results, "success": all(r["task_success"] for r in results),
               "sim_s": round(env.d.time, 2), "wall_s": round(time.time() - t0, 2)}
    log.event({"summary": summary})
    if vid_r:
        vid_r.close()
        summary["video"] = log.write_video()
    rgb = env.render(CAMERA, size=VLM_SIZE)
    log.snapshot(rgb, "end")
    (log.dir / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    for r in env._renderers.values():
        r.close()
    return summary


# ---------------------------------------------------------------- CLI
def main():
    import vlm as vlm_mod
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "eval"):
        s = sub.add_parser(name)
        s.add_argument("--backend", default="mock", choices=["mock"],
                       help="only the mock runs here; paid backends are dry-run only (see `cost`)")
        s.add_argument("--noise", type=float, default=0.0, help="mock pointing noise, px std at 640x360")
        s.add_argument("--miss", type=float, default=0.0, help="mock chance a point lands off the object")
        s.add_argument("--sensor-fx", action="store_true")
        s.add_argument("--no-video", action="store_true")
        if name == "run":
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--arm", default="ab")
        else:
            s.add_argument("--episodes", type=int, default=20)
            s.add_argument("--seed0", type=int, default=100)
            s.add_argument("--tag", default=None)
    sub.add_parser("cost")
    a = ap.parse_args()
    if a.cmd == "cost":
        vlm_mod.print_cost_table()
        return
    vlm = vlm_mod.MockVLM(noise_px=a.noise, miss_rate=a.miss)
    if a.cmd == "run":
        s = run_episode(f"run_s{a.seed}_{'fx' if a.sensor_fx else 'clean'}_n{a.noise:g}_m{a.miss:g}", vlm, a.seed,
                        a.sensor_fx, arms=tuple(a.arm), video=not a.no_video)
        print(json.dumps(s, indent=1, default=_json_default))
        return
    tag = a.tag or f"{'fx' if a.sensor_fx else 'clean'}_n{a.noise:g}_m{a.miss:g}"
    rows = []
    for i in range(a.episodes):
        seed = a.seed0 + i
        s = run_episode(f"{tag}/ep{i:02d}_s{seed}", vlm, seed, a.sensor_fx, video=not a.no_video)
        rows.append(s)
        arms = " ".join(f"{r['arm']}:{'ok' if r['task_success'] else 'FAIL'}({r['status']},resc {r['rescues']})"
                        for r in s["arms"])
        print(f"{tag} ep{i:02d} seed {seed}: {arms}  sim {s['sim_s']} s, wall {s['wall_s']} s", flush=True)
    (EPISODES / tag / "eval.json").write_text(json.dumps(rows, indent=1, default=_json_default))
    arm_runs = [r for s in rows for r in s["arms"]]
    print(json.dumps(summarize(tag, rows), indent=1))


def summarize(tag, rows):
    arm_runs = [r for s in rows for r in s["arms"]]
    n = len(arm_runs)
    return {"config": tag, "episodes": len(rows), "arm_runs": n,
            "episode_success": sum(s["success"] for s in rows) / len(rows),
            "arm_success": sum(r["task_success"] for r in arm_runs) / n,
            "objects_in_basket": sum(sum(r["in_basket"].values()) for r in arm_runs) / (2 * n),
            "program_claimed_success_but_wrong": sum(r["status"] == "success" and not r["task_success"]
                                                     for r in arm_runs),
            "mean_rescues": sum(r["rescues"] for r in arm_runs) / n,
            "mean_vlm_calls_per_episode": sum(r["vlm_calls"] for r in arm_runs) / len(rows),
            "halts": sum(r["status"] == "halt" for r in arm_runs)}


if __name__ == "__main__":
    main()

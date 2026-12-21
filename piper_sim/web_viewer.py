"""Live MuJoCo viewer + policy runner for piper_sim/scene.xml in the browser.

    python piper_sim/web_viewer.py --task bag_pack  # or zip_pack, box_ball
    python piper_sim/web_viewer.py            # http://127.0.0.1:8810
    python piper_sim/web_viewer.py --sensor-fx   # start with D435-like effects on the camera views (toggle on page)

The main thread steps the physics in real time (calling the running policy at 20 Hz) and renders JPEG frames:
a big orbitable view plus the three policy cameras (third-person cam3 and both wrist cameras). The page shows
them as MJPEG streams, has joint sliders, and start/stop for a policy. Localhost only.
"""
import argparse
import io
import json
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mujoco
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from sim_env import POLICY_CAMS, SimEnv  # noqa: E402
from policy import POLICIES  # noqa: E402

PORT = 8810
W, H, FPS = 1024, 640, 20
VIEWS = ("free", "cam3", "top", "overview")


# colour map for depth pictures: near = red/yellow, far = blue, no reading = black
_STOPS = np.array([[180, 20, 30], [250, 160, 40], [240, 240, 90], [90, 200, 150], [40, 110, 200], [30, 30, 110]], float)
DEPTH_LUT = np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(_STOPS)), _STOPS[:, k])
                      for k in range(3)], 1).astype(np.uint8)
DEPTH_RANGE = {"cam3": (0.5, 1.5), "a/wrist": (0.05, 1.0), "b/wrist": (0.05, 1.0)}   # metres shown near..far


def colour_depth(depth, cam):
    lo, hi = DEPTH_RANGE[cam]
    idx = np.clip((depth - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    img = DEPTH_LUT[idx]
    img[depth <= 0] = 0
    return img


def jpeg(img, q=80):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=q)
    return buf.getvalue()


class Viewer:
    def __init__(self, task=None, sensor_fx=None):
        self.task = task
        if task:
            sys.path.insert(0, str(HERE / "tasks"))
            import bag_pack, box_ball, zip_pack
            from base import TaskEnv
            cls, model = {"box_ball": (TaskEnv, box_ball.TASK),
                          "bag_pack": (bag_pack.BagEnv, bag_pack.TASK),
                          "zip_pack": (zip_pack.ZipEnv, zip_pack.TASK)}[task]
            self.env = cls(model, seed=100, sensor_fx=sensor_fx)
            self.policies = {"scripted": model.policy().name}
            self.objects = model.objects
        else:
            self.env = SimEnv(sensor_fx=sensor_fx)
            self.policies = {k: v.name for k, v in POLICIES.items()}
            self.objects = ("can_a", "ball_a", "can_b", "ball_b")
        self.m, self.d = self.env.m, self.env.d
        self.lock = threading.Lock()
        self.frames = {"main": b""}
        self.frame_id = 0
        self.redraw = threading.Event()
        self.redraw.set()
        self.view = "free"
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.0, -0.1, 0.25]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 2.6, 125.0, -32.0
        if task:
            self.cam.distance = 1.25
            self.cam.lookat[:] = [0, -.14, .20]
        self.error = ""
        self.show_depth = False      # small camera views: RGB or depth

    def set_ctrl(self, name, value):
        with self.lock:
            if self.env.running:
                return
            a = self.m.actuator(name)
            lo, hi = self.m.actuator_ctrlrange[a.id]
            self.d.ctrl[a.id] = float(np.clip(value, lo, hi))

    def state(self):
        with self.lock:
            out = {"time": round(self.d.time, 2), "ctrl": {}, "tcp": {}, "objects": {}, **self.env.status(),
                   "error": self.error, "show_depth": self.show_depth, "sensor_fx": self.env.sensor_fx,
                   "depth_range": {c: list(r) for c, r in DEPTH_RANGE.items()}}
            for i in range(self.m.nu):
                lo, hi = self.m.actuator_ctrlrange[i]
                q = self.d.qpos[self.m.jnt_qposadr[self.m.actuator_trnid[i, 0]]]
                out["ctrl"][self.m.actuator(i).name] = dict(target=float(self.d.ctrl[i]), q=float(q),
                                                            lo=float(lo), hi=float(hi))
            for arm in "ab":
                out["tcp"][arm] = (self.d.site(f"{arm}/tcp").xpos * 100).round(1).tolist()
            out["task"] = self.task
            for b in self.objects:
                out["objects"][b] = (self.d.body(b).xpos * 100).round(1).tolist()
            return out

    def run(self):
        main_r = mujoco.Renderer(self.m, height=H, width=W)
        opt = mujoco.MjvOption()
        opt.sitegroup[:] = 1
        dt, next_t = 1.0 / FPS, time.perf_counter()
        while True:
            # Keep the final frame available without rendering idle copies on the mini.
            if self.task and not self.env.running:
                self.redraw.wait()
                self.redraw.clear()
            with self.lock:
                try:
                    if not self.task or self.env.running:
                        self.env.step(dt)
                    if self.task and self.env.running:
                        policy = self.env.policy
                        if ((policy.finished and self.d.time > policy.finished_at + 1)
                                or self.d.time >= self.env.task.episode_seconds):
                            self.env.stop()
                except Exception as e:          # a broken user policy must not kill the viewer
                    self.env.stop()
                    self.error = f"policy stopped: {type(e).__name__}: {e}"
                cam = self.cam if self.view == "free" else self.view
                main_r.update_scene(self.d, camera=cam, scene_option=opt)
                main = main_r.render()
                if self.show_depth:
                    small = {c: colour_depth(self.env.render_depth(c), c) for c in POLICY_CAMS}
                else:
                    small = {c: self.env.render(c) for c in POLICY_CAMS}
            frames = {"main": jpeg(main)}
            frames.update({c: jpeg(img, 75) for c, img in small.items()})
            self.frames, self.frame_id = frames, self.frame_id + 1
            next_t += dt
            time.sleep(max(0.0, next_t - time.perf_counter()))
            if time.perf_counter() - next_t > 1.0:
                next_t = time.perf_counter()


V: Viewer
PAGE = (HERE / "web_viewer.html").read_text()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/state":
            self._json(V.state())
        elif self.path == "/api/policies":
            self._json(V.policies)
        elif self.path.startswith("/stream/"):
            key = self.path[len("/stream/"):].split("?")[0].replace("_", "/")
            if key not in ("main",) + POLICY_CAMS:
                return self._json({"error": "unknown stream"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            sent_at = 0.0
            try:
                while True:
                    # Repeat a cached idle JPEG so new browsers see a complete multipart frame.
                    if not V.frames.get(key) or (V.frame_id == last and time.monotonic() - sent_at < 1):
                        time.sleep(0.01)
                        continue
                    last, jpg = V.frame_id, V.frames[key]
                    sent_at = time.monotonic()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "bad json"}, 400)
        if self.path == "/api/ctrl":
            try:
                V.set_ctrl(str(req["name"]), float(req["value"]))
            except (KeyError, ValueError, TypeError) as e:
                return self._json({"error": str(e)}, 400)
        elif self.path == "/api/reset":
            with V.lock:
                V.env.reset()
                V.error = ""
        elif self.path == "/api/policy":
            action = req.get("action")
            with V.lock:
                if action == "start":
                    name = str(req.get("name", "scripted"))
                    if name not in V.policies:          # only the built-in list from the page
                        return self._json({"error": "unknown policy"}, 400)
                    V.error = ""
                    if V.task:
                        if V.d.time > 0:
                            V.env.reset()
                        V.env.start()
                    else:
                        V.env.start(name)
                elif action == "stop":
                    V.env.stop()
                else:
                    return self._json({"error": "action must be start or stop"}, 400)
        elif self.path == "/api/view":
            v = str(req.get("view", "free"))
            if v not in VIEWS:
                return self._json({"error": "unknown view"}, 400)
            V.view = v
        elif self.path == "/api/camtype":
            V.show_depth = bool(req.get("depth", False))
        elif self.path == "/api/sensorfx":
            with V.lock:
                V.env.sensor_fx = bool(req.get("on", False))
        elif self.path == "/api/orbit":
            with V.lock:
                V.view = "free"
                V.cam.azimuth -= float(req.get("dx", 0)) * 0.3
                V.cam.elevation = float(np.clip(V.cam.elevation - float(req.get("dy", 0)) * 0.3, -89, 5))
                V.cam.distance = float(np.clip(V.cam.distance * (1 + float(req.get("zoom", 0))), 0.5, 6))
        else:
            return self._json({"error": "not found"}, 404)
        V.redraw.set()
        self._json({"ok": True})


def main():
    global V
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("box_ball", "bag_pack", "zip_pack"))
    parser.add_argument("--sensor-fx", action="store_true", default=None)
    args = parser.parse_args()
    V = Viewer(args.task, args.sensor_fx)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"PIPER sim viewer: http://127.0.0.1:{PORT}", flush=True)
    V.run()   # physics + rendering stay on the main thread (macOS OpenGL prefers it)


if __name__ == "__main__":
    main()

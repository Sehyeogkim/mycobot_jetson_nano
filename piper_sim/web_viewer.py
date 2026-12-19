"""Live MuJoCo viewer for piper_sim/scene.xml in the browser.

    python piper_sim/web_viewer.py            # http://127.0.0.1:8810

One thread steps the physics in real time and renders JPEG frames; the page shows them as an MJPEG stream and
sends joint targets from sliders. Drag on the picture to orbit, wheel to zoom. Localhost only.
"""
import io
import json
import pathlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mujoco
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).parent
PORT = 8810
W, H, FPS = 1024, 640, 20
HOME = [0, 1.57, -1.3485, 0, 0, 0]
ARMS = "ab"


class Sim:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(HERE / "scene.xml"))
        self.d = mujoco.MjData(self.m)
        self.lock = threading.Lock()
        self.frame = b""
        self.frame_id = 0
        self.view = "free"
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.1, 0.0, 0.25]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 2.6, 215.0, -32.0
        self.reset()

    def reset(self):
        with self.lock:
            mujoco.mj_resetData(self.m, self.d)
            for arm in ARMS:
                for j, v in enumerate(HOME, 1):
                    self.d.joint(f"{arm}/joint{j}").qpos = v
                    self.d.actuator(f"{arm}/joint{j}").ctrl = v
            mujoco.mj_forward(self.m, self.d)

    def set_ctrl(self, name, value):
        with self.lock:
            a = self.m.actuator(name)
            lo, hi = self.m.actuator_ctrlrange[a.id]
            self.d.ctrl[a.id] = float(np.clip(value, lo, hi))

    def state(self):
        with self.lock:
            out = {"time": round(self.d.time, 2), "ctrl": {}, "tcp": {}, "objects": {}}
            for i in range(self.m.nu):
                a = self.m.actuator(i)
                lo, hi = self.m.actuator_ctrlrange[i]
                q = self.d.qpos[self.m.jnt_qposadr[self.m.actuator_trnid[i, 0]]]
                out["ctrl"][a.name] = dict(target=float(self.d.ctrl[i]), q=float(q), lo=float(lo), hi=float(hi))
            for arm in ARMS:
                out["tcp"][arm] = (self.d.site(f"{arm}/tcp").xpos * 100).round(1).tolist()
            for b in ("can_a", "ball_a", "can_b", "ball_b"):
                out["objects"][b] = (self.d.body(b).xpos * 100).round(1).tolist()
            return out

    def run(self):
        renderer = mujoco.Renderer(self.m, height=H, width=W)
        opt = mujoco.MjvOption()
        opt.sitegroup[:] = 1
        dt_frame, next_t = 1.0 / FPS, time.perf_counter()
        while True:
            with self.lock:
                t_end = self.d.time + dt_frame
                while self.d.time < t_end:
                    mujoco.mj_step(self.m, self.d)
                cam = self.cam if self.view == "free" else self.view
                renderer.update_scene(self.d, camera=cam, scene_option=opt)
            buf = io.BytesIO()
            Image.fromarray(renderer.render()).save(buf, format="JPEG", quality=80)
            self.frame, self.frame_id = buf.getvalue(), self.frame_id + 1
            next_t += dt_frame
            time.sleep(max(0.0, next_t - time.perf_counter()))
            if time.perf_counter() - next_t > 1.0:
                next_t = time.perf_counter()


SIM = Sim()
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
            self._json(SIM.state())
        elif self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            try:
                while True:
                    if SIM.frame_id == last:
                        time.sleep(0.01)
                        continue
                    last, jpg = SIM.frame_id, SIM.frame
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
                SIM.set_ctrl(str(req["name"]), float(req["value"]))
            except (KeyError, ValueError, TypeError) as e:
                return self._json({"error": str(e)}, 400)
        elif self.path == "/api/reset":
            SIM.reset()
        elif self.path == "/api/view":
            v = str(req.get("view", "free"))
            if v not in ("free", "top", "overview"):
                return self._json({"error": "unknown view"}, 400)
            SIM.view = v
        elif self.path == "/api/orbit":
            with SIM.lock:
                SIM.view = "free"
                SIM.cam.azimuth -= float(req.get("dx", 0)) * 0.3
                SIM.cam.elevation = float(np.clip(SIM.cam.elevation - float(req.get("dy", 0)) * 0.3, -89, 5))
                SIM.cam.distance = float(np.clip(SIM.cam.distance * (1 + float(req.get("zoom", 0))), 0.5, 6))
        else:
            return self._json({"error": "not found"}, 404)
        self._json({"ok": True})


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"PIPER sim viewer: http://127.0.0.1:{PORT}", flush=True)
    SIM.run()   # physics + rendering stay on the main thread (macOS OpenGL prefers it)


if __name__ == "__main__":
    main()

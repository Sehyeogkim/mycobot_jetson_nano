"""Teleoperate the two PIPER arms on Task 1 (ball into box, close the box) and record LeRobot demos.

    .venv/bin/python piper_sim/teleop/teleop.py                       # keyboard, viewer at http://127.0.0.1:8811
    .venv/bin/python piper_sim/teleop/teleop.py --input sense         # PS VR2 Sense controller(s) + keyboard
    .venv/bin/python piper_sim/teleop/teleop.py --input replay:stream.jsonl --headless --lockstep   # tests

Real time at 20 Hz (CONTROL_HZ): each tick reads the input, renders cam3 + both wrist cameras, moves the arm's
Cartesian target by velocity x dt (WaypointArm.servo, same IK as the scripted policy), records the tick if
recording, steps physics, and pushes the frames to the browser. Controls: see inputs.py or the page.
Episodes go to piper_sim/datasets/box_ball (LeRobot v2.1); after save or discard the scene resets to a new seed.
"""
import argparse
import io
import json
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pathlib

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inputs import KEYS, KeyboardSource, Mapper, ReplaySource, SenseSource  # noqa: E402
from session import CONTROL_HZ, DEFAULT_ROOT, TASK_TEXT, Session, open_writer  # noqa: E402

PORT = 8811            # the basket viewer (web_viewer.py) uses 8810


class Combined:
    """Primary source (controller or replay) with the keyboard as fallback: if the primary has no hand connected,
    the keyboard drives; keyboard one-shot events (record, reset, ...) always pass through."""

    def __init__(self, primary, keyboard):
        self.primary, self.keyboard = primary, keyboard
        self.name = f"{primary.name} + keyboard" if primary else "keyboard"

    def latest(self):
        kb = self.keyboard.latest()
        if self.primary is None:
            return kb
        f = dict(self.primary.latest())
        if f.get("R") is None and f.get("L") is None:
            return kb
        f["events"] = list(f.get("events", [])) + kb["events"]
        return f


class Teleop:
    def __init__(self, args):
        self.args = args
        self.writer = open_writer(args.root)
        self.seed = args.seed
        self.sess = Session(seed=self.seed, sensor_fx=args.sensor_fx, writer=self.writer)
        self.keyboard = KeyboardSource()
        primary = None
        if args.input == "sense":
            primary = SenseSource()
        elif args.input.startswith("replay:"):
            primary = ReplaySource(args.input[7:], lockstep=args.lockstep, hz=args.replay_hz)
        self.replay = primary if isinstance(primary, ReplaySource) else None
        self.src = Combined(primary, self.keyboard)
        self.mapper = Mapper()
        self.ticks = 0
        self.saved = []
        self.success_since = None
        self.frames = {}
        self.frame_id = 0
        self.cond = threading.Condition()
        self.status = {}
        self.log = []

    def say(self, msg):
        print(msg, flush=True)
        self.log = (self.log + [msg])[-6:]

    # ---- events
    def new_scene(self):
        self.seed += 1
        self.sess.reset(self.seed)
        self.success_since = None

    def handle(self, ev):
        w = self.writer
        if ev == "record":
            if not w.recording:
                w.start_episode(TASK_TEXT, extra={"source": "teleop", "seed": self.seed, "input": self.src.name})
                self.say(f"REC start (seed {self.seed})")
            else:
                self.finish(save=True)
        elif ev == "discard":
            if w.recording:
                self.say("recording discarded")
                self.finish(save=False)
        elif ev == "reset":
            if w.recording:
                self.say("recording discarded (reset)")
            self.new_scene()
            self.say(f"reset -> seed {self.seed}")

    def finish(self, save):
        ok, info = self.sess.success()
        if save:
            self.writer.ep["extra"].update(success=bool(ok), lid_deg=info["lid_deg"])
            n = len(self.writer.ep["rows"])
            idx = self.writer.save()
            self.saved.append(dict(episode=idx, frames=n, success=bool(ok)))
            self.say(f"saved episode {idx}: {n} frames, success={ok}")
        else:
            self.writer.discard()
        self.new_scene()

    # ---- main loop
    def run(self):
        dt = 1.0 / CONTROL_HZ
        next_t = time.monotonic()
        t_start = time.monotonic()
        while True:
            if self.replay and self.replay.finished:
                break
            if self.args.max_seconds and self.ticks * dt >= self.args.max_seconds:
                break
            frame = self.src.latest()
            cmd, events = self.mapper.update(frame, self.ticks * dt)     # tick clock: same in live and lockstep
            for ev in events:
                self.handle(ev)
            imgs = self.sess.images(display=True) if not self.args.headless or self.writer.recording else None
            action = self.sess.teleop_action(cmd)
            self.sess.tick(action, imgs)
            self.ticks += 1
            ok, info = self.sess.success()
            if ok and self.writer.recording and self.args.auto_save:
                self.success_since = self.success_since or self.ticks
                if (self.ticks - self.success_since) * dt >= self.args.auto_save:
                    self.say("auto-save: task done")
                    self.finish(save=True)
            elif not ok:
                self.success_since = None
            self.status = {
                "input": self.src.name, "hands": [h for h in "LR" if frame.get(h) is not None],
                "active_arm": self.mapper.active.upper() if len(cmd) < 2 else "L->A, R->B",
                "recording": self.writer.recording,
                "rec_frames": len(self.writer.ep["rows"]) if self.writer.recording else 0,
                "seed": self.seed, "sim_time": round(self.sess.d.time, 1), "success": ok, **info,
                "saved": self.saved[-5:], "n_saved": len(self.saved), "dataset": str(self.args.root),
                "total_episodes": self.writer.info["total_episodes"], "log": self.log,
                "rate_hz": round(self.ticks / max(1e-6, time.monotonic() - t_start), 1),
            }
            if not self.args.headless:
                with self.cond:
                    self.frames = {k: jpeg(v) for k, v in imgs.items()}
                    self.frame_id += 1
                    self.cond.notify_all()
            if not self.args.lockstep:
                next_t += dt
                lag = next_t - time.monotonic()
                if lag > 0:
                    time.sleep(lag)
                elif lag < -0.5:
                    next_t = time.monotonic()          # fell behind (slow render): resync, sim time just runs slower
        if self.writer.recording:
            self.say("input ended while recording: episode discarded")
            self.writer.discard()
        return self.saved


def jpeg(img, q=80):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=q)
    return buf.getvalue()


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>PIPER teleop - box task</title>
<style>
body{background:#16181b;color:#ddd;font:14px system-ui;margin:12px}
#row{display:flex;gap:10px} img{border-radius:4px;background:#000;display:block}
#side{display:flex;flex-direction:column;gap:8px} .lbl{font-size:12px;color:#999;margin:2px 0}
#st{margin:8px 0;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.pill{padding:4px 10px;border-radius:12px;background:#2a2d31}
.rec{background:#b3261e;color:#fff} .ok{background:#1e7b34;color:#fff}
table{border-collapse:collapse;margin-top:10px;font-size:13px} td{padding:2px 10px;border-bottom:1px solid #2a2d31}
#focus{color:#f0b429}
</style></head><body>
<div id="st"></div>
<div id="row">
 <div><div class="lbl">cam3 (D435 between the cars) - stick / WASD move in this picture's frame</div>
   <img src="/mjpeg/cam3" width="800" height="450"></div>
 <div id="side"><div class="lbl">A wrist</div><img src="/mjpeg/a_wrist" width="400" height="300">
   <div class="lbl">B wrist</div><img src="/mjpeg/b_wrist" width="400" height="300"></div>
</div>
<div id="focus">Click this page so it gets the keyboard.</div>
<div id="log" style="font:12px monospace;color:#aaa;margin-top:6px"></div>
<table><tr><td><b>controller (right)</b></td><td><b>keyboard</b></td><td><b>action</b></td></tr>
<tr><td>stick</td><td>W A S D</td><td>move hand in x / y (cam3 picture frame)</td></tr>
<tr><td>R2 trigger</td><td>Down arrow</td><td>move down (analog on the trigger)</td></tr>
<tr><td>circle (hold)</td><td>Up arrow</td><td>move up</td></tr>
<tr><td>grip (hold)</td><td>Space (hold)</td><td>close gripper; release = open</td></tr>
<tr><td>cross (short)</td><td>Enter</td><td>start recording / stop + save (then new scene)</td></tr>
<tr><td>cross (hold 1 s)</td><td>Backspace</td><td>discard recording (then new scene)</td></tr>
<tr><td>stick click (short)</td><td>Tab</td><td>switch arm A / B (right controller only)</td></tr>
<tr><td>stick click (hold 1 s)</td><td>N</td><td>reset scene, new seed (discards a recording)</td></tr>
<tr><td></td><td>Shift (hold)</td><td>slow / precise (x0.3)</td></tr>
<tr><td colspan=3>With both controllers: left drives arm A, right drives arm B.</td></tr></table>
<script>
const keys=new Set(), grab=new Set(KEYLIST);
function send(){fetch('/keys',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({keys:[...keys]})})}
addEventListener('keydown',e=>{if(grab.has(e.code)){e.preventDefault(); if(!keys.has(e.code)){keys.add(e.code);send()}}});
addEventListener('keyup',e=>{if(keys.delete(e.code))send()});
addEventListener('blur',()=>{keys.clear();send();focus.style.display='block'});
addEventListener('focus',()=>{focus.style.display='none'});
setInterval(()=>{focus.style.display=document.hasFocus()?'none':'block'},300);
setInterval(send,250);
async function poll(){try{const s=await (await fetch('/status')).json();
 const p=(t,c)=>`<span class="pill ${c||''}">${t}</span>`;
 st.innerHTML=p('input: '+s.input+(s.hands.length?' ('+s.hands.join('+')+')':''))+p('arm: '+s.active_arm)+
  (s.recording?p('REC '+s.rec_frames+' frames','rec'):p('not recording'))+
  (s.success?p('SUCCESS','ok'):p('ball in box: '+(s.ball_in_box?'yes':'no')+' | lid '+s.lid_deg+'&deg;'))+
  p('seed '+s.seed)+p('saved this session: '+s.n_saved+' | dataset: '+s.total_episodes+' episodes')+p(s.rate_hz+' Hz');
 log.innerHTML=s.log.join('<br>');}catch(e){} setTimeout(poll,200)}
poll();
</script></body></html>"""


def serve(tele, port):
    host_ok = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _guard(self):
            if self.headers.get("Host") not in host_ok:           # no DNS rebinding: local names only
                self.send_error(403)
                return False
            return True

        def do_GET(self):
            if not self._guard():
                return
            if self.path == "/":
                body = PAGE.replace("KEYLIST", json.dumps(sorted(KEYS) + ["ShiftRight"])).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/status":
                body = json.dumps(tele.status, default=lambda o: o.item() if hasattr(o, "item") else str(o)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/mjpeg/"):
                cam = self.path[7:]
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with tele.cond:
                            tele.cond.wait_for(lambda: tele.frame_id != last, timeout=2.0)
                            last, data = tele.frame_id, tele.frames.get(cam)
                        if data:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data)
                                             + data + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            origin = self.headers.get("Origin", "")
            if not self._guard() or self.path != "/keys" or origin not in {f"http://{h}" for h in host_ok}:
                self.send_error(403)
                return
            n = int(self.headers.get("Content-Length", 0))
            try:
                keys = json.loads(self.rfile.read(n)).get("keys", [])
                tele.keyboard.set_keys([k for k in keys if k in KEYS or k == "ShiftRight"])
            except (ValueError, AttributeError):
                self.send_error(400)
                return
            self.send_response(204)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"teleop viewer: http://127.0.0.1:{port}/", flush=True)
    return srv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="keyboard", help="keyboard | sense | replay:<file.jsonl>")
    ap.add_argument("--root", type=pathlib.Path, default=DEFAULT_ROOT, help="dataset folder (appended to)")
    ap.add_argument("--seed", type=int, default=5000, help="first scene seed (scripted demos use 100+)")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--headless", action="store_true", help="no viewer")
    ap.add_argument("--lockstep", action="store_true", help="replay: one input line per tick, no real-time wait")
    ap.add_argument("--replay-hz", type=float, default=CONTROL_HZ, help="real-time replay: input lines per second")
    ap.add_argument("--auto-save", type=float, default=0.0, help="save the episode after success held this many s")
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--sensor-fx", action="store_true")
    args = ap.parse_args()
    if args.lockstep and not args.input.startswith("replay:"):
        ap.error("--lockstep needs --input replay:<file>")
    tele = Teleop(args)

    def on_term(*_):
        raise KeyboardInterrupt                    # kill / SIGTERM: same clean-up as Ctrl+C (discard open recording)
    signal.signal(signal.SIGTERM, on_term)
    if not args.headless:
        serve(tele, args.port)
    try:
        saved = tele.run()
    except KeyboardInterrupt:
        if tele.writer.recording:
            tele.writer.discard()
            print("stopped: open recording discarded")
        saved = tele.saved
    finally:
        if tele.src.primary:
            tele.src.primary.close()
    print(json.dumps({"saved": saved, "dataset": str(args.root), "total_episodes": tele.writer.info["total_episodes"]}))


if __name__ == "__main__":
    main()

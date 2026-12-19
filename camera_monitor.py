"""Mac-only two-camera viewer. No robot or network camera connections."""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import signal
import threading
import time
from urllib.parse import parse_qs, urlsplit

from camera_source import Camera

ROOT = Path(__file__).resolve().parent
SAVED = ROOT / "captures"
ASSETS = {"/": ("index.html", "text/html"), "/monitor.js": ("monitor.js", "text/javascript"),
          "/monitor.css": ("monitor.css", "text/css")}
CAMERAS = {}
CAPTURE_LOCK = threading.Lock()


def snapshot():
    # Keep a reference to each immutable JPEG before touching the disk.
    with CAPTURE_LOCK:
        pair = {name: cam.latest() for name, cam in CAMERAS.items()}
        now = time.monotonic()
        if any(not frame or now - frame[1] > 0.5 for frame in pair.values()):
            return None
        times = [frame[1] for frame in pair.values()]
        stamp = datetime.now().astimezone()
        name = stamp.strftime("%Y%m%d-%H%M%S-%f")
        record = dict(id=name, time=stamp.isoformat(timespec="milliseconds"),
                      skew_ms=round((max(times) - min(times)) * 1000),
                      seq={k: v[0] for k, v in pair.items()})
        folder = SAVED / name
        folder.mkdir(mode=0o700, parents=True)
        for key, frame in pair.items():
            (folder / (key + ".jpg")).write_bytes(frame[2])
        (folder / "pair.json").write_text(json.dumps(record, indent=2))
        return record


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data=b"", mime="application/json", status=200):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def local(self):
        hosts = {"127.0.0.1:8800", "localhost:8800"}
        host = self.headers.get("Host")
        return host in hosts and self.headers.get("Origin", "http://" + host) == "http://" + host

    def do_GET(self):
        if not self.local():
            return self.reply(status=403)
        url = urlsplit(self.path)
        path = url.path
        if path == "/favicon.ico":
            return self.reply(status=204)
        if path in ASSETS:
            file, mime = ASSETS[path]
            return self.reply((ROOT / "monitor" / file).read_bytes(), mime + "; charset=utf-8")
        if path == "/api/status":
            return self.reply({k: v.status() for k, v in CAMERAS.items()})
        if path == "/api/captures":
            files = sorted(SAVED.glob("????????-??????-??????/pair.json"), reverse=True)
            with CAPTURE_LOCK:
                return self.reply([json.loads(p.read_text()) for p in files[:12]])
        image = re.fullmatch(r"/captures/(\d{8}-\d{6}-\d{6})/(wrist|iphone)\.jpg", path)
        if image:
            file = SAVED / image[1] / (image[2] + ".jpg")
            if file.is_file():
                return self.reply(file.read_bytes(), "image/jpeg")
        stream = re.fullmatch(r"/frame/(wrist|iphone)\.jpg", path)
        if stream:
            after = parse_qs(url.query).get("after", [""])[0]
            camera = CAMERAS[stream[1]]
            deadline = time.monotonic() + 0.6
            while True:
                frame = camera.latest()
                now = time.monotonic()
                if frame and now - frame[1] < 2 and str(frame[0]) != after:
                    # Send exactly one complete frame. Slow clients skip old frames.
                    self.send_response(200)
                    self.send_header("X-Sequence", str(frame[0]))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(frame[2])))
                    self.end_headers()
                    try:
                        self.wfile.write(frame[2])
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                if now >= deadline:
                    return self.reply(status=204 if after else 503)
                time.sleep(0.01)
        return self.reply(status=404)

    def do_POST(self):
        if not self.local() or self.headers.get("X-Monitor") != "1":
            return self.reply(status=403)
        if self.path == "/api/capture":
            try:
                result = snapshot()
            except OSError:
                return self.reply({"error": "저장 폴더와 남은 공간을 확인하세요."}, status=500)
            if not result:
                return self.reply({"error": "두 카메라에 모두 최신 영상이 필요합니다."}, status=409)
            return self.reply(result)
        match = re.fullmatch(r"/api/(wrist|iphone)/(restart|stop)", self.path)
        if match:
            camera = CAMERAS[match[1]]
            if match[2] == "stop":
                camera.stop()
            else:
                camera.restart()
            return self.reply(camera.status())
        return self.reply(status=404)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrist", default="USB 2.0 Camera")
    parser.add_argument("--iphone", default="iPhone (4) Camera")
    args = parser.parse_args()
    if args.wrist == args.iphone:
        parser.error("Select two different cameras.")
    CAMERAS.update(wrist=Camera("wrist", args.wrist, "1280x720"),
                   iphone=Camera("iphone", args.iphone, "1920x1440"))
    with ThreadingHTTPServer(("127.0.0.1", 8800), Handler) as server:
        def shutdown(*_):
            threading.Thread(target=server.shutdown, daemon=True).start()
        signal.signal(signal.SIGTERM, shutdown)
        signal.signal(signal.SIGINT, shutdown)
        try:
            for camera in CAMERAS.values():
                camera.start()
            print("http://127.0.0.1:8800/", flush=True)
            server.serve_forever()
        finally:
            for camera in CAMERAS.values():
                camera.stop()


if __name__ == "__main__":
    main()

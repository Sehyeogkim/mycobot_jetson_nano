"""One independent, video-only AVFoundation capture for the local viewer."""

import os
import select
import subprocess
import threading
import time
from collections import deque


class Camera:
    def __init__(self, key, device, size):
        self.key, self.device, self.size = key, device, size
        self._control = threading.RLock()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._frame = None
        self._seq = 0
        self._times = deque(maxlen=31)
        self._running = False
        self._error = ""

    def start(self):
        with self._control:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            with self._lock:
                self._running, self._error = True, ""
                self._frame = None
                self._times.clear()
            self._thread = threading.Thread(target=self._run, name=self.key, daemon=True)
            self._thread.start()

    def stop(self):
        with self._control:
            self._stop.set()
            if self._thread:
                self._thread.join()
                self._thread = None

    def restart(self):
        with self._control:
            self.stop()
            self.start()

    def latest(self):
        """Return an immutable (sequence, monotonic receipt time, JPEG) or None."""
        with self._lock:
            return self._frame

    def status(self):
        with self._lock:
            age = time.monotonic() - self._frame[1] if self._frame else None
            state = "starting" if self._running else "offline"
            if age is not None:
                state = "live" if age <= 2 else "stalled"
            fps = 0.0
            if state == "live" and len(self._times) > 1:
                span = self._times[-1] - self._times[0]
                if span > 0:
                    fps = round((len(self._times) - 1) / span, 1)
            return dict(state=state, fps=fps, age_ms=round(age * 1000) if age is not None else None,
                        seq=self._seq, device=self.device, error=self._error)

    def _run(self):
        # USB re-enumeration may take much longer than a couple of retries.
        # Only keep looking for the wrist camera while the user has it enabled.
        failures = 0
        while not self._stop.is_set():
            before = self._seq
            error = self._capture()
            failures = 1 if self._seq > before else failures + 1
            with self._lock:
                self._frame = None
                self._times.clear()
                self._error = error
            if self.key != "wrist" and failures >= 3:
                break
            if self._stop.wait(min(10, 2 * failures)):
                break
        with self._lock:
            self._running = False
            if self._stop.is_set():
                self._error = ""

    def _capture(self):
        cmd = [
            "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error",
            "-f", "avfoundation", "-framerate", "30", "-video_size", self.size,
            "-pixel_format", "nv12", "-i", self.device + ":none", "-an",
            "-vf", "fps=15", "-c:v", "mjpeg", "-threads:v", "2", "-q:v", "3",
            "-f", "image2pipe", "pipe:1",
        ]
        error = ""
        try:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  stdin=subprocess.DEVNULL, bufsize=0) as proc:
                try:
                    self._read(proc)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            proc.kill()
        except OSError as exc:
            error = str(exc)
        return error or "카메라 연결이 종료됐습니다."

    def _read(self, proc):
        # Poll both pipes so a camera waiting on macOS permissions can still be stopped.
        pipes = [proc.stdout, proc.stderr]
        buf, errors = bytearray(), b""
        previous = None
        deadline = time.monotonic() + 15
        while not self._stop.is_set() and proc.stdout in pipes:
            ready, _, _ = select.select(pipes, [], [], 0.2)
            for pipe in ready:
                chunk = os.read(pipe.fileno(), 128 * 1024)
                if not chunk:
                    pipes.remove(pipe)
                    continue
                if pipe is proc.stderr:
                    errors = (errors + chunk)[-512:]
                    continue

                # The image2pipe stream may split a JPEG marker across two reads.
                cursor = max(0, len(buf) - 1)
                buf.extend(chunk)
                while True:
                    end = buf.find(b"\xff\xd9", cursor)
                    if end < 0:
                        break
                    frame = bytes(buf[:end + 2])
                    del buf[:end + 2]
                    cursor = 0
                    if not frame.startswith(b"\xff\xd8"):
                        continue
                    # Continuity Camera may keep sending the same paused image.
                    # Only fresh image content can advance the timestamp and sequence.
                    if frame == previous:
                        continue
                    previous = frame
                    now = time.monotonic()
                    deadline = now + 8
                    with self._lock:
                        self._times.append(now)
                        self._error = ""
                        self._seq += 1
                        self._frame = self._seq, now, frame
                if len(buf) > 16 * 1024 * 1024:
                    raise OSError("JPEG 프레임 형식 오류")
            if time.monotonic() > deadline:
                raise TimeoutError("영상 수신 시간 초과. 카메라 연결과 접근 권한을 확인하세요.")
        if errors:
            raise OSError(errors.decode("utf-8", "replace").strip())

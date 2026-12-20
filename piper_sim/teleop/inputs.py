"""Teleop input: raw controller / keyboard states -> per-arm Cartesian velocity + gripper, and discrete events.

Raw state of one hand (same keys as sense-gc.m prints, 60 Hz):
    {"x": -1..1 stick right+, "y": -1..1 stick up+, "r2": 0..1 trigger, "cross": bool, "circle": bool,
     "r1": bool grip, "r3": bool stick click, "opt": bool options button (sense_pair only; optional)}
A frame is {"R": hand | None, "L": hand | None}. Sources:
    SenseSource      runs controller/sense_pair (both PS VR2 Sense controllers via macOS GameController)
    ReplaySource     a JSON-lines file of frames (or bare right-hand lines as sense-gc.m prints) for tests
    KeyboardSource   key states posted by the teleop web page, turned into a right-hand frame

Controls (right controller only -> it drives the "active" arm; with both controllers L drives A and R drives B):
    stick            move the hand in x/y, in cam3's picture frame (stick up = away from the camera)
    R2 trigger       move down, speed proportional to the pull
    circle (hold)    move up
    grip             press: close the driven arm's gripper; release: open it (switching arms changes no gripper)
    cross            short press: start recording / stop and save;  hold >= LONG_S: discard the recording
    stick click      short press: next arm mode (A -> B [-> A+B] -> A, right-only);  hold >= LONG_S: reset (new seed)
    options          turn the driven arm's wrist 90 deg (tasks with a wrist toggle, e.g. bag_pack)
"""
import json
import pathlib
import subprocess
import threading
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SENSE_BIN = HERE / "controller" / "sense_pair"

DEADZONE = 0.12        # stick magnitude below this = 0 (Sense sticks rest within ~0.05; margin GUESS)
TRIGGER_DEAD = 0.08
EXPO = 1.6             # response curve: small stick moves are fine, full stick is fast
V_XY = 0.12            # m/s at full stick. Scripted policy moves at 0.20; slower is easier to aim. GUESS
V_Z = 0.10             # m/s at full trigger / circle
LONG_S = 1.0           # long-press threshold, s
# cam3 looks along world -y with +z up, so picture right = world -x and picture up (away) = world -y.
STICK_TO_WORLD = np.array([[-1.0, 0.0], [0.0, -1.0]])   # [vx, vy] = M @ [stick x, stick y]

EMPTY = {"x": 0.0, "y": 0.0, "r2": 0.0, "cross": False, "circle": False, "r1": False, "r3": False, "opt": False}


def shape(v, dead, expo):
    """Deadzone + expo on a -1..1 (or 0..1) value; continuous at the deadzone edge."""
    a = abs(v)
    if a < dead:
        return 0.0
    return float(np.sign(v) * ((a - dead) / (1 - dead)) ** expo)


class Button:
    """Short press (fires on release, held < LONG_S) vs long press (fires once when LONG_S is reached)."""

    def __init__(self):
        self.down_at = None
        self.long_fired = False

    def update(self, pressed, now):
        ev = None
        if pressed and self.down_at is None:
            self.down_at, self.long_fired = now, False
        elif pressed and not self.long_fired and now - self.down_at >= LONG_S:
            self.long_fired, ev = True, "long"
        elif not pressed and self.down_at is not None:
            if not self.long_fired:
                ev = "short"
            self.down_at = None
        return ev


class Mapper:
    """Frames -> commands. Call update(frame, now) once per control tick.

    Arm modes (right controller only): the stick click cycles through `modes`, e.g. ("a", "b") or ("a", "b", "ab");
    "ab" drives both arms with the same command (a two-handed motion such as folding a flap, with one controller).
    With both controllers, L drives A and R drives B and there is nothing to switch.
    Gripper: each arm keeps its own state. Pressing grip closes the arms being driven, releasing it opens them, but
    only on a change of the button: switching arms never opens or closes a gripper by itself."""

    def __init__(self, slow=False, modes=("a", "b")):
        self.modes = tuple(modes)
        self.active = self.modes[0]
        self.buttons = {(h, k): Button() for h in "RL" for k in ("cross", "r3", "opt")}
        self.slow = slow
        self.clear()

    def clear(self):
        """New scene: all grippers open (Session.reset opens them), button edges re-armed."""
        self.grip = {"a": False, "b": False}
        self.prev_r1 = {"R": False, "L": False}

    def driven(self, frame=None):
        """Arms the controller(s) currently drive."""
        if frame is not None and frame.get("R") is not None and frame.get("L") is not None:
            return ["a", "b"]
        return list(self.active)

    def update(self, frame, now):
        """Returns (cmd, events): cmd = {arm: (v_xyz m/s, grip_closed bool)}, events = list of strings:
        'record', 'discard', 'reset', 'switch', 'wrist:<arms>' (turn the wrist of those arms)."""
        R, L = frame.get("R"), frame.get("L")
        events = list(frame.get("events", []))           # already-decoded one-shot events (keyboard)
        both = R is not None and L is not None
        events = [f"wrist:{''.join(self.active)}" if e == "wrist" else e for e in events]
        cmd = {}
        for h, st in (("R", R), ("L", L)):
            present = st is not None
            st = {**EMPTY, **(st or {})}
            arms = [("b" if h == "R" else "a")] if both else list(self.active)
            for k in ("cross", "r3", "opt"):
                ev = self.buttons[(h, k)].update(bool(st[k]), now)
                if ev:
                    events.append({("cross", "short"): "record", ("cross", "long"): "discard",
                                   ("r3", "short"): "switch", ("r3", "long"): "reset",
                                   ("opt", "short"): f"wrist:{''.join(arms)}",
                                   ("opt", "long"): f"wrist:{''.join(arms)}"}[(k, ev)])
            if not present:
                continue
            r1 = bool(st["r1"])
            if r1 != self.prev_r1[h]:
                for a in arms:
                    self.grip[a] = r1
                self.prev_r1[h] = r1
            scale = 0.3 if (self.slow or st.get("slow")) else 1.0
            sx, sy = shape(st["x"], DEADZONE, EXPO), shape(st["y"], DEADZONE, EXPO)
            vxy = STICK_TO_WORLD @ np.array([sx, sy]) * V_XY
            vz = (-shape(st["r2"], TRIGGER_DEAD, 1.0) + (1.0 if st["circle"] else 0.0)) * V_Z
            for a in arms:
                cmd[a] = (np.array([vxy[0], vxy[1], vz]) * scale, self.grip[a])
        if "switch" in events:
            if both:
                events.remove("switch")      # each hand has its own arm; nothing to switch
            else:
                self.active = self.modes[(self.modes.index(self.active) + 1) % len(self.modes)]
        return cmd, events


# ---------------------------------------------------------------- sources: .latest() -> frame (non-blocking)
class SenseSource:
    """Reads controller/sense_pair's stdout in a thread. Build the binary first (see README)."""
    name = "PS VR2 Sense"

    def __init__(self, binary=SENSE_BIN):
        if not pathlib.Path(binary).exists():
            raise FileNotFoundError(f"{binary} not built: clang -fobjc-arc -framework Foundation "
                                    f"-framework GameController {HERE}/controller/sense_pair.m -o {binary}")
        self.frame = {"R": None, "L": None}
        self.proc = subprocess.Popen([str(binary)], stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.frame = json.loads(line)
            except json.JSONDecodeError:
                pass

    def latest(self):
        return self.frame

    def close(self):
        self.proc.terminate()


class ReplaySource:
    """Frames from a JSON-lines file. Each line is a frame {"R":..., "L":...} or a bare right-hand state.
    lockstep=True: one line per control tick (deterministic, for tests); else lines are played at `hz` wall time
    (20 = one line per tick, as make_fake_stream.py writes them; a recorded sense_pair stream is 60)."""
    name = "replay"

    def __init__(self, path, lockstep=True, hz=20):
        self.lines = [json.loads(s) for s in pathlib.Path(path).read_text().splitlines() if s.strip()]
        self.lockstep, self.hz, self.i, self.t0 = lockstep, hz, 0, time.monotonic()

    def _frame(self, raw):
        return raw if ("R" in raw or "L" in raw) else {"R": raw, "L": None}

    @property
    def finished(self):
        return self.i >= len(self.lines)

    def latest(self):
        if self.lockstep:
            raw = self.lines[min(self.i, len(self.lines) - 1)] if self.lines else {}
            self.i += 1
        else:
            self.i = int((time.monotonic() - self.t0) * self.hz)
            raw = self.lines[min(self.i, len(self.lines) - 1)]
        return self._frame(raw) if self.i <= len(self.lines) else {"R": dict(EMPTY), "L": None}

    def close(self):
        pass


# Keyboard (from the web page): key -> what it does. Same actions as the controller.
KEYS = {
    "KeyW": "stick up (away from cam3)", "KeyS": "stick down", "KeyA": "stick left", "KeyD": "stick right",
    "ArrowUp": "up (= circle)", "ArrowDown": "down (= R2)", "Space": "close gripper while held (= grip)",
    "Enter": "record start / stop+save (= cross short)", "Backspace": "discard recording (= cross long)",
    "Tab": "next arm mode (= stick click short)", "KeyN": "reset scene, new seed (= stick click long)",
    "KeyR": "turn the wrist 90 deg (= options)",
    "ShiftLeft": "slow / precise (x0.3)",
}


class KeyboardSource:
    """Held keys (set by the web page) -> a right-hand frame. One-shot keys (Enter, Backspace, Tab, KeyN) become
    events in the frame ("events": [...]) that the Mapper passes on as they are, so no long-press timing is needed."""
    name = "keyboard"
    ONE_SHOT = {"Enter": "record", "Backspace": "discard", "Tab": "switch", "KeyN": "reset", "KeyR": "wrist"}

    def __init__(self):
        self.down = set()
        self.events = []
        self.lock = threading.Lock()

    def set_keys(self, keys):
        with self.lock:
            for k in set(keys) - self.down:
                if k in self.ONE_SHOT:
                    self.events.append(self.ONE_SHOT[k])
            self.down = set(keys)

    def latest(self):
        with self.lock:
            d = self.down
            st = dict(EMPTY)
            st["x"] = (1.0 if "KeyD" in d else 0.0) - (1.0 if "KeyA" in d else 0.0)
            st["y"] = (1.0 if "KeyW" in d else 0.0) - (1.0 if "KeyS" in d else 0.0)
            st["r2"] = 1.0 if "ArrowDown" in d else 0.0
            st["circle"] = "ArrowUp" in d
            st["r1"] = "Space" in d
            st["slow"] = "ShiftLeft" in d or "ShiftRight" in d
            ev, self.events = self.events, []
            return {"R": st, "L": None, "events": ev}

    def close(self):
        pass

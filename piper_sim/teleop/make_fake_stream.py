"""Make a fake controller stream for hardware-free tests: a "virtual operator" plays the right Sense controller.

    .venv/bin/python piper_sim/teleop/make_fake_stream.py --seed 5000 --out piper_sim/teleop/fake_streams/three_episodes.jsonl

It runs the same Session + Mapper as teleop.py in lockstep (one line per 20 Hz tick, no recording) and, from
privileged state, decides raw controller values (stick, trigger, buttons) that steer the hand through the scripted
policy's waypoints (tasks/box_ball.py BoxBallPolicy). The output is what sense_pair would print, so replaying it with
    teleop.py --input replay:<file> --lockstep --headless --seed <same seed>
reproduces the same run through the whole input -> mapping -> IK -> recording path.

Script of the stream (seeds count up from --seed like teleop.py does):
    stick click held 1 s                 reset -> seed+1
    cross, do the task, cross            episode 1 saved            -> seed+2
    cross, move a little, hold cross     recording discarded        -> seed+3
    cross, do the task, cross            episode 2 saved            -> seed+4
    cross, do the task, cross            episode 3 saved            -> seed+5
"""
import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inputs  # noqa: E402
from inputs import EMPTY, Mapper  # noqa: E402
from session import CONTROL_HZ, READY_TCP, Session  # noqa: E402
from box_ball import BoxBallPolicy  # noqa: E402
from policy import GRIP_CLOSED  # noqa: E402

DT = 1.0 / CONTROL_HZ
TOL = 0.004            # m: waypoint reached
GAIN = 4.0             # 1/s: commanded speed = GAIN * distance, capped by the stick's full speed


def unshape(u, dead, expo):
    """Raw axis value that Mapper's shape() turns into u (inverse of deadzone + expo)."""
    a = min(abs(u), 1.0)
    return 0.0 if a == 0 else float(np.sign(u) * (dead + (1 - dead) * a ** (1 / expo)))


class Operator:
    def __init__(self, seed):
        self.sess = Session(seed=seed)
        self.mapper = Mapper()
        self.seed = seed
        self.lines = []
        self.ticks = 0

    # ---- emit one tick with these raw right-hand values and run it through the real Mapper + Session
    def emit(self, **st):
        raw = {**EMPTY, **st}
        line = {"R": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in raw.items()}, "L": None}
        self.lines.append(json.dumps(line))
        cmd, events = self.mapper.update(line, self.ticks * DT)
        for ev in events:                     # mirror teleop.py's scene changes
            if ev in ("reset", "discard") or (ev == "record" and getattr(self, "_rec", False)):
                self.seed += 1
                self.sess.reset(self.seed)
            if ev == "record":
                self._rec = not getattr(self, "_rec", False)
            if ev == "discard":
                self._rec = False
        self.sess.tick(self.sess.teleop_action(cmd))
        self.ticks += 1

    def idle(self, s, **st):
        for _ in range(int(round(s / DT))):
            self.emit(**st)

    def press(self, button, hold_s=0.0):
        for _ in range(max(1, int(round(hold_s / DT)))):
            self.emit(**{button: True})
        self.emit()                                                    # release

    def drive(self, arm, goal, grip, timeout=12.0):
        """Steer `arm` (must be the active one) to goal with stick (x/y) + trigger / circle (z)."""
        goal = np.asarray(goal, float)
        for _ in range(int(timeout / DT)):
            cur = self.sess.arms[arm].cur
            err = goal - cur
            if np.linalg.norm(err) < TOL:
                return True
            vxy = err[:2] * GAIN
            n = np.linalg.norm(vxy)
            if n > inputs.V_XY:
                vxy *= inputs.V_XY / n
            stick = np.linalg.solve(inputs.STICK_TO_WORLD, vxy / inputs.V_XY)     # shaped stick values
            vz = np.clip(err[2] * GAIN, -inputs.V_Z, inputs.V_Z)
            st = dict(x=unshape(stick[0], inputs.DEADZONE, inputs.EXPO),
                      y=unshape(stick[1], inputs.DEADZONE, inputs.EXPO), r1=grip)
            if vz < -0.002:
                st["r2"] = unshape(-vz / inputs.V_Z, inputs.TRIGGER_DEAD, 1.0)
            elif err[2] > TOL / 2:
                st["circle"] = True                                     # circle is on/off: full speed up
                if err[2] < inputs.V_Z * DT:                            # would overshoot this tick: pulse
                    st["circle"] = self.ticks % 2 == 0
            self.emit(**st)
        return False

    def run_plan(self, arm, plan, grip):
        """Follow the moves / grips of a BoxBallPolicy plan. Returns the final grip state."""
        for step in plan:
            kind, goal = step[0], step[1]
            if kind == "move":
                if not self.drive(arm, goal, grip):
                    print(f"  warn: {arm} did not reach {np.round(goal, 3)}")
            elif kind == "grip":
                grip = goal == GRIP_CLOSED
                self.idle(0.6, r1=grip)
            elif kind == "wait":
                self.idle(goal, r1=grip)
        return grip

    def episode(self):
        sess = self.sess
        pol = BoxBallPolicy(sess.task)
        obs = sess.env.obs()
        # A (active by default): pick and drop. Skip the plan's final "home"; just lift clear.
        plan_a = [s for s in pol._plan_a(obs) if s[0] != "home"]
        grip = self.run_plan("a", plan_a, False)
        ready = [sess.base_xy["a"][0], READY_TCP[0], READY_TCP[1]]
        self.drive("a", [sess.arms["a"].cur[0], sess.arms["a"].cur[1], READY_TCP[1]], grip)   # up
        self.drive("a", ready, grip)                                    # back to its own side, out of B's way
        self.press("r3")                                                # switch to arm B
        plan_b = [s for s in pol._plan_b(sess.env.obs()) if s[0] not in ("home",)]
        # From READY (hand 1 cm below the car tops) go sideways along the cars' front edge first, then in between
        # the cars: a straight line would cut through the front corner of B's car.
        first = next(s for s in plan_b if s[0] == "move")[1]
        self.drive("b", [first[0], sess.arms["b"].cur[1], sess.arms["b"].cur[2]], False)
        self.run_plan("b", plan_b, False)
        self.press("r3")                                                # back to A for the next episode
        self.idle(1.0)
        ok, info = sess.success()
        return ok, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "fake_streams" / "three_episodes.jsonl")
    a = ap.parse_args()
    op = Operator(a.seed)
    op.idle(0.5)
    op.press("r3", hold_s=1.1)                       # long stick click: reset scene
    op.idle(0.5)
    results = []
    for k in range(4):
        op.press("cross")                            # start recording
        if k == 1:
            op.drive("a", op.sess.arms["a"].cur + [0.03, -0.03, -0.05], False)
            op.press("cross", hold_s=1.1)            # long cross: discard
            op.idle(0.5)
            results.append(("discarded", None))
            continue
        seed = op.seed
        ok, info = op.episode()
        op.press("cross")                            # stop + save
        op.idle(0.5)
        results.append((seed, ok))
        print(f"episode on seed {seed}: success={ok} lid={info['lid_deg']} ball_in_box={info['ball_in_box']}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(op.lines) + "\n")
    print(f"wrote {a.out}: {len(op.lines)} ticks ({len(op.lines) * DT:.0f} s at {CONTROL_HZ} Hz), {results}")


if __name__ == "__main__":
    main()

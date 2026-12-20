"""Make a fake controller stream for hardware-free tests: a "virtual operator" plays the right Sense controller.

    .venv/bin/python piper_sim/teleop/make_fake_stream.py --seed 5000            # box_ball -> fake_streams/three_episodes.jsonl
    .venv/bin/python piper_sim/teleop/make_fake_stream.py --task bag_pack --seed 6000   # -> fake_streams/bag_pack.jsonl

It runs the same Session + Mapper as teleop.py in lockstep (one line per 20 Hz tick, no recording) and, from
privileged state, decides raw controller values (stick, trigger, buttons) that steer the hand through the scripted
policy's waypoints (tasks/box_ball.py BoxBallPolicy, tasks/bag_pack.py BagPackPolicy). The output is what sense_pair
would print, so replaying it with
    teleop.py [--task bag_pack] --input replay:<file> --lockstep --headless --seed <same seed>
reproduces the same run through the whole input -> mapping -> IK -> assists -> recording path.

bag_pack stream: stick click held 1 s (reset), then 2 episodes, each one-handed with arm switching (A -> B -> A+B):
A lifts the lip; B carries the item in; A lets go; A pinches its flap corner; B turns its wrist (options) and pinches
the other; A+B fold the flap together, press it until the glue fires, let go.

box_ball script of the stream (seeds count up from --seed like teleop.py does):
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
from session import CONTROL_HZ, Session  # noqa: E402
from policy import GRIP_CLOSED  # noqa: E402

DT = 1.0 / CONTROL_HZ
TOL = 0.004            # m: waypoint reached
GAIN = 4.0             # 1/s: commanded speed = GAIN * distance, capped by the stick's full speed


def unshape(u, dead, expo):
    """Raw axis value that Mapper's shape() turns into u (inverse of deadzone + expo)."""
    a = min(abs(u), 1.0)
    return 0.0 if a == 0 else float(np.sign(u) * (dead + (1 - dead) * a ** (1 / expo)))


class Operator:
    def __init__(self, seed, task="box_ball"):
        self.sess = Session(task, seed=seed)
        self.mapper = Mapper(modes=self.sess.profile.modes)
        # bag_pack: the film grasp assist only catches film within a few mm of the pads, so get the hand there like a
        # person pushing down until it grips (box_ball keeps the 4 mm of its committed stream)
        self.tol = 0.0015 if task == "bag_pack" else TOL
        self.seed = seed
        self.lines = []
        self.ticks = 0

    # ---- emit one tick with these raw right-hand values and run it through the real Mapper + Session
    def emit(self, **st):
        if "r1" not in st:          # a person keeps the grip button as it is while doing other things
            st["r1"] = self.mapper.prev_r1["R"]
        raw = {**EMPTY, **st}
        line = {"R": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in raw.items()}, "L": None}
        self.lines.append(json.dumps(line))
        cmd, events = self.mapper.update(line, self.ticks * DT)
        for ev in events:                     # mirror teleop.py's scene changes
            if ev in ("reset", "discard") or (ev == "record" and getattr(self, "_rec", False)):
                self.seed += 1
                self.sess.reset(self.seed)
                self.mapper.clear()
            if ev.startswith("wrist:"):
                self.sess.toggle_wrist(list(ev[6:]))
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

    def set_grip(self, closed, settle=0.6):
        """Close / open the driven arm(s): the grip button acts on a change, so click it if it is already there."""
        arms = self.mapper.driven()
        if any(self.mapper.grip[a] != closed for a in arms) and self.mapper.prev_r1["R"] == closed:
            self.emit(r1=not closed)
        self.idle(settle, r1=closed)

    def drive(self, arm, goal, grip, timeout=12.0, speed=None):
        """Steer the active arm(s) (`arm` must be the active mode: "a", "b" or "ab"; for "ab" the goal is for the
        mean of the two hands) with stick (x/y) + trigger / circle (z), at most `speed` m/s in x/y."""
        assert arm == self.mapper.active, (arm, self.mapper.active)
        goal = np.asarray(goal, float)
        vmax = min(inputs.V_XY, speed or inputs.V_XY)
        for _ in range(int(timeout / DT)):
            cur = np.mean([self.sess.arms[a].cur for a in arm], axis=0)
            err = goal - cur
            if np.linalg.norm(err) < self.tol:
                return True
            vxy = err[:2] * GAIN
            n = np.linalg.norm(vxy)
            if n > vmax:
                vxy *= vmax / n
            stick = np.linalg.solve(inputs.STICK_TO_WORLD, vxy / inputs.V_XY)     # shaped stick values
            vz = np.clip(err[2] * GAIN, -inputs.V_Z, inputs.V_Z)
            st = dict(x=unshape(stick[0], inputs.DEADZONE, inputs.EXPO),
                      y=unshape(stick[1], inputs.DEADZONE, inputs.EXPO))
            if vz < -0.002:
                st["r2"] = unshape(-vz / inputs.V_Z, inputs.TRIGGER_DEAD, 1.0)
            elif err[2] > self.tol / 2:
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
                if not self.drive(arm, goal, grip, speed=step[3] if len(step) > 3 else None):
                    print(f"  warn: {arm} did not reach {np.round(goal, 3)}")
            elif kind == "grip":
                grip = goal == GRIP_CLOSED
                self.set_grip(grip)
            elif kind == "wait":
                self.idle(goal)
        return grip

    LANE_DETOUR = 0.04     # m, bag_pack: see episode_bag
    # The script pinches the flap 7.3 cm from the bag centre; A's wrist then presses into A's own car (the script
    # drags through it). Under teleop the hand stops there, so pinch FLAP_IN closer to the centre, as a person would.
    FLAP_IN = 0.02

    def switch_to(self, mode):
        while self.mapper.active != mode:
            self.press("r3")

    def episode(self):
        return self.episode_bag() if self.sess.profile.name == "bag_pack" else self.episode_box()

    def episode_bag(self):
        """One bag_pack episode, one-handed, following BagPackPolicy's plans (privileged positions)."""
        sess = self.sess
        pol = sess.profile.scripted_policy(sess.task)
        pol.arms = sess.arms                     # its plans read the arms' current targets

        def upto(plan, label):                   # the plan's steps before the step with this label
            return plan[:next(i for i, st in enumerate(plan) if len(st) > 2 and st[2] == label)]

        def after(plan, label):
            return plan[next(i for i, st in enumerate(plan) if len(st) > 2 and st[2] == label) + 1:]

        obs = sess.env.obs()
        lip = pol._lip_plan(obs)
        grip = self.run_plan("a", upto(lip, "mouth_open"), False)                # A: pinch the lip, lift it
        self.switch_to("b")
        gb = self.run_plan("b", upto(pol._item_plan(sess.env.obs()), "wait mouth_open"), False)   # B: pick item
        ins = upto(pol._insert_plan(sess.env.obs()), "item_in")
        # The script's straight path to the insert lane runs B's wrist into A's (it drags through; under teleop the
        # lead guard stops the hand, as a person would stop). Go round: travel toward the cars LANE_DETOUR further out
        # on B's side, and come in to the lane only once past the mouth.
        lane, out = np.asarray(ins[0][1]), np.asarray(ins[1][1])
        ins = [("move", lane + [self.LANE_DETOUR, 0, 0], "B: to lane, wide"),
               ("move", out + [self.LANE_DETOUR, 0, 0], "B: out past the mouth, wide")] + ins[1:]
        gb = self.run_plan("b", ins, gb)                                         # B: item in
        self.switch_to("a")
        grip = self.run_plan("a", upto(after(lip, "wait item_in"), "a_clear"), grip)              # A: let go, up
        def inward(plan, arm):                   # pinch FLAP_IN closer to the bag centre: see FLAP_IN
            dx = self.FLAP_IN if arm == "a" else -self.FLAP_IN
            return [(st[0], np.asarray(st[1]) + [dx, 0, 0], *st[2:]) if st[0] == "move" else st for st in plan]

        flap_a = inward(pol._flap_plan(sess.env.obs(), "a"), "a")
        grip = self.run_plan("a", upto(flap_a, "flap_a"), grip)                  # A: pinch its flap corner
        self.switch_to("b")
        self.press("opt")                                                        # B: turn the wrist (fingers along y)
        self.idle(1.3)
        flap_b = inward(pol._flap_plan(sess.env.obs(), "b"), "b")
        gb = self.run_plan("b", upto(flap_b, "flap_b"), gb)                      # B: pinch the other corner
        self.switch_to("ab")
        fold_a = [st for st in upto(after(flap_a, "wait flap_a+flap_b"), "pressed_a") if st[0] == "move"]
        fold_b = [st for st in upto(after(flap_b, "wait flap_a+flap_b"), "pressed_b") if st[0] == "move"]
        for sa, sb in zip(fold_a, fold_b):                                       # fold together, then press
            goal = (np.asarray(sa[1]) + np.asarray(sb[1])) / 2
            if not self.drive("ab", goal, True, speed=sa[3] if len(sa) > 3 else None):
                print(f"  warn: ab did not reach {np.round(goal, 3)}")
        for _ in range(int(3.0 / DT)):                                           # hold the press until it sticks
            if sess.env.glued:
                break
            self.emit()
        self.idle(0.3)
        self.set_grip(False)                                                     # let go (both)
        self.drive("ab", np.mean([sess.arms[a].cur for a in "ab"], axis=0) + [0, 0, 0.08], False)
        self.switch_to("a")
        self.idle(1.2)
        return sess.success()

    def episode_box(self):
        sess = self.sess
        READY_TCP = sess.profile.ready_tcp
        pol = sess.profile.scripted_policy(sess.task)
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
    ap.add_argument("--task", default="box_ball", choices=["box_ball", "bag_pack"])
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--episodes", type=int, default=2, help="bag_pack: episodes to record")
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()
    a.out = a.out or HERE / "fake_streams" / ("three_episodes.jsonl" if a.task == "box_ball" else "bag_pack.jsonl")
    op = Operator(a.seed, a.task)
    op.idle(0.5)
    op.press("r3", hold_s=1.1)                       # long stick click: reset scene
    op.idle(0.5)
    results = []
    plan = range(4) if a.task == "box_ball" else [0] + list(range(2, a.episodes + 1))
    for k in plan:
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
        print(f"episode on seed {seed}: success={ok} {op.sess.profile.extras(info)} log={op.sess.log}", flush=True)
        op.sess.log = []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(op.lines) + "\n")
    print(f"wrote {a.out}: {len(op.lines)} ticks ({len(op.lines) * DT:.0f} s at {CONTROL_HZ} Hz), {results}")


if __name__ == "__main__":
    main()

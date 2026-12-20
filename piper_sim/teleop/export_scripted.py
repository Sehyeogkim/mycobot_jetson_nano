"""Record a task's scripted policy as LeRobot episodes, in the same dataset format as teleop.py, so scripted and
teleop demos can be mixed (episodes.jsonl "source" says which is which).

    .venv/bin/python piper_sim/teleop/export_scripted.py --episodes 20 --first-seed 100                  # box_ball
    .venv/bin/python piper_sim/teleop/export_scripted.py --task bag_pack --episodes 5 --first-seed 100   # bag_pack

Same Session as teleop: both arms start in the READY pose, same cameras, same 20 Hz tick, same features and the same
per-tick assists (bag_pack: the flap glue fires from the pressed flap, profiles.GluePress, not from the plan's flags).
action.tcp_target is the scripted policy's own Cartesian target. Failed episodes are saved too, with success=false
(use --only-success to drop them). Defaults: box_ball BoxBallPolicy, bag_pack BagPackPolicy (tasks/*.py).
"""
import argparse
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profiles  # noqa: E402
from session import ARMS, CONTROL_HZ, DEFAULT_TASK, Session, open_writer  # noqa: E402


def record(sess, writer, seed, max_s=60.0, only_success=False):
    sess.reset(seed)
    pol = sess.profile.scripted_policy(sess.task)
    pol.reset(sess.m, sess.d)
    writer.start_episode(sess.task_text, extra={"source": "scripted", "seed": seed, "input": type(pol).__name__})
    for _ in range(int(max_s * CONTROL_HZ)):
        action = pol.act(sess.env.obs())
        sess.tick(action, tcp_target=np.concatenate([pol.arms[a].cur for a in ARMS]))
        if pol.finished and sess.d.time > pol.finished_at + 1.0:
            break
    ok, info = sess.success()
    if only_success and not ok:
        writer.discard()
        return None, ok, 0, info
    writer.ep["extra"].update(success=bool(ok), **sess.profile.extras(info))
    n = len(writer.ep["rows"])
    return writer.save(), ok, n, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=DEFAULT_TASK, choices=sorted(profiles.PROFILES))
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--root", type=pathlib.Path, help="dataset folder (default piper_sim/datasets/<task>)")
    ap.add_argument("--only-success", action="store_true")
    a = ap.parse_args()
    prof = profiles.get(a.task)
    writer = open_writer(prof, a.root)
    sess = Session(prof, seed=a.first_seed, writer=writer)
    for seed in range(a.first_seed, a.first_seed + a.episodes):
        t0 = time.monotonic()
        idx, ok, n, info = record(sess, writer, seed, only_success=a.only_success)
        extra = sess.profile.extras(info)
        print(f"seed {seed}: " + (f"episode {idx}, {n} frames, success={ok}" if idx is not None
                                  else f"dropped (success={ok})") + f", {extra}, {time.monotonic() - t0:.0f} s wall"
              + (f", log {sess.log}" if sess.log else ""), flush=True)
        sess.log = []
    print(f"{writer.root}: {writer.info['total_episodes']} episodes, {writer.info['total_frames']} frames")


if __name__ == "__main__":
    main()

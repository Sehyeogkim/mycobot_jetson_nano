"""Record the scripted policy (tasks/box_ball.py BoxBallPolicy) as LeRobot episodes, in the same dataset format as
teleop.py, so scripted and teleop demos can be mixed (episodes.jsonl "source" says which is which).

    .venv/bin/python piper_sim/teleop/export_scripted.py --episodes 20 --first-seed 100     # -> datasets/box_ball

Same Session as teleop: both arms start in the READY pose, same cameras, same 20 Hz tick, same features.
action.tcp_target is the scripted policy's own Cartesian target. Failed episodes are saved too, with success=false
(use --only-success to drop them).
"""
import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from session import ARMS, CONTROL_HZ, DEFAULT_ROOT, TASK_TEXT, Session, open_writer  # noqa: E402
from box_ball import BoxBallPolicy  # noqa: E402


def record(sess, writer, seed, max_s=40.0, only_success=False):
    sess.reset(seed)
    pol = BoxBallPolicy(sess.task)
    pol.reset(sess.m, sess.d)
    writer.start_episode(TASK_TEXT, extra={"source": "scripted", "seed": seed, "input": "BoxBallPolicy"})
    for _ in range(int(max_s * CONTROL_HZ)):
        action = pol.act(sess.env.obs())
        sess.tick(action, tcp_target=np.concatenate([pol.arms[a].cur for a in ARMS]))
        if pol.finished and sess.d.time > pol.finished_at + 1.0:
            break
    ok, info = sess.success()
    if only_success and not ok:
        writer.discard()
        return None, ok
    writer.ep["extra"].update(success=bool(ok), lid_deg=info["lid_deg"])
    n = len(writer.ep["rows"])
    return writer.save(), ok, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--root", type=pathlib.Path, default=DEFAULT_ROOT)
    ap.add_argument("--only-success", action="store_true")
    a = ap.parse_args()
    writer = open_writer(a.root)
    sess = Session(seed=a.first_seed, writer=writer)
    for seed in range(a.first_seed, a.first_seed + a.episodes):
        r = record(sess, writer, seed, only_success=a.only_success)
        print(f"seed {seed}: " + (f"episode {r[0]}, {r[2]} frames, success={r[1]}" if r[0] is not None
                                  else f"dropped (success={r[1]})"))
    print(f"{a.root}: {writer.info['total_episodes']} episodes, {writer.info['total_frames']} frames")


if __name__ == "__main__":
    main()

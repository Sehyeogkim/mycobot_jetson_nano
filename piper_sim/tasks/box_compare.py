"""Compare sheets for the box task, in the same layout as renders/compare_*.jpg (NOR-202).

    .venv/bin/python piper_sim/tasks/box_compare.py      # -> piper_sim/renders/box_ball_compare_{cam3,a_wrist,b_wrist}.jpg

Columns: physics-only look (flat boxes, shared scene lighting) | realistic look | realistic + D435 effects.
Rows: RGB / depth. Seed 100, scripted policy. Each camera is shown at the moment it sees the box best:
cam3 and B's wrist while B pushes the lid, A's wrist while A holds the ball over the box.
Also prints the share of clipped (255) pixels, to check nothing is blown out.
"""
import pathlib
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import box_ball  # noqa: E402
from base import TaskEnv  # noqa: E402
from render_compare import colour  # noqa: E402
from sensor_fx import SensorFX  # noqa: E402
from sim_env import CAMERAS  # noqa: E402

OUT = HERE.parent / "renders"
SEED = 100
# view: (camera, sim time s, height, width, depth colour range m)
VIEWS = {
    "cam3":    ("cam3", 15.6, 360, 640, (0.5, 1.5)),
    "a_wrist": ("a/wrist", 9.1, 360, 480, (0.05, 0.6)),
    "b_wrist": ("b/wrist", 15.6, 360, 480, (0.05, 0.6)),
}


def frames(realistic):
    box_ball.REALISTIC = realistic
    env = TaskEnv(box_ball.BoxBallTask(), seed=SEED)
    env.start()
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    fx = SensorFX(seed=1)
    out = {}
    for view, (cam, t, h, w, _) in sorted(VIEWS.items(), key=lambda kv: kv[1][1]):
        env.step(max(0.0, t - env.d.time))
        r = mujoco.Renderer(env.m, height=h, width=w)
        r.update_scene(env.d, camera=cam, scene_option=opt)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(env.d, camera=cam, scene_option=opt)
        z = r.render().astype(np.float32)
        r.close()
        spec = CAMERAS[cam]
        z[(z < spec["min_depth"]) | (z > spec["max_depth"])] = 0.0
        out[view] = dict(rgb=rgb, depth=z, rgb_fx=fx.rgb(rgb), depth_fx=fx.depth(z, spec["min_depth"],
                                                                                   spec["max_depth"]))
    box_ball.REALISTIC = True
    return out


def main():
    plain, real = frames(False), frames(True)
    for view, (cam, t, h, w, (lo, hi)) in VIEWS.items():
        cols = [(plain[view], ""), (real[view], ""), (real[view], "_fx")]
        titles = ["physics-only look", "realistic", "realistic + D435 effects"]
        sheet = Image.new("RGB", (3 * w + 40, 2 * h + 90), (250, 250, 248))
        dr = ImageDraw.Draw(sheet)
        dr.text((10, 6), f"box_ball, view: {cam}, seed {SEED}, t = {t} s", fill=(0, 0, 0))
        for c, ((f, suf), title) in enumerate(zip(cols, titles)):
            dr.text((10 + c * (w + 10), 24), title, fill=(0, 0, 0))
            sheet.paste(Image.fromarray(f["rgb" + suf]), (10 + c * (w + 10), 40))
            sheet.paste(Image.fromarray(colour(f["depth" + suf], lo, hi)), (10 + c * (w + 10), 50 + h))
            clipped = (f["rgb" + suf].max(-1) >= 250).mean() * 100
            print(f"{view:8s} {title:26s} clipped {clipped:4.1f}%")
        path = OUT / f"box_ball_compare_{view}.jpg"
        sheet.save(path, quality=90)
        print("saved", path)


if __name__ == "__main__":
    main()

"""Before/after render comparison and render timing for the PIPER sim.

    python piper_sim/render_compare.py --tag before   # renders the current scene.xml into renders/compare/before_*
    python piper_sim/render_compare.py --tag after
    python piper_sim/render_compare.py --grid         # stitches renders/compare_<view>.jpg (committed; the
                                                      #   single frames in renders/compare/ are gitignored)

The arms run the scripted policy for SETTLE_S seconds first (same every run: physics is deterministic), so the
wrist cameras look at the floor near the can. For each view it saves RGB and depth, without and with the D435
sensor effects (sensor_fx.py), and times rendering at the policy cameras' own sizes.
"""
import argparse
import json
import pathlib
import sys
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from sensor_fx import SensorFX  # noqa: E402
from sim_env import CAMERAS, SimEnv  # noqa: E402

OUT = HERE / "renders" / "compare"
SETTLE_S = 2.5
# view: (height, width, depth colour range near..far in m)
VIEWS = {
    "cam3":     (360, 640, (0.5, 1.5)),
    "a_wrist":  (360, 480, (0.05, 1.0)),
    "overview": (600, 960, (1.5, 4.0)),
    "top":      (540, 640, (2.5, 3.05)),
}
_STOPS = np.array([[180, 20, 30], [250, 160, 40], [240, 240, 90], [90, 200, 150], [40, 110, 200], [30, 30, 110]], float)
LUT = np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(_STOPS)), _STOPS[:, k])
                for k in range(3)], 1).astype(np.uint8)


def colour(depth, lo, hi):
    img = LUT[np.clip((depth - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)]
    img[depth <= 0] = 0
    return img


def cam_name(view):
    return view.replace("_", "/")


def render_views(tag):
    OUT.mkdir(parents=True, exist_ok=True)
    env = SimEnv()
    env.start("scripted")
    env.step(SETTLE_S)
    m, d = env.m, env.d
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    fx = SensorFX(seed=1)
    for view, (h, w, (lo, hi)) in VIEWS.items():
        cam = cam_name(view)
        spec = CAMERAS.get(cam, dict(min_depth=0.0, max_depth=10.0))
        r = mujoco.Renderer(m, height=h, width=w)
        r.update_scene(d, camera=cam, scene_option=opt)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, camera=cam, scene_option=opt)
        z = r.render().astype(np.float32)
        r.close()
        z[(z < spec["min_depth"]) | (z > spec["max_depth"])] = 0.0
        zfx = fx.depth(z, spec["min_depth"] if cam in CAMERAS else 0.0, spec["max_depth"])
        Image.fromarray(rgb).save(OUT / f"{tag}_{view}_rgb.png")
        Image.fromarray(fx.rgb(rgb)).save(OUT / f"{tag}_{view}_rgb_fx.png")
        Image.fromarray(colour(z, lo, hi)).save(OUT / f"{tag}_{view}_depth.png")
        Image.fromarray(colour(zfx, lo, hi)).save(OUT / f"{tag}_{view}_depth_fx.png")
    print("saved", len(VIEWS) * 4, "images to", OUT)
    timing = time_renders(env)
    (OUT / f"{tag}_timing.json").write_text(json.dumps(timing, indent=1))
    for k, v in timing.items():
        print(f"  {k:28s} {v:6.2f} ms/frame")


def time_renders(env, n=40):
    """Mean ms per frame: policy cameras at their sim_env sizes, the viewer's 1024x640 main view, and the fx."""
    m, d = env.m, env.d
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    out = {}
    fx = SensorFX(seed=2)
    for cam in ("cam3", "a/wrist"):
        h, w = CAMERAS[cam]["size"]
        r = mujoco.Renderer(m, height=h, width=w)
        for kind in ("rgb", "depth"):
            if kind == "depth":
                r.enable_depth_rendering()
            r.update_scene(d, camera=cam, scene_option=opt)
            img = r.render()
            t0 = time.perf_counter()
            for _ in range(n):
                r.update_scene(d, camera=cam, scene_option=opt)
                img = r.render()
            out[f"{cam} {kind} {w}x{h}"] = (time.perf_counter() - t0) / n * 1000
            t0 = time.perf_counter()
            for _ in range(n):
                fx.rgb(img) if kind == "rgb" else fx.depth(img.astype(np.float32))
            out[f"{cam} {kind} fx only"] = (time.perf_counter() - t0) / n * 1000
        r.close()
    r = mujoco.Renderer(m, height=640, width=1024)
    r.update_scene(d, camera="overview")
    r.render()
    t0 = time.perf_counter()
    for _ in range(n):
        r.update_scene(d, camera="overview")
        r.render()
    out["overview rgb 1024x640"] = (time.perf_counter() - t0) / n * 1000
    r.close()
    return out


def grid():
    """One sheet per view: rows RGB / depth, columns before | after | after + sensor fx."""
    for view, (h, w, _) in VIEWS.items():
        cols = [("before", ""), ("after", ""), ("after", "_fx")]
        titles = ["before", "after", "after + D435 effects"]
        sheet = Image.new("RGB", (3 * w + 40, 2 * h + 90), (250, 250, 248))
        dr = ImageDraw.Draw(sheet)
        dr.text((10, 6), f"view: {cam_name(view)}", fill=(0, 0, 0))
        for c, ((tag, suf), title) in enumerate(zip(cols, titles)):
            dr.text((10 + c * (w + 10), 24), title, fill=(0, 0, 0))
            for r_, kind in enumerate(("rgb", "depth")):
                im = Image.open(OUT / f"{tag}_{view}_{kind}{suf}.png")
                sheet.paste(im, (10 + c * (w + 10), 40 + r_ * (h + 10)))
        sheet.save(HERE / "renders" / f"compare_{view}.jpg", quality=90)
    print("saved", sorted(p.name for p in (HERE / "renders").glob("compare_*.jpg")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()
    if a.tag:
        render_views(a.tag)
    if a.grid:
        grid()


if __name__ == "__main__":
    main()

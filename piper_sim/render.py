"""Render piper_sim/scene.xml with both arms at 'home', after 1 s of physics so objects settle.

    python piper_sim/render.py              # writes piper_sim/renders/{top,overview}.png
"""
import pathlib

import mujoco
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).parent
OUT = HERE / "renders"
HOME = [0, 1.57, -1.3485, 0, 0, 0]


def load():
    m = mujoco.MjModel.from_xml_path(str(HERE / "scene.xml"))
    d = mujoco.MjData(m)
    for arm in "ab":
        for j, v in enumerate(HOME, 1):
            d.joint(f"{arm}/joint{j}").qpos = v
            d.actuator(f"{arm}/joint{j}").ctrl = v
    mujoco.mj_forward(m, d)
    return m, d


def main():
    m, d = load()
    start = {b: d.body(b).xpos.copy() for b in ("can_a", "ball_a", "can_b", "ball_b")}
    while d.time < 1.0:
        mujoco.mj_step(m, d)
    for b, p0 in start.items():
        print(f"{b:7s} moved {np.linalg.norm(d.body(b).xpos - p0) * 1000:5.1f} mm while settling")
    for arm in "ab":
        print(f"arm {arm} tcp at home (m):", d.site(f"{arm}/tcp").xpos.round(3))
    OUT.mkdir(exist_ok=True)
    for cam, (w, h) in {"top": (1200, 1000), "overview": (1600, 1000)}.items():
        r = mujoco.Renderer(m, height=h, width=w)
        r.update_scene(d, camera=cam)
        Image.fromarray(r.render()).save(OUT / f"{cam}.png")
        r.close()
    print("saved", sorted(str(p) for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()

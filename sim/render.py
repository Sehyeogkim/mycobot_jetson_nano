"""Render sim/scene.xml from its cameras at a given arm pose. Prints flange/TCP in robot coords (mm).

    python sim/render.py                     # pose from build_scene.POSE
    python sim/render.py 0 0 0 0 0 0         # joint angles in degrees
"""
import pathlib
import sys

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).parent
OUT = HERE / "renders"


def load():
    xml = (HERE / "scene.xml").read_text().replace('meshdir="assets"', f'meshdir="{HERE / "assets"}"')
    m = mujoco.MjModel.from_xml_string(xml)
    return m, mujoco.MjData(m)


def set_pose(m, d, deg):
    d.qpos[:6] = np.radians(deg)
    mujoco.mj_forward(m, d)


def main():
    sys.path.insert(0, str(HERE))
    from build_scene import POSE
    deg = [float(a) for a in sys.argv[1:7]] if len(sys.argv) >= 7 else POSE
    m, d = load()
    set_pose(m, d, deg)
    fl, tcp = d.site("flange").xpos * 1000, d.site("tcp").xpos * 1000
    print("angles", deg)
    print("flange mm", fl.round(1), "| tcp mm", tcp.round(1), "| tcp height above desk mm",
          round(tcp[2] - (-49.0), 1))
    OUT.mkdir(exist_ok=True)
    from PIL import Image
    for cam, (w, h) in {"iphone": (1440, 1080), "top": (1200, 900), "overview": (1200, 900)}.items():
        r = mujoco.Renderer(m, height=h, width=w)
        opt = mujoco.MjvOption(); opt.geomgroup[2] = 1
        opt.sitegroup[:] = 1
        r.update_scene(d, camera=cam, scene_option=opt)
        Image.fromarray(r.render()).save(OUT / f"{cam}.png")
        r.close()
    print("saved", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()

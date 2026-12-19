"""Overlay a MuJoCo render from the fitted iPhone camera on a real iPhone frame, and locate
points on the desk by back-projecting pixels onto the desk plane.

    python sim/compare_iphone.py PHOTO.jpg J1 J2 J3 J4 J5 J6
Writes sim/renders/iphone_overlay.jpg (photo | sim | 50/50 blend + sim edges).
"""
import json
import pathlib
import sys

import cv2
import mujoco
import numpy as np

HERE = pathlib.Path(__file__).parent
TABLE_Z = -49.0  # mm, robot frame


def load_fit():
    return json.loads((HERE / "iphone_fit.json").read_text())


def pixel_to_desk(fit, u, v, z=TABLE_Z):
    """Robot-frame point (mm) where the ray through pixel (u, v) meets the plane z."""
    W, H = fit["size"]; f = fit["focal_px"]
    R = np.array(fit["R_world_to_cam"]); cam = np.array(fit["pos_mm"])
    ray = R.T @ np.array([(u - W / 2) / f, (v - H / 2) / f, 1.0])
    s = (z - cam[2]) / ray[2]
    return cam + s * ray


def render(fit, deg):
    xml = (HERE / "scene.xml").read_text().replace('meshdir="assets"', f'meshdir="{HERE.resolve() / "assets"}"')
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    d.qpos[:6] = np.radians(deg); mujoco.mj_forward(m, d)
    cid = m.camera("iphone").id
    R = np.array(fit["R_world_to_cam"])
    mat = np.stack([R[0], -R[1], -R[2]], axis=1)  # OpenCV cam axes -> MuJoCo cam axes (columns)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, mat.flatten())
    m.cam_pos[cid] = np.array(fit["pos_mm"]) / 1000; m.cam_quat[cid] = q
    m.cam_fovy[cid] = fit["fovy"]
    mujoco.mj_forward(m, d)
    W, H = fit["size"]
    r = mujoco.Renderer(m, height=H, width=W)
    opt = mujoco.MjvOption(); opt.geomgroup[2] = 0
    r.update_scene(d, camera="iphone", scene_option=opt)
    img = r.render(); r.close()
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def main():
    photo_path, deg = sys.argv[1], [float(a) for a in sys.argv[2:8]]
    fit = load_fit()
    W, H = fit["size"]
    photo = cv2.resize(cv2.imread(photo_path), (W, H))
    sim = render(fit, deg)
    blend = cv2.addWeighted(photo, 0.5, sim, 0.5, 0)
    edges = cv2.Canny(cv2.cvtColor(sim, cv2.COLOR_BGR2GRAY), 40, 120)
    blend[edges > 0] = (255, 0, 255)
    out = HERE / "renders" / "iphone_overlay.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), blend)
    cv2.imwrite(str(HERE / "renders" / "iphone_fitted_sim.jpg"), sim)
    print("saved", out)


if __name__ == "__main__":
    main()

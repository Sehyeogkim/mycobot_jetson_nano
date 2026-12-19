"""Find the iPhone's pose and field of view from one photo (PnP with a focal-length scan).

Keypoints: pixel positions picked by hand on a 1440x1080 iPhone frame, paired with their
robot-frame positions (mm). The base plate corners come from the G_base mesh bounds; the flange
and fingertip from the arm's live joint angles through MuJoCo FK.

    python sim/fit_camera.py            # prints pose, fov, per-point error; writes sim/iphone_fit.json
"""
import json
import pathlib

import cv2
import numpy as np

HERE = pathlib.Path(__file__).parent
W, H = 1440, 1080

# (name, robot xyz mm, image px)
POINTS = [
    ("plate near corner, bottom", (56.5, -73.3, -49.0), (536.7, 888.3)),
    ("plate near corner, top",    (56.5, -73.3, -17.0), (536.7, 832.7)),
    ("plate back-left, bottom",   (-53.5, -73.3, -49.0), (453.3, 866.0)),
    ("plate back-left, top",      (-53.5, -73.3, -17.0), (453.3, 814.0)),
    ("plate front-right, bottom", (56.5, 76.7, -49.0), (727.3, 867.3)),
    ("plate front-right, top",    (56.5, 76.7, -17.0), (728.3, 818.3)),
    ("flange",                    (247.1, -6.6, 211.5), (845.0, 463.0)),
    ("fingertips",                (232.6, -5.5, 103.7), (834.0, 676.0)),
]


def fit(points):
    obj = np.array([p[1] for p in points], float)
    img = np.array([p[2] for p in points], float)
    best = None
    for f in np.arange(600, 2600, 5.0):
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
        rms = float(np.sqrt((err ** 2).mean()))
        if best is None or rms < best[0]:
            best = (rms, f, rvec, tvec, err)
    return best


def main():
    rms, f, rvec, tvec, err = fit(POINTS)
    R, _ = cv2.Rodrigues(rvec)
    cam = (-R.T @ tvec).ravel()                 # camera center, robot mm
    look = R.T @ np.array([0, 0, 1.0])           # optical axis in robot frame
    fovy = float(np.degrees(2 * np.arctan(H / 2 / f)))
    print(f"rms {rms:.1f}px  focal {f:.0f}px  fovy {fovy:.1f}deg  fovx {np.degrees(2*np.arctan(W/2/f)):.1f}deg")
    print("camera at mm", cam.round(0), " looking", look.round(3))
    for (name, _, _), e in zip(POINTS, err):
        print(f"  {name:28s} {e:5.1f}px")
    # A point on the optical axis at the desk plane is a convenient look-at target for MuJoCo.
    t = (-49.0 - cam[2]) / look[2] if look[2] < 0 else 600.0
    target = cam + look * t
    out = dict(pos_mm=cam.tolist(), target_mm=target.tolist(), fovy=fovy, focal_px=f, rms_px=rms,
               R_world_to_cam=R.tolist(), t=tvec.ravel().tolist(), size=[W, H])
    (HERE / "iphone_fit.json").write_text(json.dumps(out, indent=1))
    print("saved sim/iphone_fit.json")


if __name__ == "__main__":
    main()

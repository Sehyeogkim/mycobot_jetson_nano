"""Compare third-person camera spots for robot A (robot B is the mirror image).

For each candidate: how much of robot A's floor pick area (x 0..40 cm from the seam, +-30 cm around the arm) is
inside the picture and not hidden by the car, with the arm at home and with the arm reaching down to pick.
Then renders each candidate's view with the arm reaching down.

    python piper_sim/cams.py      # prints a table, writes piper_sim/renders/cam_*.png
"""
import pathlib

import mujoco
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).parent
HFOV, ASPECT = 70.0, 4 / 3          # generic RGB camera; the real third-person camera is not chosen yet
YA = -0.4075                        # robot A column centre (x, drawing axes: +x right, +y toward the cars)
TARGET = np.array([YA, -0.18, 0.0])  # middle of A's reachable floor area

# name: (camera position, what it is in real life)
CANDIDATES = {
    "head_back_85":  ([YA, 0.50, 0.85], "pole at the back of car A, 85 cm up"),
    "head_back_110": ([YA, 0.50, 1.10], "pole at the back of car A, 110 cm up"),
    "head_over_120": ([YA + 0.12, 0.30, 1.20], "pole behind the arm base, bent forward, 120 cm up"),
    "front_tripod":  ([YA, -0.86, 0.60], "tripod at the far edge of the task zone, facing the robot, 60 cm up"),
    "side_tripod":   ([YA - 0.75, -0.20, 0.75], "tripod beside the task zone (left of A), 75 cm up"),
    "car_front_pole": ([YA - 0.24, 0.03, 0.90], "pole on car A's front-left corner, 90 cm up"),
    "diag_tripod":   ([YA - 0.55, -0.75, 0.85], "tripod at the task zone's far-left corner, 85 cm up"),
    "shared_front":  ([0.0, -0.95, 1.00], "one tripod for both arms: far edge, middle, 100 cm up"),
    "between_cars":  ([0.0, 0.10, 1.00], "chosen: between the cars, (0, 10, 100) cm, facing the task zone"),
}
# Where each camera looks. The shared one aims between the two arms' pick areas.
TARGETS = {"shared_front": np.array([0.0, -0.18, 0.0]), "between_cars": np.array([0.0, -0.18, 0.0])}


def look_at_xmat(pos, target):
    """MuJoCo camera frame: looks along -z, y is up in the picture."""
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return np.column_stack([right, up, -fwd])


def pick_pose(m, d, target_xy, tries=200_000, seed=1):
    """Random-search a robot A pose whose grasp point is ~5 cm over target_xy with the gripper pointing down."""
    rng = np.random.default_rng(seed)
    ids = [m.joint(f"a/joint{j}").qposadr[0] for j in range(1, 7)]
    lo, hi = m.jnt_range[[m.joint(f"a/joint{j}").id for j in range(1, 7)]].T
    best, best_err = None, 1e9
    for q in rng.uniform(lo, hi, size=(tries, 6)):
        d.qpos[ids] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        tcp = d.site("a/tcp").xpos
        zdir = d.body("a/link6").xmat.reshape(3, 3)[:, 2]
        err = np.linalg.norm(tcp[:2] - target_xy) + abs(tcp[2] - 0.05) + 0.3 * (1 + zdir[2])
        if err < best_err:
            best, best_err = q.copy(), err
    d.qpos[ids] = best
    mujoco.mj_forward(m, d)
    return best, best_err


def coverage(m, d, pos, xmat, yc=YA):
    """Fraction of A's pick-area floor points that are in the picture and the first thing the ray hits is floor."""
    tan_h = np.tan(np.radians(HFOV / 2))
    tan_v = tan_h / ASPECT
    floor_ids = {m.geom("floor").id, m.geom("task_zone").id}
    xs, ys = np.linspace(0.0, 0.40, 17), np.linspace(yc - 0.30, yc + 0.30, 25)
    n = inside = seen = 0
    geomid = np.zeros(1, np.int32)
    for x in xs:
        for y in ys:
            p = np.array([y, -x, 0.001])   # x = distance in front of the seam, y = across
            v = xmat.T @ (p - pos)       # camera coords, looking along -z
            n += 1
            if v[2] >= 0 or abs(v[0] / -v[2]) > tan_h or abs(v[1] / -v[2]) > tan_v:
                continue
            inside += 1
            ray = p - pos
            dist = mujoco.mj_ray(m, d, pos, ray / np.linalg.norm(ray), None, 1, -1, geomid)
            # Hits a grout line or the floor near p count as seeing the floor.
            if dist >= np.linalg.norm(ray) - 0.01 or geomid[0] in floor_ids:
                seen += 1
    return inside / n, seen / n


def main():
    m = mujoco.MjModel.from_xml_path(str(HERE / "scene.xml"))
    d = mujoco.MjData(m)
    for arm in "ab":
        for j, v in enumerate([0, 1.57, -1.3485, 0, 0, 0], 1):
            d.joint(f"{arm}/joint{j}").qpos = v
    mujoco.mj_forward(m, d)
    tgt = lambda name: TARGETS.get(name, TARGET)
    home = {name: coverage(m, d, np.array(p), look_at_xmat(np.array(p), tgt(name)))
            for name, (p, _) in CANDIDATES.items()}
    q, err = pick_pose(m, d, TARGET[:2])
    print(f"pick pose for A (deg): {np.degrees(q).round(1)}  tcp {(d.site('a/tcp').xpos * 100).round(1)} cm")
    print(f"{'camera':15s} {'in view':>8s} {'seen@home':>10s} {'seen@pick':>10s} {'B seen':>7s}  where")
    renders = HERE / "renders"
    renders.mkdir(exist_ok=True)
    r = mujoco.Renderer(m, height=480, width=640)
    for name, (p, where) in CANDIDATES.items():
        pos = np.array(p)
        xmat = look_at_xmat(pos, tgt(name))
        inside, seen_pick = coverage(m, d, pos, xmat)
        b_seen = coverage(m, d, pos, xmat, yc=-YA)[1]
        print(f"{name:15s} {inside:8.0%} {home[name][1]:10.0%} {seen_pick:10.0%} {b_seen:7.0%}  {where}")
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        fwd = tgt(name) - pos
        cam.lookat[:] = tgt(name)
        cam.distance = np.linalg.norm(fwd)
        cam.azimuth = np.degrees(np.arctan2(fwd[1], fwd[0]))
        cam.elevation = np.degrees(np.arcsin(fwd[2] / np.linalg.norm(fwd)))
        m.vis.global_.fovy = 2 * np.degrees(np.arctan(np.tan(np.radians(HFOV / 2)) / ASPECT))
        r.update_scene(d, camera=cam)
        Image.fromarray(r.render()).save(renders / f"cam_{name}.png")
    r.close()
    print("saved", sorted(p.name for p in renders.glob("cam_*.png")))


if __name__ == "__main__":
    main()

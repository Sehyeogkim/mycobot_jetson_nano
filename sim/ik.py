"""Inverse kinematics on the MuJoCo twin, in pymycobot's own convention.

World frame == get_coords() frame, and the `flange` site orientation as scipy Euler "xyz"
(extrinsic, degrees) == get_coords() rx, ry, rz (checked on a logged pose: 177.14, -1.31, -88.28
vs real 177.13, -1.31, -88.27). The fingers open and close along the flange x axis, which points
along yaw = rz when the gripper faces down.

    python sim/ik.py check     # today's real reach results vs the twin
    python sim/ik.py stand     # top-down grasp of the C stand: approach line, limits, collisions
"""
import pathlib
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = pathlib.Path(__file__).parent
# Conservative joint limits from CLAUDE.md (deg).
LIMITS = np.radians([[-165, 165], [-135, 135], [-150, 150], [-145, 145], [-155, 160], [-175, 175]])
SEEDS_DEG = [
    [13.44, -50.8, -6.5, -35.77, -0.7, 11.77],  # today's real pose near the stand
    [0, -30, -60, 0, 0, 0],
    [0, -60, -30, -10, 0, -45],
    [0, 0, -90, 0, 0, 0],
]


def load():
    xml = (HERE / "scene.xml").read_text().replace('meshdir="assets"', f'meshdir="{HERE.resolve() / "assets"}"')
    m = mujoco.MjModel.from_xml_string(xml)
    return m, mujoco.MjData(m)


def rot_of(rpy_deg):
    return Rot.from_euler("xyz", rpy_deg, degrees=True).as_matrix()


def ik(m, d, pos_mm, rpy_deg, site="flange", seeds=None, iters=300):
    """Damped least squares from several seeds. Returns (q_deg, pos_err_mm, rot_err_deg)."""
    sid = m.site(site).id
    target_p, target_R = np.asarray(pos_mm) / 1000, rot_of(rpy_deg)
    best = None
    rng = np.random.default_rng(0)
    seeds = [np.radians(s) for s in (seeds or SEEDS_DEG)] + [rng.uniform(LIMITS[:, 0], LIMITS[:, 1]) for _ in range(8)]
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for q in seeds:
        q = q.copy()
        for _ in range(iters):
            d.qpos[:6] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            ep = target_p - d.site_xpos[sid]
            er = Rot.from_matrix(target_R @ d.site_xmat[sid].reshape(3, 3).T).as_rotvec()
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                break
            mujoco.mj_jacSite(m, d, jp, jr, sid)
            J = np.vstack([jp[:, :6], 0.2 * jr[:, :6]]); e = np.concatenate([ep, 0.2 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), LIMITS[:, 0], LIMITS[:, 1])
        d.qpos[:6] = q; mujoco.mj_kinematics(m, d)
        pe = np.linalg.norm(target_p - d.site_xpos[sid]) * 1000
        re = np.degrees(np.linalg.norm(Rot.from_matrix(target_R @ d.site_xmat[sid].reshape(3, 3).T).as_rotvec()))
        # Prefer exact solutions, then the one closest to the first seed (no big joint flips).
        cost = (pe + re > 0.5, np.abs(q - seeds[0]).sum(), pe + re)
        if best is None or cost < best[0]:
            best = (cost, np.degrees(q), pe, re)
    return best[1], best[2], best[3]


def coords_at(m, d, q_deg):
    """What get_coords() would report at these joint angles."""
    d.qpos[:6] = np.radians(q_deg); mujoco.mj_kinematics(m, d)
    p = d.site("flange").xpos * 1000
    rpy = Rot.from_matrix(d.site("flange").xmat.reshape(3, 3)).as_euler("xyz", degrees=True)
    return np.concatenate([p, rpy])


def contacts(m, d, q_deg):
    """Contacts between the arm and the desk/stand, as (arm body, other geom, depth mm)."""
    d.qpos[:6] = np.radians(q_deg); mujoco.mj_forward(m, d)
    env = {m.geom("desk").id, m.geom("stand_post").id, m.geom("stand_foot").id, m.geom("stand_top").id}
    out = []
    for c in d.contact[: d.ncon]:
        g1, g2 = c.geom1, c.geom2
        if (g1 in env) == (g2 in env):
            continue
        arm, other = (g2, g1) if g1 in env else (g1, g2)
        out.append((m.body(m.geom_bodyid[arm]).name, m.geom(other).name, round(-c.dist * 1000, 1)))
    return out


def limit_margin(q_deg):
    lo, hi = np.degrees(LIMITS[:, 0]), np.degrees(LIMITS[:, 1])
    return np.minimum(q_deg - lo, hi - q_deg)


def check(m, d):
    print("Gripper straight down (rx 180, ry 0, rz -90) at z = 210, going outward:")
    for x in (215, 232, 247, 262, 280, 300):
        q, pe, re = ik(m, d, (x, -6, 210), (180, 0, -90))
        ok = "reachable" if pe + re < 0.5 else f"NOT reachable (best miss {pe:.0f} mm / {re:.0f} deg)"
        print(f"  x={x}: {ok}  joints {q.round(1)}  min limit margin {limit_margin(q).min():.0f} deg")


def tcp_target_to_flange(m, d, tcp_mm, rpy_deg):
    """Flange position that puts the fingertip point (tcp site) at tcp_mm with this orientation."""
    off = m.site_pos[m.site("tcp").id] * 1000  # tcp in flange frame (same orientation)
    return np.asarray(tcp_mm) - rot_of(rpy_deg) @ off


def stand(m, d):
    from build_scene import SCENE
    st = SCENE["stand"]
    yaw = np.radians(st["yaw_deg"])
    axis = np.array([np.cos(yaw), np.sin(yaw), 0])
    bar = np.array([st["x"], st["y"], 0]) * 1000 + axis * (st["length"] * 1000 / 2 + 3)  # mid top arm
    top_z = SCENE["table_z"] * 1000 + st["height"] * 1000
    print(f"Top arm of the stand: middle at x={bar[0]:.0f} y={bar[1]:.0f}, top surface z={top_z:.0f} mm "
          f"(radius {np.hypot(*bar[:2]):.0f} mm from J1)")
    for rz in (st["yaw_deg"] - 90, st["yaw_deg"] + 90):
        rpy = (180, 0, rz)
        print(f"\nFingers close across the arm: rx 180, ry 0, rz {rz:.0f}")
        prev = None
        for dz in (60, 40, 20, 10, 0, -15):  # fingertip height relative to the top surface
            tip = (bar[0], bar[1], top_z + dz)
            fl = tcp_target_to_flange(m, d, tip, rpy)
            q, pe, re = ik(m, d, fl, rpy, seeds=[prev] + SEEDS_DEG if prev is not None else None)
            ok = pe + re < 0.5
            prev = q if ok else prev
            c = coords_at(m, d, q)
            hits = [h for h in contacts(m, d, q) if not h[0].startswith("gripper_")]
            fhits = [h for h in contacts(m, d, q) if h[0].startswith("gripper_")]
            print(f"  tip {dz:+4d} mm vs top: {'OK ' if ok else 'MISS'} send_coords "
                  f"[{c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}, {c[3]:.1f}, {c[4]:.1f}, {c[5]:.1f}]  joints {q.round(1)}"
                  f"  margin {limit_margin(q).min():.0f} deg  arm hits {hits or 'none'}  finger hits {fhits or 'none'}")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    m, d = load()
    {"check": check, "stand": stand}[sys.argv[1] if len(sys.argv) > 1 else "check"](m, d)

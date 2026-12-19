"""Compare MuJoCo forward kinematics with pymycobot get_coords() logged on the real arm (2026-12-19)."""
import pathlib, numpy as np, mujoco

LOG = [  # (angles deg, coords mm/deg) read from the real arm
    ([13.44, -50.80, -6.94, -35.77, 0.61, 13.00], [246.9, -5.6, 210.3, 176.43, -0.19, -89.57]),
    ([11.68, -21.88, -57.30, -15.02, -0.52, 13.53], [215.5, -20.5, 208.8, 176.02, -1.49, -91.77]),
    ([14.85, -32.78, -39.99, -20.74, 0.26, 15.55], [232.3, -3.7, 210.5, 176.54, -0.68, -90.69]),
    ([11.42, -46.05, -7.29, -24.08, 0.35, 13.97], [247.4, -14.3, 245.1, -167.87, 3.34, -92.15]),
    ([11.42, -39.37, -22.67, -12.74, 0.43, 14.94], [246.9, -14.4, 245.4, -165.39, 4.28, -92.90]),
    ([6.5, 0, -0.26, 2.46, -6.85, 3.42], [50.3, -63.5, 422.5, -87.8, 3.7, -90.2]),
]
m = mujoco.MjModel.from_xml_path(str(pathlib.Path(__file__).parent / "robot_raw.xml"))
d = mujoco.MjData(m)
fl = m.body("joint6_flange").id
for ang, xyz in LOG:
    d.qpos[:6] = np.radians(ang); mujoco.mj_kinematics(m, d)
    p = d.xpos[fl] * 1000
    print("sim", p.round(1), " real", np.array(xyz[:3]), " diff", (p - xyz[:3]).round(1))

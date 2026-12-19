"""Build sim/scene.xml: the real desk at real scale, in the robot's own coordinate frame.

World frame == pymycobot get_coords() frame (mm in the API, meters here):
  origin = J1 axis, +x = robot front (toward the object / camera side of the desk),
  +y = robot's left-to-right as drawn on the top-view sketches (IMG_2488, IMG_2489), +z = up.

Every number that was not measured is marked EST. Fix them in SCENE below and rebuild.
"""
import json
import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).parent

SCENE = dict(
    # URDF base -> pymycobot coords frame. Measured: FK vs get_coords on 6 poses (check_fk.py).
    robot_offset=(0.0015, 0.0017, -0.0170),
    # G_base plate is 32 mm tall and sits on the desk, so the desk top is 17 + 32 mm below z=0.
    table_z=-0.049,
    # Desk edges in robot x/y, from the sketch IMG_2489 (measured numbers are 63, 15, 30 cm):
    #   desk LEFT edge -> plate's RIGHT edge = 63 cm; plate is 15 cm wide (y +-75 mm about J1),
    #   so the left edge is at y = 0.0017 + 0.075 - 0.63.
    table_left_y=0.0017 + 0.075 - 0.63,
    table_right_y=0.0017 + 0.075 - 0.63 + 1.08,  # EST: desk ~108 cm wide (sketch proportion vs 63 cm)
    #   plate's back edge is flush with the desk's back edge (plate depth x +-55 mm about J1).
    table_back_x=0.0015 - 0.055,
    # EST: the iPhone (fitted at x~0.78) sits at the desk's front-left corner, so the desk reaches ~0.80.
    table_front_x=0.80,
    # Black C-shaped phone stand. Located from the iPhone photo (sim/compare_iphone.py back-projection):
    # post's outer bottom edge at (217, -3) mm, arms point along yaw ~58 deg, about 94 mm tall,
    # arms ~38 mm long. Width/thickness EST.
    stand=dict(x=0.152, y=-0.003, yaw_deg=53.0, length=0.044, width=0.026, height=0.088, thick=0.010),
    # iPhone: pose and field of view fitted from one photo (sim/fit_camera.py -> iphone_fit.json).
    iphone_fit=HERE / "iphone_fit.json",
)

# Pose to show: the real arm's last reported joint angles (deg).
POSE = [13.44, -50.80, -6.50, -35.77, -0.70, 11.77]


def lookat_quat(pos, target, up=(0, 0, 1)):
    """MuJoCo camera looks along its -z with +y up."""
    pos, target, up = map(np.asarray, (pos, target, up))
    back = pos - target; back /= np.linalg.norm(back)          # camera +z
    right = np.cross(up, back); right /= np.linalg.norm(right)  # camera +x
    upc = np.cross(back, right)                                  # camera +y
    mat = np.stack([right, upc, back], axis=1)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, mat.flatten()); return q


def fmt(v):
    return " ".join(f"{x:.5g}" for x in v)


def build():
    s = SCENE
    robot = ET.parse(HERE / "robot_raw.xml").getroot()
    root = ET.Element("mujoco", model="mycobot_desk")
    ET.SubElement(root, "compiler", angle="radian", meshdir="assets", autolimits="true")
    ET.SubElement(root, "option", gravity="0 0 -9.81")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth="1920", offheight="1440")
    ET.SubElement(vis, "headlight", ambient="0.45 0.45 0.45", diffuse="0.5 0.5 0.5")

    asset = robot.find("asset")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", width="512", height="512",
                  rgb1="0.80 0.66 0.48", rgb2="0.76 0.62 0.44", mark="edge", markrgb="0.45 0.35 0.25")
    ET.SubElement(asset, "material", name="desk", texture="grid", texrepeat="1 1", texuniform="false")
    root.append(asset)

    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "light", pos="0.3 0 2.0", dir="0 0 -1", diffuse="0.6 0.6 0.6")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="3 3 0.1", pos=f"0 0 {s['table_z'] - 0.75}",
                  rgba="0.55 0.55 0.55 1")
    # Desk top: 10 cm checker cells (texrepeat set from the desk size so one cell = 10 cm).
    cx = (s["table_back_x"] + s["table_front_x"]) / 2; cy = (s["table_left_y"] + s["table_right_y"]) / 2
    hx = (s["table_front_x"] - s["table_back_x"]) / 2; hy = (s["table_right_y"] - s["table_left_y"]) / 2
    asset.find("material[@name='desk']").set("texrepeat", f"{hx * 2 / 0.2:.3f} {hy * 2 / 0.2:.3f}")
    ET.SubElement(wb, "geom", name="desk", type="box", material="desk",
                  pos=fmt((cx, cy, s["table_z"] - 0.015)), size=fmt((hx, hy, 0.015)))
    # Robot frame axes on the desk (x red, y green), 10 cm long.
    z = s["table_z"] + 0.0005
    ET.SubElement(wb, "geom", name="axis_x", type="box", pos=fmt((0.05, 0, z)), size="0.05 0.002 0.0005",
                  rgba="1 0 0 1", contype="0", conaffinity="0")
    ET.SubElement(wb, "geom", name="axis_y", type="box", pos=fmt((0, 0.05, z)), size="0.002 0.05 0.0005",
                  rgba="0 0.8 0 1", contype="0", conaffinity="0")
    # Reach ring: flange radius 245 mm, the farthest a gripper-down pose reached on the real arm.
    for k in range(72):
        a = 2 * np.pi * k / 72
        ET.SubElement(wb, "geom", type="sphere", size="0.0025", pos=fmt((0.245 * np.cos(a), 0.245 * np.sin(a), z)),
                      rgba="0.1 0.4 1 0.8", contype="0", conaffinity="0", group="2")

    # Black C-shaped stand (mocap: position is set, not simulated). Body origin = the corner of the
    # footprint at the post's outer bottom edge (the edge a camera back-projects); local +x runs along
    # the arms and local +y across them, so the footprint is x in [0, L], y in [0, W].
    st = s["stand"]
    yaw = np.radians(st["yaw_deg"])
    stand = ET.SubElement(wb, "body", name="stand", mocap="true", pos=fmt((st["x"], st["y"], s["table_z"])),
                          quat=fmt((np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))))
    blk = "0.05 0.05 0.05 1"
    L, W, H, T = st["length"], st["width"], st["height"], st["thick"]
    ET.SubElement(stand, "geom", name="stand_post", type="box", pos=fmt((T / 2, W / 2, H / 2)),
                  size=fmt((T / 2, W / 2, H / 2)), rgba=blk)
    ET.SubElement(stand, "geom", name="stand_foot", type="box", pos=fmt((L / 2, W / 2, T / 2)),
                  size=fmt((L / 2, W / 2, T / 2)), rgba=blk)
    ET.SubElement(stand, "geom", name="stand_top", type="box", pos=fmt((L / 2, W / 2, H - T / 2)),
                  size=fmt((L / 2, W / 2, T / 2)), rgba=blk)

    # Cameras.
    fit = json.loads(pathlib.Path(s["iphone_fit"]).read_text())
    R = np.array(fit["R_world_to_cam"])  # OpenCV camera; MuJoCo cameras look down -z with +y up
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.stack([R[0], -R[1], -R[2]], axis=1).flatten())
    ip_pos = np.array(fit["pos_mm"]) / 1000
    ET.SubElement(wb, "camera", name="iphone", pos=fmt(ip_pos), quat=fmt(q), fovy=f"{fit['fovy']:.2f}")
    ET.SubElement(wb, "geom", name="iphone_body", type="box", pos=fmt(ip_pos + R[2] * -0.01), quat=fmt(q),
                  size="0.0375 0.075 0.004", rgba="0.2 0.2 0.25 1", contype="0", conaffinity="0")
    top = (0.34, 0.095, 2.1)
    # Same orientation as the hand sketch: robot at the top, +x down the page, +y to the right.
    ET.SubElement(wb, "camera", name="top", pos=fmt(top), quat=fmt(lookat_quat(top, (0.34, 0.095, 0), up=(-1, 0, 0))),
                  fovy="40")
    side = (0.35, -0.9, 0.35)
    ET.SubElement(wb, "camera", name="overview", pos=fmt((1.1, -0.9, 0.6)),
                  quat=fmt(lookat_quat((1.1, -0.9, 0.6), (0.15, 0.0, 0.05))), fovy="45")

    # Robot, shifted so that world coordinates match pymycobot get_coords().
    rb = robot.find("worldbody").find("body")
    # joint5.dae (Rhino export) loses its node transforms, so its mesh floats. Replace it with a
    # capsule spanning joint5 -> joint6 (kinematics are unaffected; this is visual/collision only).
    j5 = rb.find(".//body[@name='joint5']")
    for g in list(j5.findall("geom")):
        if g.get("mesh") == "joint5":
            j5.remove(g)
    j6 = j5.find("body[@name='joint6']")
    ET.SubElement(j5, "geom", name="joint5_link", type="capsule", size="0.021",
                  fromto="0 0 0 " + j6.get("pos", "0 0 0"), rgba="0.85 0.85 0.85 1")
    rb.set("pos", fmt(s["robot_offset"]))
    wb.append(rb)
    root.append(robot.find("actuator")) if robot.find("actuator") is not None else None

    xml = ET.tostring(root, encoding="unicode")
    m = mujoco.MjModel.from_xml_string(xml.replace('meshdir="assets"', f'meshdir="{HERE / "assets"}"'))
    tcp = fingertip_center(m)
    flange = rb.find(".//body[@name='joint6_flange']")
    ET.SubElement(flange, "site", name="flange", pos="0 0 0", size="0.004", rgba="1 1 0 1")
    ET.SubElement(flange, "site", name="tcp", pos=fmt(tcp), size="0.004", rgba="1 0 1 1")
    ET.indent(root)
    (HERE / "scene.xml").write_text(ET.tostring(root, encoding="unicode"))
    print("tcp in flange frame (m):", np.round(tcp, 4))


def fingertip_center(m):
    """Midpoint of the two finger meshes' far ends, expressed in the flange frame."""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    fl = m.body("joint6_flange").id
    R, p = d.xmat[fl].reshape(3, 3), d.xpos[fl]
    ends = []
    for name in ("gripper_left1", "gripper_right1"):
        bid = m.body(name).id
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != bid or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            gw = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            pts.append((gw - p) @ R)  # into flange frame
        pts = np.vstack(pts)
        tool = pts[:, 2]  # flange +z points out of the tool
        ends.append(pts[tool > tool.max() - 0.004].mean(axis=0))
    return (ends[0] + ends[1]) / 2


if __name__ == "__main__":
    build()

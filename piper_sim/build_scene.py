"""Build the 2-arm PIPER floor scene from the hand-drawn layout (IMG_2493, cm).

    python piper_sim/build_scene.py        # writes piper_sim/scene.xml

World frame (metres), the same axes as the drawing seen from above:
    origin = the tile corner where all four drawn tiles meet
    +x     = to the right (robot A at -x, robot B at +x)
    +y     = up in the drawing, toward the cars; the task zone is at y < 0 and the arms face -y
    +z     = up, floor at z = 0

Every number that comes from the drawing or the user is in LAYOUT; guesses are marked GUESS.
"""
import pathlib

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).parent
PIPER_XML = HERE / "agilex_piper" / "piper.xml"

LAYOUT = dict(
    tile_w=0.815,        # tile size along x, drawing
    tile_d=0.865,        # tile size along y, drawing
    arm_y=0.23,          # seam -> arm base centre, user (23 cm). centre vs edge: unconfirmed
    arm_z=0.31,          # arm base height above the floor, user
    car_w=0.57,          # car width (x), drawing "57" (unconfirmed reading)
    car_l=0.56,          # car length (y), GUESS from drawing proportions
    tcp=0.12,            # link6 -> middle of the finger pads (Menagerie collision boxes span 7.5-13.5 cm)
    # Third-person camera, user: between the cars at (0, 10, 100) cm, facing the task zone (-y), tilted 74 deg
    # below horizontal so the picture's top edge lands on the far end of the task zone (y = -86.5 cm).
    # Camera is an Intel RealSense D435 (photo IMG_2495): colour FOV 69 x 42 deg, so fovy (vertical) = 42 and
    # the tilt that puts the top edge on the zone's end is atan(100 / 96.5) + 21 = 67 deg.
    cam3=dict(pos=(0.0, 0.10, 1.00), pitch_deg=67.0, fovy=42),
    # Wrist camera: user says it sits on top of the wrist and moves with the hand. Offset and angle are GUESSES.
    wrist_cam=dict(pos=(-0.09, 0.0, 0.04), fovy=80),
    # Task-zone props, all GUESS until the user says where they go. dx = x offset from the arm, y = absolute.
    basket=dict(dx=0.13, y=-0.17, size=(0.30, 0.20, 0.12), wall=0.004),   # outer size x, y, z
    can=dict(dx=-0.14, y=-0.10, r=0.028, h=0.10),
    ball=dict(dx=-0.14, y=-0.20, r=0.030),
)

ARMS = {"a": -LAYOUT["tile_w"] / 2, "b": LAYOUT["tile_w"] / 2}   # arm x = centre of each tile column
ARM_QUAT = [0.7071068, 0, 0, -0.7071068]                         # PIPER's own +x turned to world -y


def look_quat(pos, target, up=(0, 0, 1)):
    """Quaternion for a MuJoCo camera at pos looking at target (camera looks along its -z, +y is picture-up)."""
    pos, target, up = (np.asarray(v, float) for v in (pos, target, up))
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    mat = np.column_stack([right, np.cross(right, fwd), -fwd])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat.flatten())
    return q.tolist()


def build():
    L = LAYOUT
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.meshdir = str(PIPER_XML.parent / "assets")
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1440
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.stat.center = [0.0, 0.0, 0.3]
    spec.stat.extent = 1.6

    tex = spec.add_texture(name="terrazzo", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[0.82, 0.80, 0.76],
                           rgb2=[0.6, 0.58, 0.55], mark=mujoco.mjtMark.mjMARK_RANDOM, random=0.02,
                           width=512, height=512)
    floor_mat = spec.add_material(name="floor", texrepeat=[4, 4], texuniform=True)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    wb = spec.worldbody
    wb.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    wb.add_light(pos=[1.5, -1.5, 2.5], dir=[-0.5, 0.5, -0.7], diffuse=[0.3, 0.3, 0.3])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], material="floor")

    # Grout lines: 4 x 4 tiles around the origin so the 2 x 2 drawn tiles sit in the middle.
    vis = dict(contype=0, conaffinity=0, group=1)
    grout = [0.35, 0.33, 0.30, 1]
    for i in range(-2, 3):
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[i * L["tile_w"], 0, 0.0004],
                    size=[0.003, 2 * L["tile_d"], 0.0004], rgba=grout, **vis)
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, i * L["tile_d"], 0.0004],
                    size=[2 * L["tile_w"], 0.003, 0.0004], rgba=grout, **vis)
    # Task zone = the two hatched tiles (y from 0 down to -tile_d, both columns).
    wb.add_geom(name="task_zone", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0, -L["tile_d"] / 2, 0.0003], size=[L["tile_w"] - 0.004, L["tile_d"] / 2 - 0.004, 0.0003],
                rgba=[1.0, 0.62, 0.2, 0.22], **vis)

    for name, x in ARMS.items():
        # Car: white body under the arm, front edge on the seam (y = 0), top at the arm base height.
        car = wb.add_body(name=f"car_{name}", pos=[x, L["car_l"] / 2, 0])
        car.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[L["car_w"] / 2, L["car_l"] / 2, L["arm_z"] / 2],
                     pos=[0, 0, L["arm_z"] / 2], rgba=[0.93, 0.93, 0.92, 1])
        for sx in (-1, 1):   # wheels, look only
            for sy in (-1, 1):
                car.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.075, 0.03],
                             pos=[sx * (L["car_w"] / 2 + 0.03), sy * (L["car_l"] / 2 - 0.09), 0.075],
                             quat=[0.7071068, 0, 0.7071068, 0], rgba=[0.1, 0.1, 0.1, 1], **vis)
        # Arm: PIPER facing the task zone (-y).
        piper = mujoco.MjSpec.from_file(str(PIPER_XML))   # attach consumes the body, so one copy per arm
        piper.meshdir = str(PIPER_XML.parent / "assets")
        frame = wb.add_frame(pos=[x, L["arm_y"], L["arm_z"]], quat=ARM_QUAT)
        arm = frame.attach_body(piper.body("base_link"), f"{name}/", "")
        arm.name = f"{name}/base_link"
        link6 = spec.body(f"{name}/link6")
        link6.add_site(name=f"{name}/tcp", pos=[0, 0, L["tcp"]], size=[0.008], rgba=[0, 0.6, 1, 1], group=1)
        wc = L["wrist_cam"]
        link6.add_camera(name=f"{name}/wrist", pos=list(wc["pos"]), fovy=wc["fovy"],
                         quat=look_quat(wc["pos"], (0, 0, L["tcp"] + 0.10), up=(-1, 0, 0)))

        # Basket (clear plastic bin): open box of 5 walls, fixed for now.
        b = L["basket"]
        basket = wb.add_body(name=f"basket_{name}", pos=[x + b["dx"], b["y"], 0])
        hx, hy, hz, t = b["size"][0] / 2, b["size"][1] / 2, b["size"][2] / 2, b["wall"] / 2
        clear = [0.75, 0.88, 0.95, 0.35]
        basket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, t], pos=[0, 0, t], rgba=clear)
        for sx in (-1, 1):
            basket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[t, hy, hz], pos=[sx * (hx - t), 0, hz], rgba=clear)
        for sy in (-1, 1):
            basket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, t, hz], pos=[0, sy * (hy - t), hz], rgba=clear)

        # Objects to move: a can and a tennis ball on the floor beside the basket.
        grip = dict(condim=4, friction=[1.2, 0.02, 0.001])
        c = L["can"]
        can = wb.add_body(name=f"can_{name}", pos=[x + c["dx"], c["y"], c["h"] / 2])
        can.add_freejoint()
        can.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[c["r"], c["h"] / 2], mass=0.03,
                     rgba=[0.75, 0.1, 0.1, 1], **grip)
        ba = L["ball"]
        ball = wb.add_body(name=f"ball_{name}", pos=[x + ba["dx"], ba["y"], ba["r"]])
        ball.add_freejoint()
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[ba["r"]], mass=0.058, rgba=[0.8, 0.95, 0.2, 1],
                      **grip)

    # Cameras. cam3 is the real third-person camera; top/overview are for looking around.
    c3 = L["cam3"]
    cx, cy, cz = c3["pos"]
    aim = (cx, cy - cz / np.tan(np.radians(c3["pitch_deg"])), 0.0)      # floor point on the optical axis
    wb.add_camera(name="cam3", pos=list(c3["pos"]), quat=look_quat(c3["pos"], aim), fovy=c3["fovy"])
    wb.add_camera(name="top", pos=[0, -0.05, 3.0], fovy=45)
    wb.add_camera(name="overview", pos=[1.5, -1.9, 1.4], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                  targetbody="world", fovy=45)
    return spec


def main():
    spec = build()
    m = spec.compile()
    xml = spec.to_xml()
    out = HERE / "scene.xml"
    out.write_text(xml.replace(str(PIPER_XML.parent / "assets"), "agilex_piper/assets"))
    print("wrote", out, "| bodies", m.nbody, "| dof", m.nv, "| actuators", m.nu, "| cameras", m.ncam)


if __name__ == "__main__":
    main()

"""Build the 2-arm PIPER floor scene from the hand-drawn layout (IMG_2493, cm).

    python piper_sim/build_scene.py        # writes piper_sim/scene.xml

World frame (metres), as in the drawing seen from above:
    origin = the tile corner where all four drawn tiles meet
    +x     = toward the task zone (down in the drawing; the arms face this way)
    +y     = to the right in the drawing (robot A at -y, robot B at +y)
    +z     = up, floor at z = 0

Every number that comes from the drawing or the user is in LAYOUT; guesses are marked GUESS.
"""
import pathlib

import mujoco

HERE = pathlib.Path(__file__).parent
PIPER_XML = HERE / "agilex_piper" / "piper.xml"

LAYOUT = dict(
    tile_w=0.815,        # tile size across (y), drawing
    tile_d=0.865,        # tile size along (x), drawing
    arm_from_seam=0.23,  # seam -> arm base centre, drawing (user: 28 -> 23 cm). centre vs edge: unconfirmed
    arm_z=0.31,          # arm base height above the floor, user
    car_w=0.57,          # car width (y), drawing "57" (unconfirmed reading)
    car_l=0.56,          # car length (x), GUESS from drawing proportions
    tcp=0.16,            # link6 -> grasp point between the finger pads, GUESS from the mesh
    # Task-zone props, all GUESS until the user says where they go.
    basket=dict(dx=0.17, dy=0.13, size=(0.20, 0.30, 0.12), wall=0.004),   # offset from each arm, outer size
    can=dict(dx=0.10, dy=-0.14, r=0.033, h=0.115),
    ball=dict(dx=0.18, dy=-0.14, r=0.033),
)

ARMS = {"a": -LAYOUT["tile_w"] / 2, "b": LAYOUT["tile_w"] / 2}   # arm y = centre of each tile column


def arm_xy(name):
    return -LAYOUT["arm_from_seam"], ARMS[name]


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
        x = i * L["tile_d"]
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, 0, 0.0004], size=[0.003, 2 * L["tile_w"], 0.0004],
                    rgba=grout, **vis)
        y = i * L["tile_w"]
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, y, 0.0004], size=[2 * L["tile_d"], 0.003, 0.0004],
                    rgba=grout, **vis)
    # Task zone = the two hatched tiles (x 0..tile_d, both columns).
    wb.add_geom(name="task_zone", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[L["tile_d"] / 2, 0, 0.0003], size=[L["tile_d"] / 2 - 0.004, L["tile_w"] - 0.004, 0.0003],
                rgba=[1.0, 0.62, 0.2, 0.22], **vis)

    for name in ARMS:
        piper = mujoco.MjSpec.from_file(str(PIPER_XML))   # attach consumes the body, so one copy per arm
        piper.meshdir = str(PIPER_XML.parent / "assets")
        x, y = arm_xy(name)
        # Car: white body under the arm, front edge on the seam (x = 0), top at the arm base height.
        car = wb.add_body(name=f"car_{name}", pos=[-L["car_l"] / 2, y, 0])
        car.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[L["car_l"] / 2, L["car_w"] / 2, L["arm_z"] / 2],
                     pos=[0, 0, L["arm_z"] / 2], rgba=[0.93, 0.93, 0.92, 1])
        for sx in (-1, 1):   # wheels, look only
            for sy in (-1, 1):
                car.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.075, 0.03],
                             pos=[sx * (L["car_l"] / 2 - 0.09), sy * (L["car_w"] / 2 + 0.03), 0.075],
                             quat=[0.7071068, 0.7071068, 0, 0], rgba=[0.1, 0.1, 0.1, 1], **vis)
        # Arm: PIPER facing +x (its joint1 = 0 points along its own +x).
        frame = wb.add_frame(pos=[x, y, L["arm_z"]])
        arm = frame.attach_body(piper.body("base_link"), f"{name}/", "")
        arm.name = f"{name}/base_link"
        link6 = spec.body(f"{name}/link6")
        link6.add_site(name=f"{name}/tcp", pos=[0, 0, L["tcp"]], size=[0.008], rgba=[0, 0.6, 1, 1], group=1)

        # Basket (clear plastic bin): open box of 5 walls, fixed for now.
        b = L["basket"]
        bx, by = x + L["arm_from_seam"] + b["dx"], y + b["dy"]
        basket = wb.add_body(name=f"basket_{name}", pos=[bx, by, 0])
        hx, hy, hz, t = b["size"][0] / 2, b["size"][1] / 2, b["size"][2] / 2, b["wall"] / 2
        clear = [0.75, 0.88, 0.95, 0.35]
        basket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, t], pos=[0, 0, t], rgba=clear)
        for sx in (-1, 1):
            basket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[t, hy, hz], pos=[sx * (hx - t), 0, hz], rgba=clear)
        for sy in (-1, 1):
            basket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, t, hz], pos=[0, sy * (hy - t), hz], rgba=clear)

        # Objects to move: a can and a tennis ball on the floor beside the basket.
        c = L["can"]
        can = wb.add_body(name=f"can_{name}", pos=[x + L["arm_from_seam"] + c["dx"], y + c["dy"], c["h"] / 2])
        can.add_freejoint()
        can.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[c["r"], c["h"] / 2], mass=0.03,
                     rgba=[0.75, 0.1, 0.1, 1])
        ba = L["ball"]
        ball = wb.add_body(name=f"ball_{name}", pos=[x + L["arm_from_seam"] + ba["dx"], y + ba["dy"], ba["r"]])
        ball.add_freejoint()
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[ba["r"]], mass=0.058, rgba=[0.8, 0.95, 0.2, 1])

    # Cameras.
    wb.add_camera(name="top", pos=[0.05, 0, 3.0], quat=[0.7071068, 0, 0, 0.7071068], fovy=45)
    wb.add_camera(name="overview", pos=[1.9, -1.5, 1.4], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                  targetbody="world", fovy=45)
    return spec


def home_qpos(m):
    """Both arms at the Menagerie 'home' key, objects where they were placed."""
    d = mujoco.MjData(m)
    for name in ARMS:
        for j, v in zip(range(1, 7), [0, 1.57, -1.3485, 0, 0, 0]):
            d.joint(f"{name}/joint{j}").qpos = v
    mujoco.mj_forward(m, d)
    return d


def main():
    spec = build()
    m = spec.compile()
    xml = spec.to_xml()
    # Mesh paths: point at the Menagerie asset folder relative to this file.
    out = HERE / "scene.xml"
    out.write_text(xml.replace(str(PIPER_XML.parent / "assets"), "agilex_piper/assets"))
    print("wrote", out, "| bodies", m.nbody, "| dof", m.nv, "| actuators", m.nu)


if __name__ == "__main__":
    main()

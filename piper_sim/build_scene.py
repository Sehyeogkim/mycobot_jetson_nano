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
TEXTURES = HERE / "textures"          # made by make_textures.py (procedural, CC0)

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

# Rendering look only. Nothing here moves a body, a camera or changes physics.
RENDER = dict(
    msaa=8,                   # offscreen anti-aliasing samples (visual.quality.offsamples)
    shadowsize=4096,          # shadow-map size; 2048 is faster, 8192 sharper
    floor_reflectance=0.0,    # 0.04 gives polished-terrazzo sheen but adds ~4 ms per camera frame (mirror pass)
    room=(4.0, 4.0, 3.3),     # half size x, y and height of the room (walls, ceiling). GUESS, not measured
    # Ceiling lamps (x, y): spot lights pointing down; the first `shadow_lights` cast shadows.
    lamps=[(-0.9, -0.5), (0.9, -0.5), (0.0, 1.4), (-2.5, 1.0), (2.5, 1.0)],
    shadow_lights=2,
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


def uv_cylinder(r, h, n=48):
    """Closed cylinder mesh along z with texture coords: side u = angle, v 0.08..0.92; lids map to v = 0.97."""
    vert, uv, face = [], [], []
    for i in range(n + 1):                                   # side, seam duplicated at u = 1
        a = 2 * np.pi * i / n
        for z, v in ((-h / 2, 0.08), (h / 2, 0.92)):
            vert.append([r * np.cos(a), r * np.sin(a), z])
            uv.append([i / n, v])
    for i in range(n):
        b0, t0, b1, t1 = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        face += [[b0, b1, t1], [b0, t1, t0]]
    for z, sign in ((-h / 2, -1), (h / 2, 1)):               # lids: own vertices so normals stay flat
        c = len(vert)
        vert.append([0, 0, z])
        uv.append([0.5, 0.97])
        for i in range(n):
            a = 2 * np.pi * i / n
            vert.append([r * np.cos(a), r * np.sin(a), z])
            uv.append([0.5, 0.97])
        for i in range(n):
            a, b = c + 1 + i, c + 1 + (i + 1) % n
            face.append([c, a, b] if sign > 0 else [c, b, a])
    return vert, uv, face


def uv_sphere(r, nu=48, nv=24):
    """UV sphere with equirectangular texture coords (u = longitude, v = latitude, v = 0 at the south pole)."""
    vert, uv, face = [], [], []
    for j in range(nv + 1):
        lat = -np.pi / 2 + np.pi * j / nv
        for i in range(nu + 1):
            lon = 2 * np.pi * i / nu
            vert.append([r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * np.sin(lat)])
            uv.append([i / nu, j / nv])
    for j in range(nv):
        for i in range(nu):
            a, b = j * (nu + 1) + i, (j + 1) * (nu + 1) + i
            if j > 0:
                face.append([a, a + 1, b + 1])
            if j < nv - 1:
                face.append([a, b + 1, b])
    return vert, uv, face


def add_uv_mesh(spec, name, data):
    vert, uv, face = data
    mesh = spec.add_mesh(name=name)
    mesh.uservert = np.asarray(vert, float).flatten().tolist()
    mesh.usertexcoord = np.asarray(uv, float).flatten().tolist()
    mesh.userface = np.asarray(face, int).flatten().tolist()
    mesh.userfacetexcoord = np.asarray(face, int).flatten().tolist()
    return mesh


def add_textured_material(spec, name, file, **kw):
    """Material with a PNG from piper_sim/textures (made by make_textures.py)."""
    spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=f"{name if file is None else file}.png")
    mat = spec.add_material(name=name, **kw)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    return mat


def add_room(spec, vis):
    """Walls, ceiling with lamp panels, a window and the lights. Planes face inward, so from outside the room
    (e.g. the viewer's free camera zoomed far out) the walls are not drawn and do not block the view."""
    wb = spec.worldbody
    rx, ry, rz = RENDER["room"]
    P = mujoco.mjtGeom.mjGEOM_PLANE
    B = mujoco.mjtGeom.mjGEOM_BOX
    # plane z axis = its visible side
    walls = {"wall_xn": ([-rx, 0, rz / 2], [0.7071068, 0, 0.7071068, 0], [rz / 2, ry, 0.05]),
             "wall_xp": ([rx, 0, rz / 2], [0.7071068, 0, -0.7071068, 0], [rz / 2, ry, 0.05]),
             "wall_yn": ([0, -ry, rz / 2], [0.7071068, -0.7071068, 0, 0], [rx, rz / 2, 0.05]),
             "wall_yp": ([0, ry, rz / 2], [0.7071068, 0.7071068, 0, 0], [rx, rz / 2, 0.05])}
    for name, (pos, quat, size) in walls.items():
        wb.add_geom(name=name, type=P, pos=pos, quat=quat, size=size, material="wall", **vis)
    wb.add_geom(name="ceiling", type=P, pos=[0, 0, rz], quat=[0, 1, 0, 0], size=[rx, ry, 0.05], material="wall",
                **vis)
    for x, y in ((-rx, 0), (rx, 0)):                          # baseboards
        wb.add_geom(type=B, pos=[x - np.sign(x) * 0.006, y, 0.05], size=[0.006, ry, 0.05], material="baseboard",
                    **vis)
    for x, y in ((0, -ry), (0, ry)):
        wb.add_geom(type=B, pos=[x, y - np.sign(y) * 0.006, 0.05], size=[rx, 0.006, 0.05], material="baseboard",
                    **vis)
    # window on the -x wall: bright pane in a dark frame
    wb.add_geom(type=B, pos=[-rx + 0.01, 0.6, 1.5], size=[0.01, 1.1, 0.65], material="dark_metal", **vis)
    wb.add_geom(type=B, pos=[-rx + 0.021, 0.6, 1.5], size=[0.001, 1.05, 0.6], material="window", **vis)

    for i, (x, y) in enumerate(RENDER["lamps"]):
        wb.add_geom(type=B, pos=[x, y, rz - 0.01], size=[0.30, 0.30, 0.01], material="lamp", **vis)
        shadow = i < RENDER["shadow_lights"]
        wb.add_light(name=f"lamp{i}", type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=[x, y, rz - 0.05], dir=[0, 0, -1],
                     cutoff=70, exponent=1, diffuse=[0.36, 0.35, 0.34] if shadow else [0.14, 0.14, 0.13],
                     specular=[0.15, 0.15, 0.15], ambient=[0.02, 0.02, 0.02], castshadow=shadow,
                     bulbradius=0.25)
    # daylight through the window: soft directional fill from -x, slightly cool
    wb.add_light(name="window_fill", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[-rx + 0.5, 0.6, 1.5],
                 dir=[1, -0.2, -0.45], diffuse=[0.16, 0.17, 0.19], specular=[0, 0, 0], castshadow=False)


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
    spec.stat.center = [0.0, 0.0, 0.3]
    spec.stat.extent = 1.6
    spec.texturedir = str(TEXTURES)

    # ---- Look (none of this changes physics, layout or camera poses). See README "Rendering".
    R = RENDER
    spec.visual.quality.offsamples = R["msaa"]          # anti-aliasing for offscreen renders
    spec.visual.quality.shadowsize = R["shadowsize"]    # shadow-map resolution
    spec.visual.headlight.ambient = [0.12, 0.12, 0.12]  # most light now comes from the room lights below
    spec.visual.headlight.diffuse = [0.12, 0.12, 0.12]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.rgba.haze = [0.80, 0.81, 0.82, 1]
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.85, 0.87, 0.90], rgb2=[0.55, 0.57, 0.60], width=256, height=1536)

    add_textured_material(spec, "terrazzo", None, texrepeat=[2.5, 2.5], texuniform=True,
                          specular=0.25, shininess=0.4, reflectance=R["floor_reflectance"])
    add_textured_material(spec, "wall", None, texrepeat=[0.5, 0.5], texuniform=True, specular=0.05)
    add_textured_material(spec, "car_plastic", None, texrepeat=[2, 2], texuniform=True, specular=0.35,
                          shininess=0.45)
    add_textured_material(spec, "rubber", None, texrepeat=[8, 8], texuniform=True, specular=0.1, shininess=0.1)
    add_textured_material(spec, "can_label", None, specular=0.6, shininess=0.7)
    add_textured_material(spec, "tennis_ball", None, specular=0.05, shininess=0.05)
    spec.add_material(name="basket_plastic", rgba=[0.82, 0.91, 0.97, 0.38], specular=0.8, shininess=0.9)
    spec.add_material(name="basket_rim", rgba=[0.78, 0.88, 0.95, 0.6], specular=0.8, shininess=0.9)
    spec.add_material(name="dark_metal", rgba=[0.16, 0.17, 0.18, 1], specular=0.5, shininess=0.6)
    spec.add_material(name="deck", rgba=[0.72, 0.73, 0.74, 1], specular=0.5, shininess=0.5)
    spec.add_material(name="hub", rgba=[0.55, 0.56, 0.58, 1], specular=0.6, shininess=0.6)
    spec.add_material(name="baseboard", rgba=[0.32, 0.32, 0.33, 1], specular=0.2)
    spec.add_material(name="lamp", rgba=[1, 0.98, 0.94, 1], emission=1.0)
    spec.add_material(name="window", rgba=[0.80, 0.88, 0.97, 1], emission=0.9)
    spec.add_material(name="led", rgba=[0.3, 0.75, 1.0, 1], emission=0.8)

    add_uv_mesh(spec, "can_mesh", uv_cylinder(L["can"]["r"], L["can"]["h"]))
    add_uv_mesh(spec, "ball_mesh", uv_sphere(L["ball"]["r"]))

    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[R["room"][0], R["room"][1], 0.05],
                material="terrazzo")
    vis = dict(contype=0, conaffinity=0, group=1, density=0)   # look only: no contacts, no mass
    add_room(spec, vis)

    # Grout lines on the same tile grid as the drawing, over the whole room floor.
    grout = [0.35, 0.33, 0.30, 1]
    nx, ny = int(R["room"][0] / L["tile_w"]) + 1, int(R["room"][1] / L["tile_d"]) + 1
    for i in range(-nx, nx + 1):
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[i * L["tile_w"], 0, 0.0004],
                    size=[0.003, R["room"][1], 0.0004], rgba=grout, **vis)
    for i in range(-ny, ny + 1):
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, i * L["tile_d"], 0.0004],
                    size=[R["room"][0], 0.003, 0.0004], rgba=grout, **vis)
    # Task zone = the two hatched tiles (y from 0 down to -tile_d, both columns).
    wb.add_geom(name="task_zone", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0, -L["tile_d"] / 2, 0.0003], size=[L["tile_w"] - 0.004, L["tile_d"] / 2 - 0.004, 0.0003],
                rgba=[1.0, 0.62, 0.2, 0.22], **vis)

    for name, x in ARMS.items():
        # Car: white body under the arm, front edge on the seam (y = 0), top at the arm base height.
        car = wb.add_body(name=f"car_{name}", pos=[x, L["car_l"] / 2, 0])
        hw, hl, hh = L["car_w"] / 2, L["car_l"] / 2, L["arm_z"] / 2
        car.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hw, hl, hh], pos=[0, 0, hh], material="car_plastic")
        # Look-only trim (GUESS, the real WeGo body is not modelled): bumper band, aluminium top deck, front LED bar.
        car.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hw + 0.0015, hl + 0.0015, 0.02], pos=[0, 0, 0.08],
                     material="rubber", **vis)
        car.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hw - 0.004, hl - 0.004, 0.0015],
                     pos=[0, 0, L["arm_z"] + 0.0005], material="deck", **vis)
        car.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.12, 0.002, 0.006], pos=[0, -hl - 0.002, 0.22],
                     material="led", **vis)
        for sx in (-1, 1):   # wheels, look only
            for sy in (-1, 1):
                wpos = [sx * (hw + 0.03), sy * (hl - 0.09), 0.075]
                car.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.075, 0.03], pos=wpos,
                             quat=[0.7071068, 0, 0.7071068, 0], material="rubber", **vis)
                car.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.04, 0.0305], pos=wpos,
                             quat=[0.7071068, 0, 0.7071068, 0], material="hub", **vis)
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
        # The floor plate must stay this body's first geom (sim_env.in_basket reads its size).
        basket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, t], pos=[0, 0, t], material="basket_plastic")
        for sx in (-1, 1):
            basket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[t, hy, hz], pos=[sx * (hx - t), 0, hz],
                            material="basket_plastic")
        for sy in (-1, 1):
            basket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, t, hz], pos=[0, sy * (hy - t), hz],
                            material="basket_plastic")
        lip = t + 0.0002     # look-only rim band on the wall tops, same footprint as the walls: hides nothing new
        for sx in (-1, 1):
            basket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[lip, hy, 0.004],
                            pos=[sx * (hx - lip), 0, 2 * hz - 0.004], material="basket_rim", **vis)
        for sy in (-1, 1):
            basket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, lip, 0.004],
                            pos=[0, sy * (hy - lip), 2 * hz - 0.004], material="basket_rim", **vis)

        # Objects to move: a can and a tennis ball on the floor beside the basket.
        # Physics uses the same primitive geoms as before, moved to geom group 3 (hidden in renders); what the
        # cameras see is a massless textured mesh of the same size in group 1.
        grip = dict(condim=4, friction=[1.2, 0.02, 0.001])
        hidden = dict(group=3, rgba=[0.5, 0.5, 0.5, 1])
        look = dict(contype=0, conaffinity=0, group=1, density=0)
        c = L["can"]
        can = wb.add_body(name=f"can_{name}", pos=[x + c["dx"], c["y"], c["h"] / 2])
        can.add_freejoint()
        can.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[c["r"], c["h"] / 2], mass=0.03, **grip, **hidden)
        can.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="can_mesh", material="can_label", **look)
        ba = L["ball"]
        ball = wb.add_body(name=f"ball_{name}", pos=[x + ba["dx"], ba["y"], ba["r"]])
        ball.add_freejoint()
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[ba["r"]], mass=0.058, **grip, **hidden)
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="ball_mesh", material="tennis_ball", **look)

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
    xml = xml.replace(str(PIPER_XML.parent / "assets"), "agilex_piper/assets").replace(str(TEXTURES), "textures")
    out.write_text(xml)
    print("wrote", out, "| bodies", m.nbody, "| dof", m.nv, "| actuators", m.nu, "| cameras", m.ncam)


if __name__ == "__main__":
    main()

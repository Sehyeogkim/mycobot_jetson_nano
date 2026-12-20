"""Task 1 (NOR-205): put the tennis ball into the cardboard box and close the box.

    .venv/bin/python piper_sim/tasks/box_ball.py run --seed 0 -v                  # one episode, print phases
    .venv/bin/python piper_sim/tasks/box_ball.py run --seed 0 --video piper_sim/renders/box_ball.mp4
    .venv/bin/python piper_sim/tasks/box_ball.py eval --episodes 20               # 20 randomised seeds
    .venv/bin/python piper_sim/tasks/box_ball.py scene                            # write tasks/box_ball_scene.xml

Box: one full-width lid on a hinge along the box's +y top edge (the edge nearest the arms), like a mailer / shoe
box. Why one lid and not 2-4 flaps: the PIPER has a parallel gripper and our IK keeps it pointing down, so it can
push but not hold one flap down while folding the next; 4-flap boxes also need the flaps closed in order (the
second pair goes over the first) and real flaps spring back open. A single lid only has to be pushed past
vertical, then gravity closes it and one press seats it. That is something a PIPER can really do.

Roles: arm A picks the ball and drops it into the box; arm B waits for A to let go, then pushes the lid shut and
presses it. The box sits between the two cars, the only place both arms can reach (each arm reaches ~0.5 m from
its base with the gripper down).

Units: metres, radians. Box frame: origin at the centre of the box's footprint on the floor, +z up, the hinge is
on the +y edge, so the open lid stands up on the side nearest the arms (toward +y) and closes toward -y.
"""
import argparse
import json
import pathlib
import sys

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from base import (ARMS, Task, TaskEnv, WaypointArm, evaluate, run_episode, set_free_pose)  # noqa: E402
import box_textures  # noqa: E402
import build_scene  # noqa: E402
from policy import GRIP_CLOSED, GRIP_OPEN, ArmIK, Policy  # noqa: E402

BOX = dict(
    inner=(0.16, 0.14, 0.10),   # inside x, y, height. GUESS: a small mailer box that fits a ball of r 3 cm
    wall=0.004,                 # single-wall corrugated board is 3-5 mm. GUESS 4 mm
    lid_t=0.004,                # lid thickness, same board
    mass=0.055,                 # box without lid, ~0.6 kg/m2 board x 0.09 m2. GUESS
    lid_mass=0.015,             # GUESS (same board, 0.17 x 0.15 m)
    friction=0.5,               # board on terrazzo. GUESS
    pos=(-0.04, -0.07),         # box centre on the floor (x, y): between the cars, within both arms' reach. GUESS
    jitter=(0.02, 0.02, 0.15),  # random x, y (m) and yaw (rad) per seed
    lid_open=2.0,               # lid rests open against a stop at 115 deg (past vertical, so it stays open)
    hinge_damping=0.005,        # N m s/rad: a cardboard crease is draggy. GUESS (last ~30 deg fall in ~0.25 s)
    hinge_friction=0.002,       # N m, GUESS
    closed_deg=8.0,             # success: hinge angle below this. The lid rests at ~0 deg on the walls
)
BALL = dict(
    r=build_scene.LAYOUT["ball"]["r"],   # same ball as the basket task (r 3.0 cm; a real tennis ball is 3.3 cm)
    mass=0.058,
    x=(-0.50, -0.32), y=(-0.22, -0.06),  # random start within ~0.45 m of arm A's base, clear of the box. GUESS
)


# Box-scene look settings. Only this task's scene uses them; scene.xml and the basket task look the same as before.
REALISTIC = True   # False = physics-only look (flat brown boxes, the shared scene's lighting); for comparisons

# Target lab is unknown (a university lab: LED ceiling panels likely). Every lighting value is a GUESS.
SCENE_LOOK = dict(
    hide_task_zone=True,          # the orange task-zone tint is a planning marker, not a real floor colour
    # One 60 x 60 cm LED panel straight above the work area casts the shadows. Its shadow map only has to cover
    # the work area (shadowscale), so shadows inside the box and under the lid are sharp-edged but soft (bulb).
    # It sits up and behind the work area (over the gap between the cars), so the box, the open lid and the arms
    # throw soft shadows forward, where cam3 and the wrist cameras can see them.
    panel=dict(pos=(0.6, 0.5), aim=(-0.15, -0.15), diffuse=0.24, bulbradius=0.30),
    shadowscale=0.25,             # spot-shadow frustum = cutoff x this: 17.5 deg, about +-1 m around the aim point
    room_shadow_lamps="off",      # the two room lamps over the zone still light it, but stop casting shadows
    room_lamp_diffuse=0.12,       # was 0.36 each. With the task-zone tint gone the bare floor clipped (79% of
    ambient=0.10,                 # cam3 pixels at 255); these three levels give 0.9% clipped, floor ~205/255
                                  # (headlight ambient, was 0.12; stands in for bounce light off walls/ceiling)
)


def apply_scene_look(spec):
    S = SCENE_LOOK
    if S["hide_task_zone"]:
        spec.delete(spec.geom("task_zone"))
    rz = build_scene.RENDER["room"][2]
    px, py = S["panel"]["pos"]
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[px, py, rz - 0.01], size=[0.30, 0.30, 0.01],
                            material="lamp", **LOOK)
    dif = S["panel"]["diffuse"]
    aim = np.array([*S["panel"]["aim"], 0.0]) - [px, py, rz - 0.05]
    spec.worldbody.add_light(name="lab_panel", type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=[px, py, rz - 0.05],
                             dir=(aim / np.linalg.norm(aim)).tolist(), cutoff=70, exponent=1, diffuse=[dif, dif * 0.98, dif * 0.95],
                             specular=[0.12, 0.12, 0.12], ambient=[0, 0, 0], castshadow=True,
                             bulbradius=S["panel"]["bulbradius"])
    spec.visual.map.shadowscale = S["shadowscale"]
    for i in range(build_scene.RENDER["shadow_lights"]):
        lamp = spec.light(f"lamp{i}")
        if S["room_shadow_lamps"] == "off":
            lamp.castshadow = False
        d = S["room_lamp_diffuse"]
        lamp.diffuse = [d, d * 0.97, d * 0.94]
    spec.visual.headlight.ambient = [S["ambient"]] * 3


# ---- look only (no contacts, no mass). Reusable for any cardboard prop: panels with kraft faces and corrugated
# cut edges, rounded folds, tape. Textures come from box_textures.py.
LOOK = dict(contype=0, conaffinity=0, group=1, density=0)


def add_cardboard_materials(spec):
    for name in ("kraft", "flute_edge", "tape"):
        spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=f"{name}.png")
    def mat(name, tex, **kw):                                                            # noqa: E306
        m = spec.add_material(name=name, **kw)
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex
    # Paper is matte: low specular so ceiling lamps don't blow out the cardboard.
    mat("kraft", "kraft", specular=0.06, shininess=0.08)
    mat("kraft_fold", "kraft", specular=0.06, shininess=0.08, rgba=[0.93, 0.93, 0.93, 1],   # slightly darker crease
        texuniform=True, texrepeat=[1 / box_textures.KRAFT_M, 1 / box_textures.KRAFT_M])
    mat("flute_edge", "flute_edge", specular=0.02, shininess=0.02)
    mat("tape", "tape", specular=0.6, shininess=0.8, rgba=[1, 1, 1, 0.85], texuniform=True,
        texrepeat=[1 / box_textures.TAPE_M, 1 / box_textures.TAPE_M])


def panel_meshes(spec, name, half, rng):
    """Two meshes for a board panel centred at the origin with half sizes `half`: the two big faces (kraft, UVs in
    metres / KRAFT_M, random offset so panels don't repeat in step) and the four thin cut edges (corrugation)."""
    half = np.asarray(half, float)
    thin = int(np.argmin(half))
    a, b = [i for i in range(3) if i != thin]
    off = rng.random(2)
    faces = dict(v=[], uv=[], f=[])
    edges = dict(v=[], uv=[], f=[])

    def quad(dst, centre, t1, t2, uvf):
        n = np.zeros(3)
        n[np.argmax(np.abs(centre))] = np.sign(centre[np.argmax(np.abs(centre))])        # outward normal
        if np.dot(np.cross(t1, t2), n) < 0:
            t1, t2 = t2, t1
        k = len(dst["v"])
        for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = centre + s1 * t1 + s2 * t2
            dst["v"].append(p)
            dst["uv"].append(uvf(p))
        dst["f"] += [[k, k + 1, k + 2], [k, k + 2, k + 3]]

    def ax(i, length):
        e = np.zeros(3)
        e[i] = length
        return e
    K, E = box_textures.KRAFT_M, box_textures.EDGE_M
    for sgn in (-1, 1):                                            # big faces
        quad(faces, ax(thin, sgn * half[thin]), ax(a, half[a]), ax(b, half[b]),
             lambda p: [p[a] / K + off[0], p[b] / K + off[1]])
    for side, along in ((a, b), (b, a)):                           # cut edges
        for sgn in (-1, 1):
            quad(edges, ax(side, sgn * half[side]), ax(along, half[along]), ax(thin, half[thin]),
                 lambda p, along=along: [p[along] / E + off[0], (p[thin] + half[thin]) / (2 * half[thin])])
    out = []
    for suffix, dat in (("face", faces), ("edge", edges)):
        m = spec.add_mesh(name=f"{name}_{suffix}")
        m.uservert = np.asarray(dat["v"]).flatten().tolist()
        m.usertexcoord = np.asarray(dat["uv"]).flatten().tolist()
        m.userface = np.asarray(dat["f"], int).flatten().tolist()
        m.userfacetexcoord = np.asarray(dat["f"], int).flatten().tolist()
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL        # open surface; look only, no mass anyway
        out.append(m.name)
    return out


def add_panel(spec, body, name, pos, half, rng):
    face, edge = panel_meshes(spec, name, half, rng)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=face, material="kraft", pos=pos, **LOOK)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=edge, material="flute_edge", pos=pos, **LOOK)


def add_box_look(spec, box, lid, ox, oy, oh, t, lt):
    """Cardboard look for the box: panels stop short of the corners, which are rounded folds (cylinders), as on a
    real folded box. The back wall's top is the fold into the lid. Packing tape runs up both x ends."""
    rng = np.random.default_rng(1)
    ih = oh - t
    C = mujoco.mjtGeom.mjGEOM_CYLINDER
    add_panel(spec, box, "box_v_floor", [0, 0, t / 2], [ox - t, oy - t, t / 2], rng)
    for sx in (-1, 1):
        add_panel(spec, box, f"box_v_wx{sx}", [sx * (ox - t / 2), 0, t + ih / 2], [t / 2, oy - t, ih / 2], rng)
    add_panel(spec, box, "box_v_wyn", [0, -(oy - t / 2), t + ih / 2], [ox - t, t / 2, ih / 2], rng)
    add_panel(spec, box, "box_v_wyp", [0, oy - t / 2, t + ih / 2 - t / 4], [ox - t, t / 2, ih / 2 - t / 4], rng)
    for sx in (-1, 1):                                              # vertical corner folds
        for sy in (-1, 1):
            box.add_geom(type=C, size=[t, oh / 2], pos=[sx * (ox - t), sy * (oy - t), oh / 2],
                         material="kraft_fold", **LOOK)
    for sx in (-1, 1):                                              # bottom folds along y and x
        box.add_geom(type=C, size=[t, oy - t], pos=[sx * (ox - t), 0, t], quat=[0.7071068, 0.7071068, 0, 0],
                     material="kraft_fold", **LOOK)
    for sy in (-1, 1):
        box.add_geom(type=C, size=[t, ox - t], pos=[0, sy * (oy - t), t], quat=[0.7071068, 0, 0.7071068, 0],
                     material="kraft_fold", **LOOK)
    # hinge crease: the back wall bends over into the lid
    box.add_geom(type=C, size=[t / 2, ox], pos=[0, oy - t / 2, oh - t / 2], quat=[0.7071068, 0, 0.7071068, 0],
                 material="kraft_fold", **LOOK)
    add_panel(spec, lid, "box_v_lid", [0, -oy - t / 4, lt / 2], [ox, oy - t / 4, lt / 2], rng)
    for sx in (-1, 1):                                              # tape up both ends, over the corner joints
        box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0003, 0.024, oh / 2],
                     pos=[sx * (ox + 0.0003), 0, oh / 2], material="tape", **LOOK)


class BoxBallTask(Task):
    name = "box_ball"
    objects = ("ball", "box", "box_lid")
    episode_seconds = 40.0

    # ---- scene hook
    def build(self, spec):
        B, R = BOX, BALL
        ix, iy, ih = B["inner"]
        t = B["wall"]
        ox, oy, oh = ix / 2 + t, iy / 2 + t, ih + t                  # outer half x, half y, full height
        wb = spec.worldbody
        if REALISTIC:
            add_cardboard_materials(spec)
            apply_scene_look(spec)
        else:
            spec.add_material(name="board_flat", rgba=[0.66, 0.50, 0.33, 1], specular=0.05, shininess=0.05)

        box = wb.add_body(name="box", pos=[B["pos"][0], B["pos"][1], 0])
        box.add_freejoint(name="box_free")
        # Physics: plain boxes, hidden (group 3). What cameras see is the look-only geometry added below.
        board = dict(friction=[B["friction"], 0.01, 0.001], condim=3,
                     **(dict(group=3, rgba=[0.6, 0.45, 0.3, 1]) if REALISTIC else dict(material="board_flat")))
        wall_m = B["mass"] / 5
        G = mujoco.mjtGeom.mjGEOM_BOX
        box.add_geom(name="box_floor", type=G, size=[ox, oy, t / 2], pos=[0, 0, t / 2], mass=wall_m, **board)
        for name, sx in (("box_wall_xn", -1), ("box_wall_xp", 1)):
            box.add_geom(name=name, type=G, size=[t / 2, oy, ih / 2], pos=[sx * (ox - t / 2), 0, t + ih / 2],
                         mass=wall_m, **board)
        for name, sy in (("box_wall_yn", -1), ("box_wall_yp", 1)):
            box.add_geom(name=name, type=G, size=[ox - t, t / 2, ih / 2], pos=[0, sy * (oy - t / 2), t + ih / 2],
                         mass=wall_m, **board)
        # Lid: body on the hinge line (top of the +y wall, outer edge). Closed, the plate runs toward -y over the box.
        lid = box.add_body(name="box_lid", pos=[0, oy, oh])
        lid.add_joint(name="lid_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[-1, 0, 0],
                      range=[0, B["lid_open"]], damping=B["hinge_damping"], frictionloss=B["hinge_friction"],
                      armature=1e-5)
        lid.add_geom(name="box_lid_plate", type=G, size=[ox, oy, B["lid_t"] / 2], pos=[0, -oy, B["lid_t"] / 2],
                     mass=B["lid_mass"], **board)
        if REALISTIC:
            add_box_look(spec, box, lid, ox, oy, oh, t, B["lid_t"])
        # The lid is the box's child, and MuJoCo skips parent-child contacts, so the lid would fall through the
        # walls. Explicit pairs let it rest on them.
        for w in ("box_wall_xn", "box_wall_xp", "box_wall_yn", "box_wall_yp"):
            spec.add_pair(geomname1="box_lid_plate", geomname2=w, condim=3, friction=[0.5, 0.5, 0.01, 0.001, 0.001])

        ball = wb.add_body(name="ball", pos=[-0.45, -0.2, R["r"]])
        ball.add_freejoint(name="ball_free")
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[R["r"]], mass=R["mass"], condim=4,
                      friction=[1.2, 0.02, 0.001], group=3, rgba=[0.5, 0.5, 0.5, 1])
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="ball_mesh", material="tennis_ball",
                      contype=0, conaffinity=0, group=1, density=0)
        return spec

    # ---- per-seed layout
    def randomize(self, m, d, rng):
        jx, jy, jyaw = BOX["jitter"]
        bx = BOX["pos"][0] + rng.uniform(-jx, jx)
        by = BOX["pos"][1] + rng.uniform(-jy, jy)
        set_free_pose(m, d, "box", [bx, by, 0.0], rng.uniform(-jyaw, jyaw))
        d.joint("lid_hinge").qpos = BOX["lid_open"]
        set_free_pose(m, d, "ball", [rng.uniform(*BALL["x"]), rng.uniform(*BALL["y"]), BALL["r"]])

    def extra_obs(self, m, d):
        return {"lid": float(d.joint("lid_hinge").qpos[0])}

    # ---- success check (ground truth)
    def ball_in_box(self, m, d):
        """Ball centre inside the box's inner volume (box frame), so it is in, not on a wall or on the lid."""
        ix, iy, ih = BOX["inner"]
        p = d.body("box").xmat.reshape(3, 3).T @ (d.body("ball").xpos - d.body("box").xpos)
        inside = abs(p[0]) < ix / 2 and abs(p[1]) < iy / 2 and BOX["wall"] < p[2] < BOX["wall"] + ih
        return bool(inside), p

    def lid_angle_deg(self, m, d):
        return float(np.degrees(d.joint("lid_hinge").qpos[0]))

    def success(self, m, d):
        inside, p = self.ball_in_box(m, d)
        lid = self.lid_angle_deg(m, d)
        closed = lid < BOX["closed_deg"]
        return inside and closed, {"ball_in_box": inside, "lid_closed": closed, "lid_deg": round(lid, 1),
                                   "ball_in_box_frame_mm": [round(v * 1000, 1) for v in p]}

    def policy(self):
        return BoxBallPolicy(self)


class BoxBallPolicy(Policy):
    """Scripted, privileged (reads true ball / box / lid poses). A: pick ball -> drop in box -> home.
    B: wait for A to release and rise -> push the lid along an arc about the hinge -> press -> home."""
    name = "scripted box+ball"
    ABOVE = 0.12            # approach height above the grasp point
    CARRY_Z = 0.22          # travel height for the ball (clears the 10.4 cm rim; higher loses reach)
    DROP_CLEAR = 0.04       # ball bottom this far above the rim when released
    PUSH_S = 0.75           # push point along the lid, as a fraction of its length from the hinge
    PUSH_OFF = 0.012        # tcp offset from the lid's outer face while pushing (finger half-depth, roughly)
    PUSH_SPEED = 0.10       # m/s along the push arc
    SAFE_Z = 0.36           # tcp height that clears the car tops (0.31 m) with the fingers
    PUSH_X = 0.05           # push / press this far along the hinge toward arm B (box +x): keeps B within reach

    def __init__(self, task):
        self.task = task
        self.finished = False

    def reset(self, model, data):
        self.m = model
        self.arms = {}
        for arm in ARMS:
            ik = ArmIK(model, arm)
            self.arms[arm] = WaypointArm(arm, ik, [data.qpos[a] for a in ik.qadr], data.site(f"{arm}/tcp").xpos)
        self.started = False
        self.finished = False

    # geometry from the live scene
    def _lid_frame(self, obs):
        """hinge point, u(theta) direction along the lid, n(theta) outer-face normal, for any theta; world frame."""
        pos, mat = obs["poses"]["box"]
        Rb = np.array(mat)
        ix, iy, ih = BOX["inner"]
        t = BOX["wall"]
        hinge = np.array(pos) + Rb @ [0, iy / 2 + t, ih + t]
        ax = Rb[:, 0]                                                   # lid rotates about -x_box

        def u(th):                                                     # hinge -> lid free edge
            return Rb @ [0, -np.cos(th), np.sin(th)]

        def n(th):                                                     # outer (top-when-closed) face normal
            return Rb @ [0, np.sin(th), np.cos(th)]
        return hinge, u, n, ax

    def _plan_a(self, obs):
        p = np.array(obs["objects"]["ball"])
        grasp = np.array([p[0], p[1], max(p[2], 0.03)])
        box = np.array(obs["objects"]["box"])
        rim = BOX["inner"][2] + BOX["wall"]
        drop = np.array([box[0], box[1], rim + self.DROP_CLEAR + BALL["r"]])
        return [
            ("grip", GRIP_OPEN, "A: open"),
            ("move", grasp + [0, 0, self.ABOVE], "A: above ball"),
            ("move", grasp, "A: down"),
            ("grip", GRIP_CLOSED, "A: grip"),
            ("move", [grasp[0], grasp[1], self.CARRY_Z], "A: lift"),
            ("move", [drop[0], drop[1], self.CARRY_Z], "A: over box"),
            ("move", drop, "A: lower"),
            ("grip", GRIP_OPEN, "A: release"),
            ("wait", 0.4, "A: release"),
            ("move", [drop[0], drop[1], self.CARRY_Z], "A: up"),
            ("home", None, "A: home"),
        ]

    def _plan_b(self, obs):
        hinge, u, n, ax = self._lid_frame(obs)
        L = BOX["inner"][1] + 2 * BOX["wall"]
        s = self.PUSH_S * L
        th0 = float(obs["task"]["lid"])
        side = self.PUSH_X * ax
        pt = lambda th, off: hinge + side + s * u(th) + (BOX["lid_t"] + off) * n(th)   # noqa: E731
        start = pt(th0, self.PUSH_OFF + 0.03)                          # 3 cm off the face, then touch
        steps = []
        cur = self.arms["b"].cur if getattr(self, "arms", None) else None
        if cur is not None and cur[2] < self.SAFE_Z:
            # From a low start pose (e.g. teleop's READY, hand below the car tops) a straight line to the lid cuts
            # through the front corner of B's car. So: lift to SAFE_Z, travel level to above the lid, then descend
            # between the cars. From HOME (0.68 m) nothing is added: the Task 1 plan is unchanged.
            steps += [("move", [cur[0], cur[1], self.SAFE_Z], "B: lift clear of the car"),
                      ("move", [start[0], start[1], self.SAFE_Z], "B: over to the lid")]
        steps += [
            ("grip", GRIP_CLOSED, "B: close fingers (pusher)"),
            ("move", start + [0, 0, 0.10], "B: above lid"),
            ("move", start, "B: beside lid"),
            ("move", pt(th0, self.PUSH_OFF), "B: touch lid"),
        ]
        for th in np.linspace(th0, np.radians(15), 12)[1:]:            # sweep the lid over, about the hinge
            steps.append(("move", pt(th, self.PUSH_OFF), "B: push lid", self.PUSH_SPEED))
        mid = hinge + side + 0.5 * L * u(0.0)                          # middle of the closed lid, B's side
        press = mid + [0, 0, BOX["lid_t"] + 0.010]
        steps += [
            ("move", press + [0, 0, 0.03], "B: over lid"),
            ("move", press, "B: press", 0.05),
            ("wait", 0.5, "B: press"),
            ("move", press + [0, 0, 0.12], "B: retreat"),
            ("home", None, "B: home"),
        ]
        return steps

    def act(self, obs):
        A, B = self.arms["a"], self.arms["b"]
        if not self.started:
            A.plan = self._plan_a(obs)
            a_clear = lambda o: A.phase in ("A: up", "A: home", "done")   # noqa: E731
            B.plan = [("until", a_clear, "B: wait for A"), ("call", self._plan_b, "B: plan")]
            self.started = True
        obs = dict(obs)
        out = {arm: self.arms[arm].step(obs) for arm in ARMS}
        if A.done and B.done and not self.finished:
            self.finished, self.finished_at = True, obs["time"]
        return out

    def status(self):
        return " | ".join(self.arms[a].phase for a in ARMS)


TASK = BoxBallTask()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval", "scene"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--video")
    ap.add_argument("--sensor-fx", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    if a.cmd == "scene":
        print("wrote", TASK.write_scene(HERE / "box_ball_scene.xml"))
    elif a.cmd == "run":
        print(json.dumps(run_episode(TASK, a.seed, sensor_fx=a.sensor_fx, video=a.video, verbose=a.v)))
    else:
        evaluate(TASK, list(range(a.first_seed, a.first_seed + a.episodes)), sensor_fx=a.sensor_fx, out=a.out)


if __name__ == "__main__":
    main()

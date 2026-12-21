"""Task 2 (NOR-204): put an item into a clear plastic mailer bag and close the bag's fold-over flap.

    .venv/bin/python piper_sim/tasks/bag_pack.py run --seed 0 -v                  # one episode, print phases
    .venv/bin/python piper_sim/tasks/bag_pack.py run --seed 0 --video piper_sim/renders/bag_pack.mp4
    .venv/bin/python piper_sim/tasks/bag_pack.py eval --episodes 10               # randomised seeds
    .venv/bin/python piper_sim/tasks/bag_pack.py scene                            # write tasks/bag_pack_scene.xml
    .venv/bin/python piper_sim/tasks/bag_pack.py stills --seed 100                # renders/bag_pack_stills.jpg
    add --no-glue to run/eval to switch the flap weld fallback off (IPC adhesion only)

The bag is a MuJoCo flex (tasks/flexbag.py): two film panels sealed on three sides, open mouth, fold-over flap with
glue. Roles (scripted, privileged: reads true vertex / item positions):
  A pinches the front panel at the mouth and lifts it -> the mouth opens (and the bag slides ~4 cm toward the arms);
  B picks the item (a small kraft box), carries it high to a lane beside A's hand, comes down outside the mouth,
  slides it in under the lifted lip, lets go, backs out (planned from where the lip is at that moment);
  A lets go of the lip; A and B each pinch the flap near a corner, fold it over the mouth line together, press it a
  little past flat (taut), release.
Success (ground truth, BagPackTask.success): item between the two panels (front panel above it, back below) and
between the side seams where they are now; flap tip folded past the mouth and lying on the front panel for >= 70 %
of its interior vertices, 1 s after both arms let go.

Layout (GUESS, see README): the bag lies on a 10 cm riser board between the two cars. With the gripper pointing
down, the arms cannot reach a shared area at floor height (the elbow runs into its own car); at 10 cm they share a
strip around x = 0 and each reaches 15 cm in front of the cars on its own side.

Assists (disclosed in README): the grippers hold film with AttachPool (connect equalities, flexbag.py) instead of
friction, and the finger pads do not collide with film; the flap is held shut by the weld fallback (GLUE_FALLBACK).
The item box is held by friction only. Units: metres, radians.
"""
import argparse
import json
import os
import pathlib
import sys

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from base import ARMS, Task, TaskEnv, WaypointArm, base_spec, run_episode, set_free_pose  # noqa: E402
import box_ball  # noqa: E402   (reused: lab lighting look and kraft cardboard materials from Task 1)
import flexbag  # noqa: E402
from policy import ArmIK, GRIP_CLOSED, GRIP_OPEN, HOME, Policy  # noqa: E402

LOOK = dict(contype=0, conaffinity=0, group=1, density=0)
# Flap glue fallback (disclosed in README). IPC adhesion alone does not hold the folded flap: the film springs back,
# and the two pinch points leave the middle of the 22 cm tape strip bowed up 2-3 cm. So at the moment both arms press
# the flap, every flap-tip vertex that is folded over (past the mouth line) and within GLUE_REACH of the front panel
# is pulled onto the nearest front vertex by a soft weld and held there: what a hand running along the tape does
# (BagEnv.press_glue). --no-glue turns it off to see the adhesion-only result.
GLUE_FALLBACK = True
GLUE_REACH = 0.04                 # m: weld a folded-over flap-tip vertex only if it is this close to the front panel
GLUE_SOLREF = [0.05, 1.0]         # soft: the tip settles over ~0.1 s instead of snapping
PAD_BITS = 4                      # finger pads: collide with the item only
# Film-only collision shapes of the PIPER hand (NOR-209), fitted to the visual meshes. Without them the film passed
# through the fingers and the gripper plate (up to 17 mm), because the pads (item only) were the hand's only shapes
# below the wrist. contype flexbag.HAND_BITS, conaffinity 0: they touch the film and nothing else, no mass.
# link7 frame: y along the finger (root -0.0715 ... tip +0.005), z = closing axis (inner face at 0, body at z < 0),
# x across. Boxes stop 1.5 mm short of the inner face (= film radius) so film pinched between the pads fits.
# link8 is the mirror image in y.
FINGER_FILM_BOXES = (((0.0, -0.0608, -0.0132), (0.028, 0.0108, 0.0113)),      # root (wide)
                     ((0.0, -0.0375, -0.0100), (0.0205, 0.0125, 0.0085)),     # middle
                     ((0.0, -0.0100, -0.0058), (0.0150, 0.0150, 0.0043)))     # tip (to the very end, y = +0.005)
# link6 frame (tcp at z 0.12, fingers toward +z): the cross plate the fingers slide on, and the round housing
PLATE_FILM_BOX = ((-0.0048, 0.0, 0.0535), (0.0353, 0.0728, 0.0135))
TIP = 0.020                       # m: fingertip end below the tcp (gripper pointing down)
# Two modes (NOR-209), fixed when a task scene is built (task.hand_film):
#   off (default, "fast", the NOR-204/208 behaviour): the film passes through the fingers and the gripper plate
#        (up to ~17 mm, see renders/nor209/README.md).
#   on  (EXPERIMENTAL, "accurate", for videos / penetration measurement only): the hand shapes above touch the film;
#        the scripted heights keep the fingertips on the film (BagPackPolicy.FILM_Z); grasp welds hold the film between
#        the pads. Much lower success than off (the bag slides away while the item is pushed in) and up to ~4x slower.
# Set by --hand-film on|off, or PIPER_HAND_FILM=on in the environment.
HAND_FILM = os.environ.get("PIPER_HAND_FILM", "off").strip().lower() in ("on", "1", "true", "accurate")
ITEM_BITS = 1 | flexbag.SURFACE_BITS | PAD_BITS   # item: arms, board, pads, film

STATION = dict(
    riser_h=0.10,                 # GUESS: work board height. Floor height is out of shared reach (see docstring)
    riser=((-0.30, 0.30), (-0.40, 0.0)),   # board x, y extent (front edge on the cars' front line y = 0)
    tongue=((-0.115, 0.115), (0.0, 0.06)),  # board strip between the cars, under the flap
    mouth=(0.0, -0.07),           # bag mouth centre (x, y) on the board. 7 cm in from the board edge: lifting the lip
                                  # slides the bag ~4 cm toward the arms, and B's wrist must stay clear of its car at the
                                  # flap corner. GUESS
    bag_jitter=(0.006, 0.006),    # random x, y per seed
    item_size=(0.050, 0.080, 0.020),   # GUESS: small flat boxed item, x (gripped across) * y (push direction) * z
    item_friction=0.15,           # GUESS: glossy coated box on OPP film. priority=1 makes it win over the film's 0.3
    item_mass=0.04,               # GUESS. The sim gripper squeezes only ~1 N (position servo kp 40 x 25 mm), so
                                  # heavier items slip when lifted; the real gripper is stronger
    item_pos=(0.19, -0.10),       # item start on the board in arm B's area, clear of the bag (edge at x 0.11)
    item_jitter=(0.012, 0.012, 0.15),  # x, y, yaw
    insert_x=0.05,                # B pushes the item in along this x (bag +x half; A's hand holds the lip at x ~ 0)
    insert_depth=0.095,           # item centre this far past the mouth (item half length 0.04 + margin)
)


def add_hand_film_shapes(spec, arm):
    """Film-only boxes / capsule on one PIPER hand (see FINGER_FILM_BOXES). Massless, invisible (group 3)."""
    # friction 0.2 with priority (else the pair takes MuJoCo's default 1.0): smooth gripper plastic on OPP film. GUESS
    kw = dict(contype=flexbag.HAND_BITS, conaffinity=0, density=0, group=3, rgba=[0.2, 0.8, 1.0, 0.4],
              friction=[0.2, 0.005, 0.0001], priority=2, solref=[0.004, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    for link, sy in (("link7", 1.0), ("link8", -1.0)):
        for k, (c, half) in enumerate(FINGER_FILM_BOXES):
            spec.body(f"{arm}/{link}").add_geom(name=f"{arm}/{link}_film{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                                pos=[c[0], sy * c[1], c[2]], size=list(half), **kw)
    b6 = spec.body(f"{arm}/link6")
    c, half = PLATE_FILM_BOX
    b6.add_geom(name=f"{arm}/link6_film_plate", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(c), size=list(half), **kw)
    # round housing (z 0 .. 0.067, r 28.5 mm); the arm's own capsule there is 2 mm thinner
    b6.add_geom(name=f"{arm}/link6_film_body", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, 0.0335],
                size=[0.0287, 0.0335, 0], **kw)


ITEM_FILM_SOLREF = [0.004, 1.0]    # hand_film: item contacts much stiffer than the default 0.02 (else the hand
                                   # squeezes the film into the item); costs solver time in the fold / press


def stiffen_item(spec):
    """hand_film mode: stiffer item contact (the item has priority 1, so its solref/solimp decide item-film pairs)."""
    g = spec.geom("item_box")
    g.solref = ITEM_FILM_SOLREF
    g.solimp = [0.95, 0.99, 0.001, 0.5, 2]


def riser_spec(spec, S=STATION):
    """Board: look-only boxes + one collision plane at board height that only the bag and the item touch (bit 2).
    A plane instead of a box because IPC flex-vs-box contact is ~15x slower here; arms (bit 1) pass through it, which
    is fine because no arm pose goes below the board top."""
    h = S["riser_h"]
    spec.add_material(name="work_mat", rgba=[0.20, 0.215, 0.23, 1], specular=0.18, shininess=0.3)
    spec.add_material(name="riser_side", rgba=[0.62, 0.60, 0.56, 1], specular=0.1, shininess=0.1)
    for (x0, x1), (y0, y1) in (S["riser"], S["tongue"]):
        c, hs = [(x0 + x1) / 2, (y0 + y1) / 2], [(x1 - x0) / 2, (y1 - y0) / 2]
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[c[0], c[1], (h - 0.004) / 2],
                                size=[hs[0], hs[1], (h - 0.004) / 2], material="riser_side", **LOOK)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[c[0], c[1], h - 0.002],
                                size=[hs[0], hs[1], 0.002], material="work_mat", **LOOK)
    spec.worldbody.add_geom(name="riser_plane", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, -0.2, h],
                            size=[0.3, 0.2, 0.01], contype=flexbag.SURFACE_BITS, conaffinity=flexbag.SURFACE_BITS,
                            friction=[0.6, 0.005, 0.0001], group=3, rgba=[0.3, 0.3, 0.3, 1])


class BagPackTask(Task):
    name = "bag_pack"
    objects = ("item",)
    episode_seconds = 60.0

    def build(self, spec):
        S = STATION
        self.hand_film = HAND_FILM
        box_ball.add_cardboard_materials(spec)
        box_ball.apply_scene_look(spec)
        riser_spec(spec, S)
        h = S["riser_h"]
        self.mesh = flexbag.add_bag(spec, pos=[S["mouth"][0], S["mouth"][1], h])
        ix, iy, iz = S["item_size"]
        item = spec.worldbody.add_body(name="item", pos=[S["item_pos"][0], S["item_pos"][1], h + iz / 2])
        item.add_freejoint(name="item_free")
        item.add_geom(name="item_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[ix / 2, iy / 2, iz / 2],
                      mass=S["item_mass"], condim=4, friction=[S["item_friction"], 0.02, 0.001], priority=1, material="kraft",
                      contype=ITEM_BITS, conaffinity=ITEM_BITS)
        item.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0003 + ix / 2, 0.012, iz / 2 + 0.0003],
                      material="tape", **LOOK)                       # tape band, look only
        for arm in ARMS:
            flexbag.AttachPool(spec, f"{arm}/link7", 2, "world", f"grasp_{arm}")
            # Finger pads touch the item (friction grip) but not the film: film is held by the assist, and pads that
            # close on film trap its vertices inside the pad boxes, which then fling the bag when the arm leaves.
            for link in ("link7", "link8"):
                for k, g in enumerate(gg for gg in spec.body(f"{arm}/{link}").geoms if gg.contype):
                    g.contype, g.conaffinity = PAD_BITS, PAD_BITS
                    g.name = f"{arm}/{link}_pad{k}"
                    # rubber pad on cardboard: 1.0 (the item's own 0.4 is for sliding on the film)
                    spec.add_pair(geomname1=g.name, geomname2="item_box", condim=4, friction=[1.0, 1.0, 0.02, 0.001, 0.001])
            if self.hand_film:
                add_hand_film_shapes(spec, arm)        # after the pad loop: film only, not item pads
        if self.hand_film:
            stiffen_item(spec)
        flexbag.AttachPool(spec, "bag/back_0", len(self.mesh["xs"]), "world", "glue")   # used only by GLUE_FALLBACK
        return spec

    def make_spec(self):
        return self.build(base_spec())

    def bind(self, m):
        self.helper = flexbag.BagHelper(m, self.mesh)

    def randomize(self, m, d, rng):
        S = STATION
        # The bag is a flex: its jitter is a shift of all its vertices (positions are body qpos of the slide joints).
        jx, jy = S["bag_jitter"]
        shift = np.array([rng.uniform(-jx, jx), rng.uniform(-jy, jy), 0.0])
        for which in ("back", "front"):
            fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, f"bag/{which}")
            a, n = m.flex_vertadr[fid], m.flex_vertnum[fid]
            for b in m.flex_vertbodyid[a:a + n]:
                q = m.jnt_qposadr[m.body_jntadr[b]]
                d.qpos[q:q + 2] = m.qpos0[q:q + 2] + shift[:2]
        self.helper.mesh["pos"] = np.array([S["mouth"][0], S["mouth"][1], S["riser_h"]]) + shift
        ix, iy, iz = S["item_size"]
        jx, jy, jyaw = S["item_jitter"]
        set_free_pose(m, d, "item", [S["item_pos"][0] + rng.uniform(-jx, jx), S["item_pos"][1] + rng.uniform(-jy, jy),
                                     S["riser_h"] + iz / 2 + 0.001], rng.uniform(-jyaw, jyaw))

    def extra_obs(self, m, d):
        h = self.helper
        f, b = h.verts(d, "front"), h.verts(d, "back")
        return {"lip": f[h.mouth_front].tolist(), "flap_tip": b[h.flap_tip].tolist(),
                "mouth_mm": round(h.mouth_opening(d) * 1000, 1), "bag_pos": h.mesh["pos"].tolist()}

    def success(self, m, d):
        h = self.helper
        ix, iy, _ = STATION["item_size"]
        inside, p, info = h.item_inside(d, d.body("item").xpos, d.body("item").xmat, (ix / 2, iy / 2))
        closed, frac = h.flap_closed(d)
        welds = sum(int(d.eq_active[k]) for k in range(m.neq) if m.equality(k).name.startswith("glue_"))
        return bool(inside and closed), {"item_inside": bool(inside), "flap_closed": bool(closed),
                                         "flap_tip_on_front": round(frac, 2), "glue_welds": welds,
                                         "item_bag_frame_mm": [round(float(v) * 1000, 1) for v in p], **info}

    def policy(self):
        return BagPackPolicy(self)


class BagEnv(TaskEnv):
    """TaskEnv + the film grasp assist, applied with every action (scripted policy or teleop alike):
    gripper command closed and fingers nearly shut with film between the pads -> attach up to 2 vertices of the top
    film layer there to the finger; command open -> let go."""
    CLOSE_CMD, OPEN_CMD, SHUT = 0.006, 0.015, 0.012

    def __init__(self, task, seed=0, sensor_fx=None, fx_seed=0):
        self._ready = False
        super().__init__(task, seed=seed, sensor_fx=sensor_fx, fx_seed=fx_seed)

    def reset(self, seed=None):
        if not self._ready:
            self.task.bind(self.m)
            self.pools = {arm: flexbag.AttachPool.from_model(self.m, f"grasp_{arm}") for arm in ARMS}
            self.glue = flexbag.AttachPool.from_model(self.m, "glue")
            self.pads = {arm: [g for g in range(self.m.ngeom) if self.m.geom_contype[g] and
                               not self.m.geom_contype[g] & flexbag.HAND_BITS and
                               self.m.body(self.m.geom_bodyid[g]).name in (f"{arm}/link7", f"{arm}/link8")]
                         for arm in ARMS}
            self._ready = True
        self.tried = {arm: False for arm in ARMS}
        self.glued = []
        self.policy = None        # TaskEnv.reset calls apply(): the last episode's policy flags must not glue the new bag
        if hasattr(self, "d"):
            for p in list(self.pools.values()) + [self.glue]:
                p.release(self.d)
        super().reset(seed)

    def apply(self, action):
        super().apply(action)
        if not self._ready:
            return
        for arm, a in action.items():
            self._assist(arm, a[6])
        flags = getattr(self.policy, "flags", None) if self.running else None
        if GLUE_FALLBACK and not self.glued and flags and {"pressed_a", "pressed_b"} <= flags:
            self.press_glue()

    def press_glue(self):
        """Weld each flap-tip vertex that lies on the front panel now (within GLUE_REACH of a front vertex) to the
        nearest front vertex: the tape strip sticking. Teleop can call this on a button. Returns the welds made."""
        h, d = self.task.helper, self.d
        tip, front = h.verts(d, "back")[h.flap_tip], h.verts(d, "front")
        mouth_y = np.median([h.to_bag(v)[1] for v in front[h.mouth_front]])
        lift = np.array([0.0, 0.0, 2 * h.mesh["params"]["radius"] + 0.0005])   # rests on the panel, not in it
        for i, t in zip(h.flap_tip, tip):
            if h.to_bag(t)[1] > mouth_y:                 # not folded over
                continue
            dist = np.linalg.norm(front - t, axis=1)
            k = int(np.argmin(dist))
            if dist[k] < GLUE_REACH and self.glue.attach(d, self.m.body(h.vertex_body("back", i)).id,
                                                         body1=self.m.body(h.vertex_body("front", k)).id,
                                                         offset=lift, solref=GLUE_SOLREF):
                self.glued.append((int(i), k))
        self.glued = self.glued or [(-1, -1)]          # tried once per episode
        return self.glued

    def _assist(self, arm, cmd):
        d, pool = self.d, self.pools[arm]
        if cmd > self.OPEN_CMD:
            pool.release(d)
            self.tried[arm] = False
            return
        if cmd > self.CLOSE_CMD or self.tried[arm] or d.joint(f"{arm}/joint7").qpos[0] > self.SHUT:
            return
        self.tried[arm] = True                       # one attempt per close, like a real pinch
        pads = self.pads[arm]
        c = d.geom_xpos[pads].mean(0)
        R = d.geom_xmat[pads[0]].reshape(3, 3)       # pad box axes: 0 width, 1 length, 2 thickness (closing)
        film = getattr(self.task, "hand_film", False)
        # hand_film: the window reaches 6 mm past the fingertips (pad centre to tip end: 35 mm) and 20 mm to either
        # side of the closing plane: the fingertips touch the film, so film lying flat is under / beside the closing
        # tips rather than between the pads
        win = (0.022, 0.046, 0.020) if film else (0.022, 0.034, 0.012)
        best = None
        for which in ("front", "back"):
            v = self.task.helper.verts(d, which)
            rel = (v - c) @ R
            ok = (np.abs(rel[:, 0]) < win[0]) & (np.abs(rel[:, 1]) < win[1]) & (np.abs(rel[:, 2]) < win[2])
            if ok.any():
                idx = np.where(ok)[0]
                top = v[idx, 2].max()
                if best is None or top > best[0] + 0.001:
                    best = (top, which, idx[np.argsort(np.linalg.norm(v[idx] - c, axis=1))[:2]])
        if best and not film:
            for i in best[2]:
                pool.attach(d, self.m.body(self.task.helper.vertex_body(best[1], i)).id)
        elif best:
            b7 = self.m.body(f"{arm}/link7").id
            R7, x7 = d.xmat[b7].reshape(3, 3), d.xpos[b7]
            for i in best[2]:
                vb = self.m.body(self.task.helper.vertex_body(best[1], i)).id
                # hold the vertex on the plane where the pads meet (link7 z = 0), within the finger's width and
                # length: pinched between the pads, not left inside a finger (NOR-209)
                rel = R7.T @ (d.xpos[vb] - x7)
                rel = np.array([np.clip(rel[0], -0.010, 0.010), np.clip(rel[1], -0.060, 0.003), 0.0])
                pool.attach(d, vb, offset=R7 @ rel)


class YawIK(ArmIK):
    """ArmIK plus an optional gripper yaw: with `u` set (world horizontal unit vector), the fingers close along u."""

    def __init__(self, model, arm):
        super().__init__(model, arm)
        self.b7 = model.body(f"{arm}/link7").id
        self.ax7 = model.jnt_axis[model.joint(f"{arm}/joint7").id].copy()
        self.u = None

    def solve(self, q0, target, iters=30, rot_w=0.3):
        if self.u is None:
            return super().solve(q0, target, iters, rot_w)
        d, q = self.d, np.array(q0, float)
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        down = np.array([0, 0, -1.0])
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            e_pos = np.asarray(target) - d.site_xpos[self.site]
            z6 = d.xmat[self.body6].reshape(3, 3)[:, 2]
            c = d.xmat[self.b7].reshape(3, 3) @ self.ax7
            u = self.u if c @ self.u >= 0 else -self.u
            e_rot = np.cross(z6, down) + np.cross(c, u)
            if np.linalg.norm(e_pos) < 1e-3 and np.linalg.norm(e_rot) < 1e-2:
                break
            mujoco.mj_jacSite(self.m, d, jacp, jacr, self.site)
            J = np.vstack([jacp[:, self.dadr], rot_w * jacr[:, self.dadr]])
            e = np.concatenate([e_pos, rot_w * e_rot])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return q, float(np.linalg.norm(e_pos))


class BagArm(WaypointArm):
    """WaypointArm + jog(): an end-effector velocity command (m/s, world frame) for one control tick. This is the
    hook for teleop (stick -> velocity); the scripted policy uses waypoints."""

    def jog(self, v, dt):
        self.cur = self.cur + np.asarray(v, float) * dt
        self.q, self.err = self.ik.solve(self.q, self.cur)
        return list(self.q) + [self.grip]


class BagPackPolicy(Policy):
    name = "scripted bag pack"
    PINCH_Z = 0.016        # tcp above the board when pinching film: pad bottoms ~1 mm above the board
    LIP_IN = 0.012         # pinch this far inside the lip (pads straddle the lip vertex)
    HOLD_UP = 0.12         # lift the lip this high above the board
    CARRY = 0.08           # item carry height above the board
    GRASP_Z = 0.017        # tcp above the board when gripping the item: pad bottoms 2 mm above the board
    PASS_Z = 0.040         # tcp height passing over the flap into the mouth (item 23..43 mm up, lip ~70 mm there)
    INSERT_Z = 0.020       # tcp height above the board while pushing the item in (item bottom ~6 mm up: it slides
                           # over the back panel instead of dragging it)
    TAUT = 0.03            # press this far past the folded flap length (pulls it flat)
    PRESS_Z = 0.010        # tcp above the board when pressing the folded flap (pads on the film)
    # The values above are the fast mode's (hand_film off): there the fingertips (TIP = 20 mm below the tcp, 5 mm past
    # the pads) end up 3-10 mm inside the board, through the film. With hand_film on they are replaced by FILM_Z:
    # fingertips on the film.
    FILM_Z = dict(
        PINCH_Z=0.023,     # fingertips 3 mm up: on the film at the lip
        GRASP_Z=0.021,     # fingertips 1 mm above the board
        PASS_Z=0.044,      # same item height as the fast mode (it is gripped 4 mm lower on the item)
        INSERT_Z=0.025,    # item bottom ~4 mm up, fingertips 5 mm up, over the back panel
        PRESS_Z=0.027,     # fingertips on the three film layers (top ~8.5 mm up), 1.5 mm into them
    )

    def __init__(self, task):
        self.task = task
        self.finished = False

    def reset(self, model, data):
        self.m = model
        if getattr(self.task, "hand_film", False):
            for k, v in self.FILM_Z.items():
                setattr(self, k, v)
        self.arms = {}
        for arm in ARMS:
            ik = YawIK(model, arm)
            # A's fingers close along y (its hand is narrow in x, leaving room at the mouth for B). B's close along x,
            # across the item's 50 mm side, so the item goes in long side first and clears the seams.
            ik.u = np.array([0.0, 1.0, 0.0]) if arm == "a" else np.array([1.0, 0.0, 0.0])
            self.arms[arm] = BagArm(arm, ik, [data.qpos[a] for a in ik.qadr], data.site(f"{arm}/tcp").xpos)
        self.started = False
        self.finished = False
        self.flags = set()

    def _flag(self, name):
        return ("call", lambda o: (self.flags.add(name), [])[1], name)

    def _wait(self, *names):
        return ("until", lambda o: all(n in self.flags for n in names), f"wait {'+'.join(names)}")

    # ---- plans
    def _lip_plan(self, obs):
        h = STATION["riser_h"]
        lip = np.array(obs["task"]["lip"])
        v = lip[np.argmin(np.abs(lip[:, 0] - obs["task"]["bag_pos"][0]))]      # middle of the lip
        pinch = np.array([v[0], v[1] - self.LIP_IN / 2, h + self.PINCH_Z])
        hold = np.array([v[0] - 0.02, v[1], h + self.HOLD_UP])            # lean toward A, clear of B
        return [("grip", GRIP_OPEN, "A: open"),
                ("move", pinch + [0, 0, 0.08], "A: above lip"),
                ("move", pinch, "A: down to lip", 0.08),
                ("grip", GRIP_CLOSED, "A: pinch lip"),
                ("move", hold, "A: lift lip (open mouth)", 0.06),
                self._flag("mouth_open"),
                self._wait("item_in"),
                *self._lip_release(hold),
                self._flag("a_clear"),
                ("call", lambda o: self._flap_plan(o, "a"), "A: flap plan")]

    def _lip_release(self, hold):
        """Let go of the lip. Fast mode: open where it is (the lip drops 12 cm). hand_film: the film now hangs on the
        fingers, and a lip dropped from there lands crumpled (and a crumpled film makes every later step ~10x slower to
        solve), so A first lowers it to the board, opens, and rises slowly."""
        if not getattr(self.task, "hand_film", False):
            return [("grip", GRIP_OPEN, "A: let go of lip"),
                    ("move", hold + [0, 0, 0.04], "A: up")]
        low = np.array([hold[0], hold[1], STATION["riser_h"] + self.PINCH_Z + 0.008])
        return [("move", low, "A: lower lip", 0.06),
                ("grip", GRIP_OPEN, "A: let go of lip"),
                ("move", low + [0, 0, 0.05], "A: up", 0.03),
                ("move", hold + [0, 0, 0.04], "A: up")]

    def _item_plan(self, obs):
        h = STATION["riser_h"]
        p = np.array(obs["objects"]["item"])
        grasp = np.array([p[0], p[1], h + self.GRASP_Z])
        return [("grip", GRIP_OPEN, "B: open"),
                ("move", grasp + [0, 0, 0.08], "B: above item"),
                ("move", grasp, "B: down to item"),
                ("grip", GRIP_CLOSED, "B: grip item"),
                ("move", [grasp[0], grasp[1], h + self.CARRY], "B: lift item", 0.10),
                self._wait("mouth_open"),
                ("call", self._insert_plan, "B: plan insert")]

    def _insert_plan(self, obs):
        """Planned once the mouth is open, from where the lip is now: lifting it slides the bag toward the arms."""
        S, h = STATION, STATION["riser_h"]
        lip = np.array(obs["task"]["lip"])
        mouth_y = float(np.median(lip[:, 1]))
        x = float(np.median(lip[:, 0])) + S["insert_x"]
        half = S["item_size"][1] / 2
        tcp = self.arms["b"].cur
        # Stay high until the whole item is outside the mouth (a low path sweeps the item over the bag), come down
        # over the flap without touching it, then go in under the lifted lip and drop to sliding height.
        near = np.abs(lip[:, 0] - x) < S["item_size"][0] / 2 + 0.03
        lip_out = float(lip[near, 1].max() if near.any() else lip[:, 1].max())    # lip bulges toward the arms
        over = np.array([x, max(mouth_y, lip_out) + half + 0.03, h + self.PASS_Z])
        mouth = np.array([x, mouth_y - 0.035, h + self.INSERT_Z])
        inside = np.array([x, mouth_y - S["insert_depth"], h + self.INSERT_Z])
        # Across to the lane first, high over the bag (car B's front is at y > 0 for |x| > 0.12, so moving toward
        # +y out at the item's x would hit it), then out toward the arms past the mouth.
        # Crossing the lifted lip on the way out: item bottom (17 mm below the tcp) at least 25 mm over the lip there.
        cross_z = max(h + self.CARRY, float(lip[near, 2].max() if near.any() else lip[:, 2].max()) + 0.042)
        return [("move", [over[0], tcp[1], cross_z], "B: to lane"),
                ("move", [over[0], over[1], cross_z], "B: to mouth"),
                ("move", over, "B: down at mouth", 0.08),
                ("move", mouth, "B: into mouth", 0.05),
                ("move", inside, "B: push item in", 0.06),
                ("grip", GRIP_OPEN, "B: release item"),
                ("wait", 0.3, "B: release item"),
                ("move", inside + [0, 0, 0.03], "B: lift fingers", 0.05),
                ("move", [x, mouth_y - 0.02, h + 0.07], "B: back out", 0.08),
                ("move", over + [0, 0, 0.04], "B: back out", 0.08),
                self._flag("item_in"),
                self._wait("a_clear"),
                ("call", lambda o: self._flap_plan(o, "b"), "B: flap plan")]

    def _yaw(self, arm, u):
        """Set which way the fingers close from the next move on (B grips the item across x, but its wrist hits its
        own car at the flap corner unless the fingers close along y there). Returns no steps."""
        self.arms[arm].ik.u = np.array(u, float)
        return []

    def _flap_plan(self, obs, arm):
        h = STATION["riser_h"]
        tip = np.array(obs["task"]["flap_tip"])
        lip = np.array(obs["task"]["lip"])             # fold line = the mouth as it is now (the bag slides when the
        y_m, x_c = float(np.median(lip[:, 1])), float(np.median(lip[:, 0]))   # lip is lifted), not its rest pose
        want = x_c + (-0.073 if arm == "a" else 0.073)
        v = tip[np.argmin(np.abs(tip[:, 0] - want))]
        R = max(0.025, float(v[1]) - y_m)              # fold radius = flap length as it lies
        L = arm.upper()
        grab = np.array([v[0], v[1], h + self.PINCH_Z])
        steps = [("grip", GRIP_OPEN, f"{L}: open"),
                 ("call", lambda o: self._yaw(arm, [0.0, 1.0, 0.0]), f"{L}: turn wrist"),
                 ("move", grab + [0, 0, 0.06], f"{L}: above flap corner"),
                 ("move", grab, f"{L}: down to flap", 0.08),
                 ("grip", GRIP_CLOSED, f"{L}: pinch flap"),
                 self._flag(f"flap_{arm}"),
                 self._wait("flap_a", "flap_b")]
        for th in np.linspace(0, np.pi, 10)[1:]:      # fold arc about the mouth line, both arms in step
            steps.append(("move", [v[0], y_m + R * np.cos(th), h + self.PINCH_Z + R * np.sin(th)],
                          f"{L}: fold flap", 0.08))
        # Press a little past the fold point, pulling the flap taut over the front panel: a shell this coarse lies
        # flat only under tension (and a hand smooths the tape strip the same way).
        press = np.array([v[0], y_m - R - self.TAUT, h + self.PRESS_Z])
        steps += [("move", press, f"{L}: press flap", 0.03),
                  ("wait", 0.6, f"{L}: press flap"),
                  self._flag(f"pressed_{arm}"),
                  self._wait("pressed_a", "pressed_b"),
                  ("grip", GRIP_OPEN, f"{L}: let go"),
                  ("wait", 0.4, f"{L}: let go"),
                  ("move", press + [0, 0.0, 0.08], f"{L}: up", 0.08),
                  ("home", None, f"{L}: home")]
        return steps

    def act(self, obs):
        A, B = self.arms["a"], self.arms["b"]
        if not self.started:
            A.plan = [("call", self._lip_plan, "A: plan")]
            B.plan = [("call", self._item_plan, "B: plan")]
            self.started = True
        out = {arm: self.arms[arm].step(obs) for arm in ARMS}
        if A.done and B.done and not self.finished:
            self.finished, self.finished_at = True, obs["time"]
        return out

    def status(self):
        return " | ".join(self.arms[a].phase for a in ARMS)


TASK = BagPackTask()


STILLS = ((0.6, "start"), (12.5, "item going in"), (23.5, "flap pressed"), (28.5, "done"))


def stills(env, seed, out=None):
    """One sheet: rows cam3 / A wrist / B wrist (the policy cameras), columns = moments of the scripted run."""
    from PIL import Image, ImageDraw
    out = pathlib.Path(out or HERE.parent / "renders" / "bag_pack_stills.jpg")
    env.reset(seed)
    env.start()
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    cams = (("cam3", 360, 640), ("a/wrist", 360, 480), ("b/wrist", 360, 480))
    shots = {}
    for t, _ in STILLS:
        env.step(max(0.0, t - env.d.time))
        for cam, hgt, wid in cams:
            r = mujoco.Renderer(env.m, height=hgt, width=wid)
            r.update_scene(env.d, camera=cam, scene_option=opt)
            shots[cam, t] = r.render().copy()
            r.close()
    W = sum(w for _, _, w in cams) + 10 * (len(cams) + 1)
    sheet = Image.new("RGB", (W, len(STILLS) * 380 + 30), (250, 250, 248))
    dr = ImageDraw.Draw(sheet)
    ok, info = env.task.success(env.m, env.d)
    dr.text((10, 8), f"bag_pack seed {seed}: columns cam3 | A wrist | B wrist; success at {env.d.time:.1f} s: {ok}",
            fill=(0, 0, 0))
    for row, (t, label) in enumerate(STILLS):
        x = 10
        for cam, hgt, wid in cams:
            sheet.paste(Image.fromarray(shots[cam, t]), (x, 30 + row * 380))
            x += wid + 10
        dr.text((14, 34 + row * 380), f"t = {t} s, {label}", fill=(255, 255, 255))
    out.parent.mkdir(exist_ok=True)
    sheet.save(out, quality=88)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval", "scene", "stills"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--video")
    ap.add_argument("--sensor-fx", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--no-glue", action="store_true", help="no flap weld fallback: IPC adhesion only")
    ap.add_argument("--hand-film", choices=["on", "off"], help="EXPERIMENTAL: hand touches the film (on) or passes "
                    "through it (off: fast mode). Default from PIPER_HAND_FILM, else on")
    a = ap.parse_args()
    global GLUE_FALLBACK, HAND_FILM
    GLUE_FALLBACK = not a.no_glue
    if a.hand_film:
        HAND_FILM = a.hand_film == "on"
    if a.cmd == "scene":
        print("wrote", TASK.write_scene(HERE / "bag_pack_scene.xml"))
        return
    env = BagEnv(TASK, seed=a.seed, sensor_fx=a.sensor_fx)
    if a.cmd == "stills":
        print("saved", stills(env, a.seed))
        return
    if a.cmd == "run":
        print(json.dumps(run_episode(TASK, a.seed, video=a.video, env=env, verbose=a.v)))
    else:
        results = []
        for s in range(a.first_seed, a.first_seed + a.episodes):
            r = run_episode(TASK, s, env=env)
            results.append(r)
            print(json.dumps(r), flush=True)
        n = sum(r["success"] for r in results)
        summary = {"task": TASK.name, "episodes": len(results), "success_rate": n / len(results), "results": results}
        if a.out:
            pathlib.Path(a.out).write_text(json.dumps(summary, indent=1))
        print(f"bag_pack: success {n}/{len(results)} = {n / len(results):.0%}")


if __name__ == "__main__":
    main()

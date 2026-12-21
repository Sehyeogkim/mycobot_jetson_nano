"""A clear plastic mailer bag as MuJoCo flex shells (NOR-204). Reusable: nothing here knows about the PIPER arms.

Bag = two 2D flexes joined along three seams, like a real OPP mailer bag:
  back  : back panel + the fold-over flap (the flap continues the back panel past the mouth)
  front : front panel, ends at the mouth
The two panels share the seam lines (left, right, bottom); each seam vertex pair is held together by a `connect`
equality ("sealed"). Two flexes rather than one because MuJoCo's IPC adhesion only acts between different flexes
(or a flex and a static geom), and the flap has to stick to the front panel when pressed.

Glue: the front panel's outer face (+z when the bag lies flat) is the sticky side (IPC adhesion, one-sided). In a
real bag the glue strip is on the flap's inner face; the two are the same for "flap pressed onto the front panel",
and keeping the inner faces non-sticky means the bag never glues itself shut from the inside.
IPC adhesion alone does not hold the folded flap at this mesh (spring-back), so the task adds a disclosed fallback:
connect welds from flap-tip vertices to the front panel at the moment the flap is pressed (bag_pack.BagEnv.press_glue,
built on AttachPool below).

Material values follow MuJoCo's official model/flex/bag_hoop.xml (Apache-2.0), which uses an *effective* Young's
modulus far below real OPP film (~2 GPa) so the shell stays stable at a 2 ms step. Frame: bag frame origin = centre
of the mouth line on the floor; +y points out of the mouth (toward the flap), the bag body extends to -y, +z up.
"""
import numpy as np
import mujoco

# All lengths in metres. GUESS = not measured on the real bag yet (Jeff to confirm the bag type and size).
BAG = dict(
    width=0.22,          # GUESS: 220 x 300 mm OPP mailer (fits between the two cars; each arm reaches ~0.45 m)
    length=0.30,         # GUESS: seam (bottom) to mouth
    flap=0.04,           # GUESS: fold-over flap length past the mouth
    grid=0.034,          # mesh spacing target; 32-35 mm runs ~1.0-1.4x real time with the arms idle
    mass=0.03,           # NUMERIC GUESS. Real film: 0.141 m^2 of 50 um OPP at 910 kg/m^3 = 6.3 g. At this mesh
                         # (~0.03 g per vertex) the solver cannot hold a 40 g item and it sinks through the film;
                         # 30 g holds it (checked by dropping the item on the bag). Same trick as bag_hoop (60 g).
    young=2.17e4,        # effective, from bag_hoop.xml (not real OPP)
    poisson=0.4,
    thickness=6.7e-4,    # effective shell thickness for bending, from bag_hoop.xml (real film ~5e-5)
    damping=0.015,
    radius=0.0015,       # contact half-thickness of the film
    friction=0.3,        # OPP film is slippery (film on film ~0.2-0.3). Pairs take the larger value. GUESS
    adhesion=1500.0,     # N/m^2 peak glue stress on the front panel's outer face, GUESS (tape_lift uses 6200)
    gap=0.0025,          # glue detachment zone
    rgba=(0.93, 0.96, 0.99, 0.28),
)


def bag_mesh(p=BAG):
    """Vertices and triangles of both panels in the bag frame. Returns dict with
    back_pts, back_tris, front_pts, front_tris, seams [(back_i, front_i)], and index grids for later lookups."""
    W, L, F, g = p["width"], p["length"], p["flap"], p["grid"]
    nx = max(2, int(round(W / g))) + 1
    ny = max(2, int(round(L / g))) + 1
    nf = max(1, int(round(F / g)))
    xs = np.linspace(-W / 2, W / 2, nx)
    ys_body = np.linspace(-L, 0.0, ny)                  # bottom seam ... mouth
    ys_flap = np.linspace(0.0, F, nf + 1)[1:]
    gap = 2 * p["radius"] + 0.0005                      # front panel rests just above the back panel

    def grid(ys, z):
        pts = np.array([[x, y, z] for y in ys for x in xs])
        tris = []
        for j in range(len(ys) - 1):
            for i in range(nx - 1):
                a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
                tris += [a, b, c, a, c, d]
        return pts, np.array(tris)

    back_pts, back_tris = grid(np.concatenate([ys_body, ys_flap]), 0.0)
    front_pts, front_tris = grid(ys_body, gap)
    # Winding: back panel's +n must point down (outer face) and front's +n up (outer face = sticky side).
    back_tris = back_tris.reshape(-1, 3)[:, [0, 2, 1]].ravel()
    seams = []
    for j in range(ny):
        for i in range(nx):
            if i in (0, nx - 1) or j == 0:
                seams.append((j * nx + i, j * nx + i))
    return dict(back_pts=back_pts, back_tris=back_tris, front_pts=front_pts, front_tris=front_tris, seams=seams,
                nx=nx, ny=ny, nf=nf, xs=xs, ys_body=ys_body, ys_flap=ys_flap)


def _flexcomp(name, pts, tris, p, sticky, mass):
    glue = (f' adhesion="{p["adhesion"]}" gap="{p["gap"]}" adhesionside="pos"' if sticky else "")
    r, g_, b, a = p["rgba"]
    return f'''<flexcomp name="{name}" type="direct" dim="2" radius="{p["radius"]}" mass="{mass:.6f}"
    material="bag_film" point="{' '.join(f'{v:.5f}' for v in pts.ravel())}" element="{' '.join(map(str, tris))}">
    <elasticity young="{p["young"]}" poisson="{p["poisson"]}" thickness="{p["thickness"]}" elastic2d="both"
                damping="{p["damping"]}"/>
    <contact ipc="true" selfcollide="none" condim="3" friction="{p["friction"]} 0.005 0.0001" contype="{FLEX_BITS}"
             conaffinity="{FLEX_BITS | HAND_BITS}"{glue}/>
  </flexcomp>'''


def add_bag(spec, pos, yaw=0.0, p=BAG, prefix="bag/"):
    """Add the bag to `spec` (needs integrator discrete, set here). pos = mouth-centre on the floor, world frame.
    Returns the mesh dict (with body-name helpers) for BagHelper."""
    mesh = bag_mesh(p)
    angle = p.get("incline", 0.0)
    ca, sa = np.cos(angle), np.sin(angle)
    mesh["tilt"] = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    for key in ("front_pts", "back_pts"):
        mesh[key] = mesh[key] @ mesh["tilt"].T
    # Flex elasticity in MuJoCo 4.2 needs the discrete integrator (implicitfast refuses it). The PIPER arms track the
    # same under discrete (README: 40 s scripted run, joint trajectories differ by 0.015 deg on average).
    # CG + tolerance 1e-6: ~1.6x faster than Newton here, flex stays converged.
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    spec.option.solver = mujoco.mjtSolver.mjSOL_CG
    spec.option.tolerance = 1e-6
    spec.option.iterations = max(spec.option.iterations, 100)
    nb, nf_ = len(mesh["back_pts"]), len(mesh["front_pts"])
    area_b = p["width"] * (p["length"] + p["flap"])
    area_f = p["width"] * p["length"]
    xml = f'''<mujoco><asset>
  <material name="bag_film" rgba="{' '.join(map(str, p['rgba']))}" specular="1" shininess="0.95" reflectance="0.15"/>
</asset><worldbody>
  {_flexcomp("back", mesh["back_pts"], mesh["back_tris"], p, False, p["mass"] * area_b / (area_b + area_f))}
  {_flexcomp("front", mesh["front_pts"], mesh["front_tris"], p, True, p["mass"] * area_f / (area_b + area_f))}
</worldbody></mujoco>'''
    child = mujoco.MjSpec.from_string(xml)
    frame = spec.worldbody.add_frame(pos=list(pos), quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    spec.attach(child, prefix=prefix, frame=frame)
    for bi, fi in mesh["seams"]:            # heat-sealed seams
        spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, name1=f"{prefix}back_{bi}", name2=f"{prefix}front_{fi}",
                          objtype=mujoco.mjtObj.mjOBJ_BODY, data=np.zeros(12), solref=[0.004, 1],
                          solimp=[0.99, 0.999, 0.0001, 0.5, 2])
    mesh.update(prefix=prefix, pos=np.array(pos, float), yaw=yaw, params=dict(p))
    return mesh


class BagHelper:
    """Run-time queries on a compiled bag: vertex positions, mouth opening, item-inside test, flap closed test.
    The checks borrow the idea of DeformableRavens' bag tasks (Apache-2.0): mouth from the rim vertices, item inside
    from the bag's own geometry."""

    def __init__(self, model, mesh):
        self.m, self.mesh = model, mesh
        px = mesh["prefix"]
        self.fid = {k: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, f"{px}{k}") for k in ("back", "front")}
        nx, ny, nf = mesh["nx"], mesh["ny"], mesh["nf"]
        self.nx, self.ny, self.nf = nx, ny, nf
        self.mouth_front = [(ny - 1) * nx + i for i in range(nx)]          # front panel lip
        self.mouth_back = [(ny - 1) * nx + i for i in range(nx)]           # fold line of the flap
        self.flap_tip = [(ny - 1 + nf) * nx + i for i in range(nx)]
        self.flap_all = [(ny - 1 + k) * nx + i for k in range(1, nf + 1) for i in range(nx)]
        c, s = np.cos(mesh["yaw"]), np.sin(mesh["yaw"])
        self.R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ mesh["tilt"]

    def verts(self, data, which):
        f = self.fid[which]
        a, n = self.m.flex_vertadr[f], self.m.flex_vertnum[f]
        return data.flexvert_xpos[a:a + n]

    def to_bag(self, p):
        return (np.asarray(p) - self.mesh["pos"]) @ self.R

    def to_world(self, p):
        return self.mesh["pos"] + self.R @ np.asarray(p)

    def vertex_body(self, which, i):
        return f"{self.mesh['prefix']}{which}_{i}"

    def mouth_opening(self, data):
        """Largest gap (m) between the front lip and the back panel at the mouth, over the lip vertices."""
        f, b = self.verts(data, "front"), self.verts(data, "back")
        return float(max(np.linalg.norm(f[i] - b[i]) for i in self.mouth_front[1:-1]))

    def item_inside(self, data, item_pos, item_mat, half_xy):
        """Item is in the bag: between the two panels where it lies, and between the side seams as they are now
        (lifting the mouth pulls the seams inward, so the rest-shape width is not enough).

        Between the panels: of the vertices over the item's footprint (item frame, +5 mm), most front ones are above
        the item centre and most back ones below. With none over the footprint, the 3 nearest decide.
        Returns (inside, item position in the bag frame, details)."""
        p = self.to_bag(item_pos)
        R = np.asarray(item_mat).reshape(3, 3)
        hx, hy = half_xy

        def split(which):
            rel = (self.verts(data, which) - item_pos) @ R
            over = (np.abs(rel[:, 0]) < hx + 0.005) & (np.abs(rel[:, 1]) < hy + 0.005)
            z = rel[over, 2] if over.sum() else rel[np.argsort(np.hypot(rel[:, 0], rel[:, 1]))[:3], 2]
            return float((z > 0).mean()), int(over.sum())

        f_above, nf = split("front")
        b_above, nb = split("back")
        back = np.array([self.to_bag(v) for v in self.verts(data, "back")])
        nx = self.mesh["nx"]
        body = np.arange(len(back)) < nx * self.mesh["ny"]          # seam rows only, not the flap
        col = np.arange(len(back)) % nx
        sx = []
        for c in (0, nx - 1):
            seam = back[body & (col == c)]
            sx.append(seam[np.argmin(np.abs(seam[:, 1] - p[1])), 0])
        L = self.mesh["params"]["length"]
        within = sx[0] < p[0] < sx[1] and -L < p[1] < -min(hx, hy)
        between = f_above >= 0.6 and b_above <= 0.4
        info = dict(front_above=round(f_above, 2), back_above=round(b_above, 2), seams_mm=[round(v * 1000) for v in sx])
        return bool(within and between), p, info

    def flap_closed(self, data, glued=None):
        """Flap folded over: flap tip vertices lie on the mouth side's inner region (bag-frame y < 0, i.e. back over
        the front panel), low (within 15 mm of the front panel below them), for >= 70 % of the tip vertices."""
        tip = np.array([self.to_bag(v) for v in self.verts(data, "back")[self.flap_tip]])
        f = np.array([self.to_bag(v) for v in self.verts(data, "front")])
        ok = 0
        for t in tip[1:-1]:
            if t[1] > -0.005:
                continue
            k = np.argmin(np.hypot(f[:, 0] - t[0], f[:, 1] - t[1]))
            if abs(t[2] - f[k, 2]) < 0.015:
                ok += 1
        frac = ok / max(1, len(tip) - 2)
        return frac >= 0.7, frac


# Contact bits: 1 = everything (MuJoCo default), 2 = "work surface only". A work-surface plane with contype 2 /
# conaffinity 2 holds up the bag (contype 3) and the item, while the arms (bit 1 only) pass through it.
SURFACE_BITS = 2
FLEX_BITS = 3
# 8 = "touches film only": the film also has it in its conaffinity, nothing else does. A task gives the robot hand
# film-only collision shapes with contype HAND_BITS, conaffinity 0 (NOR-209: without them the film passed through the
# finger meshes), and they touch nothing else: not the item, not the arm's own links, not the board.
HAND_BITS = 8


class AttachPool:
    """Grasp / glue assist: a pool of `connect` equalities from one body (a finger) to any body chosen at run time
    (a flex vertex). Activated when the gripper closes with film between the pads, released when it opens.

    Why: a parallel gripper pinching a 50 um film lying flat needs the film to buckle into a fold narrower than the
    mesh spacing (~34 mm here), which a shell this coarse cannot do, so a pure friction pinch slides off. The real
    gripper pinches film fine. This assist stands in for that, and README says so. Reusable for any flex task and for
    teleop (same call on the grip button)."""

    def __init__(self, spec, body1, n, placeholder, name):
        self.name, self.n = name, n
        for k in range(n):
            spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, name=f"{name}_{k}", name1=body1, name2=placeholder,
                              objtype=mujoco.mjtObj.mjOBJ_BODY, data=np.zeros(12), active=False,
                              solref=[0.01, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])

    @classmethod
    def from_model(cls, model, name):
        """The pool `name` in a compiled model (counts the equalities called name_0, name_1, ...)."""
        self = cls.__new__(cls)
        self.name = name
        self.n = sum(1 for k in range(model.neq) if model.equality(k).name.startswith(f"{name}_"))
        return self.bind(model)

    def bind(self, model):
        self.m = model
        self.ids = [model.equality(f"{self.name}_{k}").id for k in range(self.n)]
        self.b1 = model.eq_obj1id[self.ids[0]]
        return self

    def attached(self, data):
        return [int(self.m.eq_obj2id[e]) for e in self.ids if data.eq_active[e]]

    def attach(self, data, body2, body1=None, offset=None, solref=None):
        """Hold body2 where it is now relative to body1 (default: the pool's own body1), or, with `offset` (world
        vector), pull it to body1 + offset. `solref` softens the pull. False if the pool is full."""
        for e in self.ids:
            if not data.eq_active[e]:
                b1 = self.b1 if body1 is None else body1
                R1 = data.xmat[b1].reshape(3, 3)
                self.m.eq_obj1id[e] = b1
                self.m.eq_obj2id[e] = body2
                rel = data.xpos[body2] - data.xpos[b1] if offset is None else np.asarray(offset, float)
                self.m.eq_data[e, 0:3] = R1.T @ rel
                if solref is not None:
                    self.m.eq_solref[e] = solref
                self.m.eq_data[e, 3:6] = 0.0
                data.eq_active[e] = 1
                return True
        return False

    def release(self, data):
        for e in self.ids:
            data.eq_active[e] = 0

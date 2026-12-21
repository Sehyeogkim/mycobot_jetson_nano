"""NOR-209: measure every film penetration per physics step in one scripted episode.

usage: measure.py bag_pack|zip_pack SEED OUT.npz [--every N]
Categories (depth in mm, > 0 = penetrating):
  item      film surface point inside the item box (sampled on every triangle, so a coarse triangle cutting a box
            corner counts even with all three vertices outside)
  finger    film surface point inside the convex hull of a finger's visual mesh (link7 / link8)
  armcap    film vertex closer than radius to an arm collision capsule (links 3..6)
  hand      film surface point inside the convex hull of link5 / link6 visual mesh (wrist, camera)
  board     film vertex below the board plane (signed normal distance)
  filmfilm  front-panel edges crossing back-panel triangles (count) and flex-flex contact dist < 0
  contact   MuJoCo contact dist < 0 per pair kind (flex-item, flex-arm, flex-flex, flex-plane)
Also: grasp-welded vertices and their depth in the finger hull.
"""
import sys, pathlib, time, json
import numpy as np
import mujoco

SIM = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIM)); sys.path.insert(0, str(SIM / "tasks"))
import bag_pack, zip_pack  # noqa
from policy import CONTROL_HZ  # noqa

# barycentric samples per triangle (incl. vertices, edge midpoints, interior)
_B = []
N = 5
for i in range(N + 1):
    for j in range(N + 1 - i):
        _B.append((i / N, j / N, 1 - i / N - j / N))
BARY = np.array(_B)


def hull_planes(m, g):
    """Convex hull face planes (n, d) in the geom frame from MuJoCo's mesh graph: inside <=> n.x + d <= 0."""
    mid = m.geom_dataid[g]
    va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    V = m.mesh_vert[va:va + vn].astype(float)
    ga = m.mesh_graphadr[mid]
    G = m.mesh_graph
    nv, nf = G[ga], G[ga + 1]
    off = ga + 2 + nv + nv + nv + 3 * nf
    faces = G[off:off + 3 * nf].reshape(nf, 3)
    P = V[faces]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    c = V.mean(0)
    d = -(n * P[:, 0]).sum(1)
    flip = (n @ c + d) > 0
    n[flip] *= -1; d[flip] *= -1
    return n, d


class MeshSolid:
    """Inside test against a geom's actual (visual) triangle mesh: generalized winding number > 0.5.
    depth = distance to the nearest mesh vertex (meshes are dense: ~1 mm spacing on the fingers)."""

    def __init__(self, m, g):
        mid = m.geom_dataid[g]
        va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        self.V = m.mesh_vert[va:va + vn].astype(float)
        self.F = m.mesh_face[fa:fa + fn]
        self.lo, self.hi = self.V.min(0), self.V.max(0)

    def depth(self, loc):
        """loc: (P,3) points in the geom frame -> depth (P,) in m, 0 outside."""
        out = np.zeros(len(loc))
        sel = np.all((loc > self.lo) & (loc < self.hi), axis=1)
        if not sel.any():
            return out
        P = loc[sel]
        a = self.V[self.F[:, 0]][None] - P[:, None]
        b = self.V[self.F[:, 1]][None] - P[:, None]
        c = self.V[self.F[:, 2]][None] - P[:, None]
        la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
        num = (a * np.cross(b, c)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (a * c).sum(-1) * lb + (b * c).sum(-1) * la
        w = np.arctan2(num, den).sum(1) * 2 / (4 * np.pi)
        inside = np.abs(w) > 0.5
        dep = np.zeros(len(P))
        if inside.any():
            Q = P[inside]
            dep[inside] = np.sqrt(((Q[:, None] - self.V[None]) ** 2).sum(-1).min(1))
        out[sel] = dep
        return out


def seg_tri(p0, p1, A, B, C):
    """All segments (S) x triangles (T): bool (S, T) if segment crosses triangle interior (Moller-Trumbore)."""
    e1, e2 = B - A, C - A                                  # (T,3)
    dvec = p1 - p0                                         # (S,3)
    h = np.cross(dvec[:, None, :], e2[None])               # (S,T,3)
    a = (e1[None] * h).sum(-1)
    ok = np.abs(a) > 1e-12
    f = np.where(ok, 1.0 / np.where(ok, a, 1), 0)
    s = p0[:, None, :] - A[None]
    u = f * (s * h).sum(-1)
    q = np.cross(s, e1[None])
    v = f * (dvec[:, None, :] * q).sum(-1)
    t = f * (e2[None] * q).sum(-1)
    eps = 1e-6
    return ok & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


def main():
    task_name, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
    if task_name == "bag_pack":
        mod, env = bag_pack, bag_pack.BagEnv(bag_pack.TASK, seed=seed)
    else:
        mod, env = zip_pack, zip_pack.ZipEnv(zip_pack.TASK, seed=seed)
    task = env.task
    m, d = env.m, env.d
    S = mod.STATION
    board = d.geom("riser_plane")
    origin = board.xpos.copy()
    normal = board.xmat.reshape(3, 3)[:, 2].copy()
    hx, hy, hz = np.array(S["item_size"]) / 2
    fid = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, f"bag/{k}") for k in ("back", "front")}
    flex_tris = {}
    for k, f in fid.items():
        ea, en = m.flex_elemadr[f], m.flex_elemnum[f]
        da = m.flex_elemdataadr[f]
        flex_tris[k] = m.flex_elem[da:da + 3 * en].reshape(en, 3)
    rad = m.flex_radius[fid["back"]]
    # hull-tested geoms: finger meshes (link7/8) and wrist meshes (link5/6), both arms
    hulls = []
    for g in range(m.ngeom):
        b = m.body(m.geom_bodyid[g]).name
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and b.split("/")[-1] in ("link5", "link6", "link7", "link8") \
                and b[:2] in ("a/", "b/") and m.geom_group[g] == 2:
            kind = "finger" if b.endswith(("link7", "link8")) else "hand"
            hulls.append((g, b, kind, MeshSolid(m, g), None))
    caps = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE and m.geom_contype[g] & 1
            and m.body(m.geom_bodyid[g]).name[:2] in ("a/", "b/")]
    item_g = m.geom("item_box").id
    plane_g = m.geom("riser_plane").id
    # seam partners: exclude crossings between triangles sharing a sealed seam vertex pair
    seam_f = set(fi for _, fi in task.mesh["seams"])
    fe = set()
    for t in flex_tris["front"]:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            fe.add((min(a, b), max(a, b)))
    fedges = np.array(sorted(fe))
    btris = flex_tris["back"]

    env.reset(seed)
    env.start()
    names = ["item", "finger", "hand", "armcap", "board", "c_item", "c_arm", "c_flexflex", "c_plane", "c_pad",
             "cross", "weld_in_finger", "item_board"]
    T = []
    release_clearance = []
    rec = {k: [] for k in names}
    who = {k: [] for k in names}
    states, eqs, st_t = [], [], []
    spec_state = mujoco.mjtState.mjSTATE_INTEGRATION
    t_end = task.episode_seconds
    wall = time.time()
    step = 0
    ctrl_dt = 1.0 / CONTROL_HZ
    while d.time < t_end:
        if env.running and d.time >= env.next_ctrl:
            env.apply(env.policy.act(env.obs(False, False)))
            env.next_ctrl += ctrl_dt
            st = np.zeros(mujoco.mj_stateSize(m, spec_state)); mujoco.mj_getState(m, d, st, spec_state)
            states.append(st); st_t.append(d.time)
            eqs.append((m.eq_obj1id.copy(), m.eq_obj2id.copy(), m.eq_data.copy(), m.eq_solref.copy()))
        mujoco.mj_step(m, d)
        step += 1
        if task.hand_film and env.policy.arms["b"].phase == "B: drop item":
            # Use actual tip collision box corners, including wrist tilt, at every step.
            heights = []
            for link in ("link7", "link8"):
                g = m.geom(f"b/{link}_film2").id
                z_axis = d.geom_xmat[g].reshape(3, 3)[2]
                heights.append(d.geom_xpos[g, 2] - np.abs(z_axis) @ m.geom_size[g])
            lip = task.helper.verts(d, "front")[task.helper.mouth_front]
            release_clearance.append(min(heights) - lip[:, 2].max())
        if getattr(env.policy, "finished", False) and d.time > env.policy.finished_at + 1.0:
            break
        if step % every:
            continue
        T.append(d.time)
        V = {k: d.flexvert_xpos[m.flex_vertadr[f]:m.flex_vertadr[f] + m.flex_vertnum[f]].copy() for k, f in fid.items()}
        samp = {k: np.einsum("sb,tbx->tsx", BARY, V[k][flex_tris[k]]).reshape(-1, 3) for k in V}
        allp = np.vstack([samp["back"], samp["front"]])
        allv = np.vstack([V["back"], V["front"]])
        # item
        R = d.geom_xmat[item_g].reshape(3, 3); c = d.geom_xpos[item_g]
        rel = (allp - c) @ R
        dep = np.min(np.array([hx, hy, hz]) - np.abs(rel), axis=1)
        rec["item"].append(max(0.0, dep.max())); who["item"].append(int(np.argmax(dep)))
        # item below board
        corners = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        rec["item_board"].append(max(0.0, -((c + corners @ R.T - origin) @ normal).min()))
        who["item_board"].append(0)
        # hulls
        best = {"finger": (0.0, -1), "hand": (0.0, -1)}
        for g, b, kind, n_, d_ in hulls:
            Rg = d.geom_xmat[g].reshape(3, 3); cg = d.geom_xpos[g]
            loc = (allp - cg) @ Rg
            dp = n_.depth(loc)
            k = int(np.argmax(dp))
            if dp[k] > best[kind][0]:
                best[kind] = (float(dp[k]), g)
        for kind in ("finger", "hand"):
            rec[kind].append(best[kind][0]); who[kind].append(best[kind][1])
        # arm capsules: vertex distance to segment < radius(capsule) + film radius
        bc = (0.0, -1)
        for g in caps:
            Rg = d.geom_xmat[g].reshape(3, 3); cg = d.geom_xpos[g]
            r, hl = m.geom_size[g][0], m.geom_size[g][1]
            loc = (allv - cg) @ Rg
            z = np.clip(loc[:, 2], -hl, hl)
            dist = np.linalg.norm(loc - np.stack([0 * z, 0 * z, z], 1), axis=1)
            pen = (r - dist).max()          # film mid-surface inside the capsule
            if pen > bc[0]:
                bc = (float(pen), g)
        rec["armcap"].append(bc[0]); who["armcap"].append(bc[1])
        # board
        height = (allv - origin) @ normal
        rec["board"].append(max(0.0, -height.min())); who["board"].append(int(np.argmin(height)))
        # contacts
        cm = {"c_item": (0.0, -1), "c_arm": (0.0, -1), "c_flexflex": (0.0, -1), "c_plane": (0.0, -1), "c_pad": (0.0, -1)}
        for i in range(d.ncon):
            con = d.contact[i]
            if con.flex[0] < 0 and con.flex[1] < 0:
                continue
            dist = con.dist
            if dist >= 0:
                continue
            if con.flex[0] >= 0 and con.flex[1] >= 0:
                key, other = "c_flexflex", -1
            else:
                other = con.geom[0] if con.geom[0] >= 0 else con.geom[1]
                bn = m.body(m.geom_bodyid[other]).name
                key = ("c_item" if other == item_g else "c_plane" if other == plane_g else
                       "c_pad" if m.geom_contype[other] == 4 else "c_arm")
            if -dist > cm[key][0]:
                cm[key] = (float(-dist), int(other))
        for k, (v, o) in cm.items():
            rec[k].append(v); who[k].append(o)
        # film-film crossings (every 10 ms enough; cheap anyway)
        if step % 5 == 0:
            p0, p1 = V["front"][fedges[:, 0]], V["front"][fedges[:, 1]]
            A, B, C = (V["back"][btris[:, j]] for j in range(3))
            X = seg_tri(p0, p1, A, B, C)
            # exclude pairs where the front edge touches a seam vertex whose back partner is in the triangle
            if X.any():
                si, ti = np.nonzero(X)
                keep = []
                for s_, t_ in zip(si, ti):
                    ev = set(fedges[s_]); tv = set(btris[t_])
                    if (ev & seam_f) and (ev & tv):    # seam pair: same index in both panels
                        continue
                    keep.append((s_, t_))
                rec["cross"].append(len(keep)); who["cross"].append(int(keep[0][0]) if keep else -1)
            else:
                rec["cross"].append(0); who["cross"].append(-1)
        else:
            rec["cross"].append(rec["cross"][-1] if rec["cross"] else 0); who["cross"].append(-1)
        # grasp-welded vertices inside finger hulls
        wd = 0.0
        for arm in ("a", "b"):
            for bid in env.pools[arm].attached(d):
                p = d.xpos[bid]
                for g, b, kind, n_, d_ in hulls:
                    if kind != "finger" or not b.startswith(arm + "/"):
                        continue
                    loc = (p - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
                    wd = max(wd, float(n_.depth(loc[None])[0]))
        rec["weld_in_finger"].append(wd); who["weld_in_finger"].append(0)
    wall = time.time() - wall
    ok, info = task.success(m, d)
    T = np.array(T)
    summary = {"task": task_name, "seed": seed, "success": ok, "sim_s": round(d.time, 2), "wall_s": round(wall, 1),
               "film_radius_mm": rad * 1000, "cats": {}}
    summary["hand_film"] = task.hand_film
    if release_clearance:
        summary["min_tip_above_lip_at_release_mm"] = round(float(min(release_clearance)) * 1000, 2)
    for k in names:
        a = np.array(rec[k]) * (1 if k == "cross" else 1000)
        i = int(np.argmax(a))
        w = who[k][i]
        if k in ("finger", "hand", "armcap") and w >= 0:
            wn = m.body(m.geom_bodyid[w]).name
        elif k.startswith("c_") and w >= 0:
            wn = m.body(m.geom_bodyid[w]).name + "/" + (m.geom(w).name or str(w))
        else:
            wn = ""
        thr = 0 if k == "cross" else 0.5
        pen = a > thr
        # contiguous episodes
        segs = []
        if pen.any():
            idx = np.nonzero(pen)[0]
            start = idx[0]; prev = idx[0]
            for j in idx[1:]:
                if T[j] - T[prev] > 0.05:
                    segs.append((round(T[start], 2), round(T[prev], 2))); start = j
                prev = j
            segs.append((round(T[start], 2), round(T[prev], 2)))
        summary["cats"][k] = {"max": round(float(a.max()), 2), "t_max": round(float(T[i]), 3), "who": wn,
                              "steps_over": int(pen.sum()), "steps_over_2mm": int((a > (0 if k == "cross" else 2)).sum()),
                              "n_steps": len(T), "spans": segs[:12], "n_spans": len(segs)}
    np.savez_compressed(out, T=T, **{k: np.array(v) for k, v in rec.items()},
                        **{"who_" + k: np.array(v) for k, v in who.items()},
                        st=np.array(states), st_t=np.array(st_t),
                        eq1=np.array([e[0] for e in eqs]), eq2=np.array([e[1] for e in eqs]),
                        eqd=np.array([e[2] for e in eqs]), eqs=np.array([e[3] for e in eqs]))
    print(json.dumps(summary, indent=1))
    pathlib.Path(out).with_suffix(".json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

"""Render saved control-tick states with penetrations highlighted.

render_pen.py TASK NPZ OUT_PREFIX --stills t1,t2,... [--clip t0:t1] [--labels a,b,...]
Left: normal render (as the policy cameras draw it). Right: same view, fingers/wrist drawn see-through, film points that
are inside a finger / wrist mesh in red, inside the item box in yellow, grasp-welded vertices in cyan.
"""
import sys, pathlib, subprocess
import numpy as np
import mujoco
from PIL import Image, ImageDraw

P = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import measure  # noqa
from measure import SIM, BARY, MeshSolid  # noqa
import bag_pack, zip_pack  # noqa

W, H = 560, 420


def setup(task_name):
    if task_name == "bag_pack":
        env = bag_pack.BagEnv(bag_pack.TASK, seed=100); S = bag_pack.STATION
    else:
        env = zip_pack.ZipEnv(zip_pack.TASK, seed=100); S = zip_pack.STATION
    return env, S


def load_state(env, z, k):
    m, d = env.m, env.d
    m.eq_obj1id[:] = z["eq1"][k]; m.eq_obj2id[:] = z["eq2"][k]; m.eq_data[:] = z["eqd"][k]; m.eq_solref[:] = z["eqs"][k]
    mujoco.mj_setState(m, d, z["st"][k], mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(m, d)


class Probe:
    def __init__(self, env, S):
        m = env.m
        self.env, self.S = env, S
        self.fid = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, f"bag/{k}") for k in ("back", "front")}
        self.tris = {}
        for k, f in self.fid.items():
            da, en = m.flex_elemdataadr[f], m.flex_elemnum[f]
            self.tris[k] = m.flex_elem[da:da + 3 * en].reshape(en, 3)
        self.solids = []
        for g in range(m.ngeom):
            b = m.body(m.geom_bodyid[g]).name
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and b[:2] in ("a/", "b/") and m.geom_group[g] == 2 \
                    and b.split("/")[-1] in ("link5", "link6", "link7", "link8"):
                self.solids.append((g, MeshSolid(m, g)))
        self.item = m.geom("item_box").id

    def points(self):
        m, d = self.env.m, self.env.d
        V = {k: d.flexvert_xpos[m.flex_vertadr[f]:m.flex_vertadr[f] + m.flex_vertnum[f]] for k, f in self.fid.items()}
        allp = np.vstack([np.einsum("sb,tbx->tsx", BARY, V[k][self.tris[k]]).reshape(-1, 3) for k in V])
        red = np.zeros(len(allp))
        for g, s in self.solids:
            loc = (allp - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
            red = np.maximum(red, s.depth(loc))
        R = d.geom_xmat[self.item].reshape(3, 3)
        rel = (allp - d.geom_xpos[self.item]) @ R
        half = np.array(self.S["item_size"]) / 2
        yel = np.clip(np.min(half - np.abs(rel), axis=1), 0, None)
        weld = [d.xpos[b] for arm in ("a", "b") for b in self.env.pools[arm].attached(d)]
        return allp, red, yel, np.array(weld).reshape(-1, 3)


def add_sphere(scn, pos, r, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, r, r]), np.asarray(pos, float),
                        np.eye(3).ravel(), np.array(rgba, np.float32))
    scn.ngeom += 1


def frame(env, probe, rends, cam, label):
    m, d = env.m, env.d
    allp, red, yel, weld = probe.points()
    opt = mujoco.MjvOption(); opt.sitegroup[:] = 0
    r = rends
    r.update_scene(d, camera=cam, scene_option=opt)
    left = r.render().copy()
    # see-through hand + markers
    saved = m.geom_rgba.copy(); savedm = m.mat_rgba.copy()
    hand = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.split("/")[-1] in ("link5", "link6", "link7", "link8")
            and m.geom_group[g] == 2]
    for g in hand:
        m.geom_rgba[g] = [0.55, 0.6, 0.7, 0.28]
        m.geom_matid[g] = m.geom_matid[g]
    matids = set(int(m.geom_matid[g]) for g in hand if m.geom_matid[g] >= 0)
    for k in matids:
        m.mat_rgba[k, 3] = 0.28
    r.update_scene(d, camera=cam, scene_option=opt)
    sc = r.scene
    for p, v in zip(allp[red > 0.0005], red[red > 0.0005]):
        add_sphere(sc, p, 0.0018, [1, 0.05, 0.05, 1])
    for p in allp[yel > 0.0005]:
        add_sphere(sc, p, 0.0015, [1, 0.85, 0.0, 1])
    for p in weld:
        add_sphere(sc, p, 0.003, [0, 0.9, 1, 1])
    right = r.render().copy()
    m.geom_rgba[:] = saved; m.mat_rgba[:] = savedm
    img = Image.fromarray(np.hstack([left, np.full((H, 6, 3), 255, np.uint8), right]))
    dr = ImageDraw.Draw(img)
    txt = (f"{label}  t={d.time:5.2f}s  film in finger/wrist mesh: max {red.max()*1000:4.1f} mm ({(red > 0.0005).sum()} pts)"
           f"  in item: {yel.max()*1000:3.1f} mm  welds: {len(weld)}")
    dr.rectangle([0, 0, img.width, 18], fill=(0, 0, 0))
    dr.text((6, 3), txt, fill=(255, 255, 255))
    dr.text((W + 12, H - 16), "red = film inside hand mesh, yellow = in item, cyan = grasp weld", fill=(255, 255, 255))
    return img


def make_cam(lookat, az, el, dist):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat; c.azimuth = az; c.elevation = el; c.distance = dist
    return c


def main():
    task_name, npz, out = sys.argv[1], sys.argv[2], sys.argv[3]
    args = sys.argv[4:]
    env, S = setup(task_name)
    z = np.load(npz)
    st_t = z["st_t"]
    probe = Probe(env, S)
    r = mujoco.Renderer(env.m, height=H, width=W)
    views = {}
    if "--views" in args:   # t:x,y,z:az:el:dist;...
        for v in args[args.index("--views") + 1].split(";"):
            t, xyz, az, el, dist = v.split(":")
            views[float(t)] = (xyz, float(az), float(el), float(dist))
    if "--stills" in args:
        imgs = []
        for t in sorted(views):
            k = int(np.argmin(np.abs(st_t - t)))
            load_state(env, z, k)
            xyz, az, el, dist = views[t]
            if xyz == "auto":
                allp, red, yel, weld = probe.points()
                look = allp[red > 0.0005].mean(0) if (red > 0.0005).any() else env.d.body("item").xpos
            else:
                look = [float(a) for a in xyz.split(",")]
            imgs.append(frame(env, probe, r, make_cam(look, az, el, dist), task_name))
        sheet = Image.new("RGB", (imgs[0].width, sum(i.height + 4 for i in imgs)), (255, 255, 255))
        y = 0
        for im in imgs:
            sheet.paste(im, (0, y)); y += im.height + 4
        sheet.save(out + "_stills.jpg", quality=88)
        print("saved", out + "_stills.jpg")
    if "--clip" in args:    # t0:t1:x,y,z:az:el:dist  (several separated by ;)
        proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                 f"{2 * W + 6}x{H}", "-r", "20", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                 "-crf", "22", out + "_clip.mp4"], stdin=subprocess.PIPE)
        for seg in args[args.index("--clip") + 1].split(";"):
            t0, t1, xyz, az, el, dist = seg.split(":")
            cam = make_cam([float(a) for a in xyz.split(",")], float(az), float(el), float(dist))
            for k in np.nonzero((st_t >= float(t0)) & (st_t <= float(t1)))[0]:
                load_state(env, z, k)
                proc.stdin.write(np.asarray(frame(env, probe, r, cam, task_name)).tobytes())
        proc.stdin.close(); proc.wait()
        print("saved", out + "_clip.mp4")


if __name__ == "__main__":
    main()

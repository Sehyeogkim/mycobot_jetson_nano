"""Zipper bag variant of Task 2 (NOR-208): put the item into a clear zip bag (지퍼백) and press the zip shut.

    .venv/bin/python piper_sim/tasks/zip_pack.py run --seed 100 -v              # one episode, print phases
    .venv/bin/python piper_sim/tasks/zip_pack.py run --seed 100 --video piper_sim/renders/zip_pack.mp4
    .venv/bin/python piper_sim/tasks/zip_pack.py eval --episodes 20 --out piper_sim/tasks/results/zip_pack_eval.json
    .venv/bin/python piper_sim/tasks/zip_pack.py stills --seed 100              # renders/zip_pack_stills.jpg
    .venv/bin/python piper_sim/tasks/zip_pack.py scene                          # write tasks/zip_pack_scene.xml
    add --no-zip to run/eval to switch the zip assist off (pressing then does nothing)

Env reuse: almost everything comes from bag_pack.py (NOR-204) unchanged: the station (riser board, mouth position,
item, its size/mass/friction), the film grasp assist (BagEnv), the yaw IK, and the first two thirds of the scripted
policy (A lifts the lip, B carries the item in under it and backs out). New here: the bag (zipbag.py: no flap, no
glue, zip pairs), the zip assist (ZipEnv) and the closing plan (ZipPackPolicy._flap_plan, which replaces the flap
fold): A, then B, press along the zip line with closed fingers.
Success (ZipPackTask.success): item inside (same test as bag_pack) and >= 80 % of the interior zip pairs joined
(pressed shut, i.e. zip weld engaged, and the two strips within ZIP_JOINED of each other), 1 s after both arms are
done. "Touching" alone is reported too (zip_touching) but does not count: an open bag lying flat touches as well.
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
from base import ARMS, run_episode  # noqa: E402
import bag_pack  # noqa: E402
from bag_pack import ITEM_BITS, PAD_BITS, BagEnv, BagPackPolicy, BagPackTask  # noqa: E402
import box_ball  # noqa: E402
import flexbag  # noqa: E402
import zipbag  # noqa: E402
from policy import GRIP_CLOSED, GRIP_OPEN  # noqa: E402

# bag_pack's station, one change: the item goes in 3.5 cm off the bag's centre line, not 5 cm. The zip bag is 2 cm
# narrower and lifting the lip pulls its side seams in, so at 5 cm the item hits the seam and pushes the bag away.
STATION = dict(bag_pack.STATION, insert_x=0.035)

ZIP_ASSIST = True       # disclosed in README: a finger pressing on a zip pair joins it (soft weld)
PRESS_R = 0.02          # m: the fingertip joins a pair when it passes within this distance (xy) of the front vertex
PRESS_H = 0.02          # m: ... and is no higher than this above it (fast mode: tcp; hand_film: the fingertip,
PRESS_H_TIP = 0.006     #    bag_pack.TIP below the tcp, no higher than PRESS_H_TIP above it)
FINGERS_SHUT = 0.003    # m: finger joint opening below which the fingers hold nothing


class ZipPackTask(BagPackTask):
    name = "zip_pack"

    def build(self, spec):
        """bag_pack's build with the zip bag in place of the mailer (station, item and pads are the same)."""
        S = STATION
        self.hand_film = bag_pack.HAND_FILM
        box_ball.add_cardboard_materials(spec)
        box_ball.apply_scene_look(spec)
        bag_pack.riser_spec(spec, S)
        h = S["riser_h"]
        self.mesh = zipbag.add_zipbag(spec, pos=[S["mouth"][0], S["mouth"][1], h])
        ix, iy, iz = S["item_size"]
        item = spec.worldbody.add_body(name="item", pos=[S["item_pos"][0], S["item_pos"][1], h + iz / 2])
        item.add_freejoint(name="item_free")
        item.add_geom(name="item_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[ix / 2, iy / 2, iz / 2],
                      mass=S["item_mass"], condim=4, friction=[S["item_friction"], 0.02, 0.001], priority=1,
                      material="kraft", contype=ITEM_BITS, conaffinity=ITEM_BITS)
        item.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0003 + ix / 2, 0.012, iz / 2 + 0.0003],
                      material="tape", **bag_pack.LOOK)
        for arm in ARMS:
            flexbag.AttachPool(spec, f"{arm}/link7", 2, "world", f"grasp_{arm}")
            for link in ("link7", "link8"):
                for k, g in enumerate(gg for gg in spec.body(f"{arm}/{link}").geoms if gg.contype):
                    g.contype, g.conaffinity = PAD_BITS, PAD_BITS
                    g.name = f"{arm}/{link}_pad{k}"
                    spec.add_pair(geomname1=g.name, geomname2="item_box", condim=4,
                                  friction=[1.0, 1.0, 0.02, 0.001, 0.001])
            if self.hand_film:
                bag_pack.add_hand_film_shapes(spec, arm)   # after the pad loop: film only, not item pads
        # The zip welds. Named "glue" because BagEnv binds and releases a pool of that name.
        if self.hand_film:
            bag_pack.stiffen_item(spec)
        flexbag.AttachPool(spec, "bag/back_0", len(self.mesh["xs"]), "world", "glue")
        return spec

    def bind(self, m):
        self.helper = zipbag.ZipHelper(m, self.mesh)

    def extra_obs(self, m, d):
        o = super().extra_obs(m, d)
        o["zip_back"] = self.helper.verts(d, "back")[self.helper.mouth_back].tolist()
        return o

    def success(self, m, d):
        h = self.helper
        ix, iy, _ = STATION["item_size"]
        inside, p, info = h.item_inside(d, d.body("item").xpos, d.body("item").xmat, (ix / 2, iy / 2))
        closed, frac, touching = h.zip_closed(d)
        welds = sum(int(d.eq_active[k]) for k in range(m.neq) if m.equality(k).name.startswith("glue_"))
        gaps = h.zip_gaps(d)
        return bool(inside and closed), {"item_inside": bool(inside), "zip_closed": bool(closed),
                                         "zip_joined": round(frac, 2), "zip_touching": round(touching, 2),
                                         "zip_welds": welds,
                                         "zip_gap_mm": [round(float(g) * 1000, 1) for g in gaps],
                                         "item_bag_frame_mm": [round(float(v) * 1000, 1) for v in p], **info}

    def policy(self):
        return ZipPackPolicy(self)


class ZipEnv(BagEnv):
    """BagEnv (film grasp assist) + the zip assist: while an arm's fingers are shut on nothing (not pinching film, not
    holding the item) and its fingertip passes low over a zip pair whose strips are within ZIP_REACH, the front strip
    vertex is welded onto the back one. Works the same for teleop (press the closed gripper along the zip)."""

    def reset(self, seed=None):
        self.zipped = set()
        super().reset(seed)

    def apply(self, action):
        super().apply(action)
        if not (self._ready and self.running and ZIP_ASSIST):
            return
        h, d = self.task.helper, self.d
        b, f = h.verts(d, "back"), h.verts(d, "front")
        lift = np.array([0.0, 0.0, 2 * h.mesh["params"]["radius"] + 0.0005])
        if getattr(self.task, "hand_film", False):
            low = lambda z_tcp, z_v: z_tcp - bag_pack.TIP < z_v + PRESS_H_TIP  # noqa: E731
        else:
            low = lambda z_tcp, z_v: z_tcp < z_v + PRESS_H  # noqa: E731
        for arm, a in action.items():
            # a bare fingertip press: gripper commanded shut, fingers shut on nothing (not on the item), holding no film
            if a[6] > self.CLOSE_CMD or d.joint(f"{arm}/joint7").qpos[0] > FINGERS_SHUT or self.pools[arm].attached(d):
                continue
            tcp = d.site(f"{arm}/tcp").xpos
            for i, j in h.zip_pairs:
                if j in self.zipped:
                    continue
                if (np.hypot(*(tcp[:2] - f[j, :2])) < PRESS_R and low(tcp[2], f[j, 2])
                        and np.linalg.norm(f[j] - b[i]) < zipbag.ZIP_REACH
                        and self.glue.attach(d, self.m.body(h.vertex_body("front", j)).id,
                                             body1=self.m.body(h.vertex_body("back", i)).id, offset=lift,
                                             solref=zipbag.ZIP_SOLREF)):
                    self.zipped.add(j)


class ZipPackPolicy(BagPackPolicy):
    """bag_pack's policy up to "item in, A let go of the lip"; then the zip is pressed shut instead of the flap fold:
    A presses from its end of the zip to just past the middle, lifts away; B then presses from the other end to just
    past the middle. One arm at a time so the hands never meet over the middle."""
    name = "scripted zip pack"
    INSERT_Z = 0.028       # bag_pack slides the item in at 0.020 (item bottom ~3 mm up) over the mailer's flap, which
                           # lies on the board in front of the mouth. The zip bag has only a 12 mm strip there, so the
                           # item would catch the back panel's edge and push it in: go in 8 mm higher and drop it.
    ZIP_Z = 0.012          # tcp above the board while pressing (fast mode: fingertips 8 mm into the board)
    FILM_Z = dict(BagPackPolicy.FILM_Z,
                  INSERT_Z=0.032,  # 7 mm over bag_pack's FILM_Z insert height, as in the fast mode
                  ZIP_Z=0.024)     # fingertips on the zip line (strip tops ~5 mm up), 1 mm into it
    OVERLAP = 0.012        # each arm presses this far past the middle
    END_IN = 0.012         # start this far in from the sealed end

    def _insert_plan(self, obs):
        """bag_pack's insert plan, read with this module's STATION (it looks up bag_pack.STATION when called)."""
        saved, bag_pack.STATION = bag_pack.STATION, STATION
        try:
            return super()._insert_plan(obs)
        finally:
            bag_pack.STATION = saved

    def _flap_plan(self, obs, arm):        # replaces the flap fold of bag_pack (called at the same point)
        h = STATION["riser_h"]
        back, lip = np.array(obs["task"]["zip_back"]), np.array(obs["task"]["lip"])
        line = (back + lip) / 2                         # zip line as it is now
        x_c = float(np.median(line[:, 0]))
        L = arm.upper()
        sgn = -1.0 if arm == "a" else 1.0               # A takes the -x half, B the +x half
        end = line[0] if arm == "a" else line[-1]
        start = np.array([end[0] - sgn * self.END_IN, end[1], h + self.ZIP_Z])
        pts = [p for p in line[1:-1] if sgn * (p[0] - x_c) > -self.OVERLAP]
        pts.sort(key=lambda p: -sgn * p[0])             # from the end toward the middle
        stop = np.array([x_c - sgn * self.OVERLAP, np.interp(x_c, line[:, 0], line[:, 1]), h + self.ZIP_Z])
        steps = [("grip", GRIP_OPEN, f"{L}: open"),
                 ("call", lambda o: self._yaw(arm, [0.0, 1.0, 0.0]), f"{L}: turn wrist"),
                 ("grip", GRIP_CLOSED, f"{L}: close fingers"),
                 ("move", start + [0, 0, 0.06], f"{L}: above zip end")]
        if arm == "b":
            steps.append(self._wait("zip_a"))
        steps.append(("move", start, f"{L}: down on zip", 0.06))
        for p in pts:
            steps.append(("move", [p[0], p[1], h + self.ZIP_Z], f"{L}: press zip", 0.05))
        steps += [("move", stop, f"{L}: press zip", 0.05),
                  ("move", stop + [0, 0, 0.07], f"{L}: up", 0.08),
                  self._flag(f"zip_{arm}"),
                  ("grip", GRIP_OPEN, f"{L}: open"),
                  ("home", None, f"{L}: home")]
        return steps


TASK = ZipPackTask()
STILLS = ((0.6, "start"), (12.5, "item going in"), (22.0, "A presses its half of the zip"),
          (25.7, "B presses the other half"), (29.5, "done"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval", "scene", "stills"])
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--video")
    ap.add_argument("--out")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--no-zip", action="store_true", help="no zip assist: pressing joins nothing")
    ap.add_argument("--hand-film", choices=["on", "off"], help="as bag_pack.py: hand touches the film (on) or not")
    a = ap.parse_args()
    global ZIP_ASSIST
    ZIP_ASSIST = not a.no_zip
    if a.hand_film:
        bag_pack.HAND_FILM = a.hand_film == "on"
    if a.cmd == "scene":
        print("wrote", TASK.write_scene(HERE / "zip_pack_scene.xml"))
        return
    env = ZipEnv(TASK, seed=a.seed)
    if a.cmd == "stills":
        bag_pack.STILLS = STILLS
        out = bag_pack.stills(env, a.seed, HERE.parent / "renders" / "zip_pack_stills.jpg")
        from PIL import Image, ImageDraw                     # bag_pack.stills titles the sheet "bag_pack": retitle
        im = Image.open(out)
        dr = ImageDraw.Draw(im)
        ok, _ = env.task.success(env.m, env.d)
        dr.rectangle([0, 0, im.width, 28], fill=(250, 250, 248))
        dr.text((10, 8), f"zip_pack seed {a.seed}: columns cam3 | A wrist | B wrist; success at {env.d.time:.1f} s: {ok}",
                fill=(0, 0, 0))
        im.save(out, quality=88)
        print("saved", out)
        return
    if a.cmd == "run":
        print(json.dumps(run_episode(TASK, a.seed, video=a.video, env=env, verbose=a.v)))
        return
    results = []
    for s in range(a.first_seed, a.first_seed + a.episodes):
        r = run_episode(TASK, s, env=env)
        results.append(r)
        print(json.dumps(r), flush=True)
    n = sum(r["success"] for r in results)
    summary = {"task": TASK.name, "episodes": len(results), "success_rate": n / len(results), "zip_assist": ZIP_ASSIST,
               "item_inside": sum(r["item_inside"] for r in results),
               "zip_closed": sum(r["zip_closed"] for r in results), "results": results}
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(summary, indent=1))
    print(f"zip_pack: success {n}/{len(results)} = {n / len(results):.0%}")


if __name__ == "__main__":
    main()

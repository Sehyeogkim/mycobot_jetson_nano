"""A clear plastic zipper bag (지퍼백) as MuJoCo flex shells (NOR-208). Reusable: nothing here knows about the arms.

Built on flexbag.py (NOR-204's mailer bag): the same two film panels sealed on three sides, the same film material,
the same mesh builder and run-time helper (BagHelper). What is new here:
  - no fold-over flap: the back panel goes only 12 mm past the mouth (the strip above the zip);
  - no glue on the outside (adhesion 0);
  - the zip: the mouth row of the back panel and the mouth row of the front panel are the two zip strips. Vertex i of
    one strip pairs with vertex i of the other. ZipHelper says which pairs are joined (close together now) and the
    zip assist (zip_pack.ZipEnv) joins a pair when a finger presses on it.

Why the zip is an assist: a real zip closes because two plastic profiles snap together under a finger. A 33 mm
shell mesh has no profile to snap, so "pressed shut" is a soft connect weld made when a pressing fingertip passes
over a pair whose strips are already close (ZIP_REACH). README says so. Frame as flexbag: origin = mouth centre on
the board, +y out of the mouth, the bag body toward -y.
"""
import numpy as np

import flexbag

# GUESS = not measured. A common 20 x 25 cm clear zip bag ("large" size), lying flat with the zip toward the arms.
ZIPBAG = dict(flexbag.BAG,
              width=0.20,        # GUESS
              length=0.25,       # GUESS: bottom seam to the zip (the strip above the zip is left out)
              flap=0.012,        # GUESS: the back panel's strip above the zip (12 mm). Not a flap: it only keeps the
                                 # back panel's edge past the zip; with the edges flush, lifting the front lip drags
                                 # the back edge up with it (IPC edge-on-edge contact) and the item goes under the bag.
                                 # The front strip above the zip is left out (the arm pinches the front lip there).
              mass=0.03,         # NUMERIC GUESS, same reason as flexbag.BAG (real 20x25 cm 60 um PE: ~5.5 g)
              adhesion=0.0)      # no glue strip; the zip is the closure

ZIP_REACH = 0.03       # m: a pressing finger joins a pair only if its two strips are this close already
ZIP_JOINED = 0.006     # m: a pair counts as joined when its vertices are this close (film contact gap is ~3.5 mm)
ZIP_SOLREF = [0.03, 1.0]


def add_zipbag(spec, pos, yaw=0.0, p=ZIPBAG, prefix="bag/"):
    """flexbag.add_bag with the zip bag's parameters: same mesh builder, film, seams and solver settings. The short
    "flap" row of the mesh is the back strip above the zip."""
    return flexbag.add_bag(spec, pos, yaw=yaw, p=p, prefix=prefix)


class ZipHelper(flexbag.BagHelper):
    """BagHelper (vertices, item inside) + the zip pairs."""

    def __init__(self, model, mesh):
        super().__init__(model, mesh)
        self.zip_pairs = list(zip(self.mouth_back, self.mouth_front))[1:-1]   # the two ends are sealed seams

    def zip_gaps(self, data):
        b, f = self.verts(data, "back"), self.verts(data, "front")
        return np.array([np.linalg.norm(f[j] - b[i]) for i, j in self.zip_pairs])

    def zip_engaged(self, data, pool="glue"):
        """Front zip vertices held by an active zip weld (the sim's stand-in for the two profiles snapped together)."""
        px, out = self.mesh["prefix"], set()
        for k in range(self.m.neq):
            if data.eq_active[k] and self.m.equality(k).name.startswith(f"{pool}_"):
                name = self.m.body(self.m.eq_obj2id[k]).name
                if name.startswith(f"{px}front_"):
                    out.add(int(name[len(px) + 6:]))
        return out

    def zip_closed(self, data, need=0.8):
        """Fraction of interior zip pairs closed: engaged (pressed shut) and the two strips touching (closer than
        ZIP_JOINED). Touching alone is not enough: an open bag lying flat has its strips touching too.
        Returns (closed: fraction >= need, fraction, fraction merely touching)."""
        touch = self.zip_gaps(data) < ZIP_JOINED
        eng = self.zip_engaged(data)
        shut = np.array([t and j in eng for t, (_, j) in zip(touch, self.zip_pairs)])
        return float(shut.mean()) >= need, float(shut.mean()), float(touch.mean())

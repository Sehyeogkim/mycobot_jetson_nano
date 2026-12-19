"""Where on the floor can one PIPER (base 31 cm up, 23 cm behind the seam) put its grasp point?

Uses the arm's own frame (x = toward the task zone). Samples random joint angles within the model's limits, keeps poses whose links stay above the floor and do not
dip into the car (rough check on link origins), and maps grasp points at pick height (centre of a can or ball,
2-8 cm above the floor). Reports any approach angle and the stricter "gripper pointing down within 30 deg".

    python piper_sim/reach.py        # writes piper_sim/renders/reach.png
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from build_scene import LAYOUT  # noqa: E402

N = 300_000
PICK_Z = (0.02, 0.08)


def main():
    L = LAYOUT
    m = mujoco.MjModel.from_xml_path(str(HERE / "agilex_piper" / "piper.xml"))
    d = mujoco.MjData(m)
    lo, hi = m.jnt_range[:6, 0], m.jnt_range[:6, 1]
    rng = np.random.default_rng(0)
    base = np.array([-L["arm_y"], 0.0, L["arm_z"]])   # one arm, its own column centred on y = 0
    links = [m.body(f"link{i}").id for i in (3, 4, 5, 6)]
    pts, down = [], []
    for q in rng.uniform(lo, hi, size=(N, 6)):
        d.qpos[:6] = q
        mujoco.mj_kinematics(m, d)
        R6 = d.xmat[links[-1]].reshape(3, 3)
        tcp = base + d.xpos[links[-1]] + R6[:, 2] * L["tcp"]
        if not PICK_Z[0] <= tcp[2] <= PICK_Z[1]:
            continue
        body = np.vstack([base + d.xpos[links], tcp])
        if (body[:, 2] < 0.03).any():
            continue
        over_car = (body[:, 0] < 0.0) & (body[:, 0] > -L["car_l"]) & (np.abs(body[:, 1]) < L["car_w"] / 2)
        if (body[over_car, 2] < L["arm_z"] + 0.02).any():
            continue
        pts.append(tcp[:2])
        down.append(-R6[2, 2] > np.cos(np.radians(30)))
    pts, down = np.array(pts), np.array(down)
    print(f"{len(pts)} poses reach pick height ({PICK_Z[0]*100:.0f}-{PICK_Z[1]*100:.0f} cm); "
          f"{down.sum()} of them with the gripper pointing down (<=30 deg)")
    for label, p in (("any angle", pts), ("pointing down", pts[down])):
        if len(p):
            print(f"  {label:14s}: x from seam {p[:, 0].min()*100:5.1f} .. {p[:, 0].max()*100:5.1f} cm, "
                  f"y {p[:, 1].min()*100:5.1f} .. {p[:, 1].max()*100:5.1f} cm, "
                  f"max distance from base {np.hypot(p[:, 0] - base[0], p[:, 1]).max()*100:.1f} cm")

    fig, ax = plt.subplots(figsize=(7, 7.5))
    tw, td = L["tile_w"], L["tile_d"]
    ax.add_patch(plt.Rectangle((-tw / 2, 0), tw, td, color="#f6c37a", alpha=0.35, lw=0))
    ax.add_patch(plt.Rectangle((-L["car_w"] / 2, -L["car_l"]), L["car_w"], L["car_l"], fc="white", ec="k"))
    for v in (-tw / 2, tw / 2):
        ax.axvline(v, color="0.5", lw=1)
    ax.axhline(0, color="0.5", lw=1)
    ax.axhline(td, color="0.5", lw=1)
    ax.scatter(pts[:, 1], pts[:, 0], s=1, c="#8fb4e3", label="reachable, any angle")
    ax.scatter(pts[down, 1], pts[down, 0], s=1, c="#1f5fbf", label="reachable, gripper down")
    b = L["basket"]
    ax.add_patch(plt.Rectangle((b["dx"] - b["size"][0] / 2, -b["y"] - b["size"][1] / 2), b["size"][0], b["size"][1],
                               fill=False, ec="#2a9", lw=2, label="basket (guess)"))
    ax.plot(0, -L["arm_y"], "ks", ms=9, label="arm base")
    ax.set_xlim(-tw / 2 - 0.05, tw / 2 + 0.05)
    ax.set_ylim(td + 0.03, -L["car_l"] - 0.03)   # task zone down, like the drawing
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)  ->  right in drawing")
    ax.set_ylabel("distance in front of the seam (m)  =  -y")
    ax.set_title("One arm's floor reach at pick height 2-8 cm (top view)")
    leg = ax.legend(loc="lower right", fontsize=8)
    for h in leg.legend_handles[:2]:
        h.set_sizes([30])
    out = HERE / "renders" / "reach.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()

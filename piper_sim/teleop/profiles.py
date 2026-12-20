"""Per-task settings for teleop and recording: which task and env, the task text, the privileged environment-state
vector, the start pose, the arm modes the operator can switch through, wrist yaw options, per-tick assists, and the
scripted policy for export_scripted.py.

    box_ball  Task 1 (NOR-205): tennis ball into a box, close the lid      -> datasets/box_ball
    bag_pack  Task 2 (NOR-204): item into a clear mailer bag, fold the flap -> datasets/bag_pack

Nothing here changes the tasks: bag_pack's assists (film grasp in BagEnv.apply, flap glue in BagEnv.press_glue) are
used as they are; only the trigger for the glue is the teleop one below (GluePress), the same for teleop and scripted
demos.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "tasks"))
from base import TaskEnv  # noqa: E402
from policy import CONTROL_HZ, ArmIK  # noqa: E402

DATASETS = HERE.parent / "datasets"


def yaw_of(xmat):
    return float(np.arctan2(xmat[3], xmat[0]))


class Profile:
    name = ""
    task_text = ""
    env_state_names = ()
    ready_tcp = (-0.05, 0.30)       # start pose: hand at (arm base x, y, z), gripper pointing down
    modes = ("a", "b")              # what the arm switch cycles through with one controller
    wrist = None                    # {arm: (yaw0, yaw1)}: wrist toggle between two finger directions (rad), or None

    @property
    def root(self):
        return DATASETS / self.name

    def make_task(self):
        raise NotImplementedError

    def make_env(self, task, seed, sensor_fx):
        return TaskEnv(task, seed=seed, sensor_fx=sensor_fx)

    def make_ik(self, m, arm, yaw=None):
        return ArmIK(m, arm)

    def env_state(self, m, d, task):
        raise NotImplementedError

    def on_reset(self, sess):
        pass

    def after_step(self, sess):
        """Called after every physics tick (teleop and scripted alike). Returns a log message or None."""
        return None

    def extras(self, info):
        """Fields from task.success's info for episodes.jsonl."""
        return {}

    def status(self, info):
        """One line of task progress for the viewer."""
        return ""

    def scripted_policy(self, task):
        raise NotImplementedError


class BoxBall(Profile):
    name = "box_ball"
    task_text = "put the tennis ball into the box and close the box"
    env_state_names = ("ball_x", "ball_y", "ball_z", "box_x", "box_y", "box_z", "box_yaw", "lid_angle")

    def make_task(self):
        from box_ball import BoxBallTask
        return BoxBallTask()

    def env_state(self, m, d, task):
        box = d.body("box")
        return np.concatenate([d.body("ball").xpos, box.xpos, [yaw_of(box.xmat), d.joint("lid_hinge").qpos[0]]])

    def extras(self, info):
        return {"lid_deg": info["lid_deg"]}

    def status(self, info):
        return f"ball in box: {'yes' if info['ball_in_box'] else 'no'} | lid {info['lid_deg']}&deg;"

    def scripted_policy(self, task):
        from box_ball import BoxBallPolicy
        return BoxBallPolicy(task)


class GluePress:
    """Teleop trigger for bag_pack's flap glue fallback (BagEnv.press_glue, disclosed in the README).
    The scripted policy fires it from its own plan flags ("both arms pressed"); a human or a learned policy has no
    such flags, so here it fires from the state instead, once per episode: when at least FRAC of the flap-tip
    vertices are folded over (past the mouth line, press_glue's own test) and pressed down within NEAR of the front
    panel, for HOLD_S. That is "pressing the tape strip flat makes it stick". press_glue then welds every folded tip
    vertex within bag_pack.GLUE_REACH (4 cm). Used for teleop and scripted export alike."""
    FRAC = 0.7            # 5 of the 7 tip vertices
    NEAR = 0.03           # m (measured: the scripted press holds 71-86 % of the tip within 3 cm for ~1 s, rarely 2 cm)
    HOLD_S = 0.5

    def __init__(self):
        self.since = None

    def reset(self):
        self.since = None

    @staticmethod
    def pressed_fraction(env):
        h, d = env.task.helper, env.d
        tip, front = h.verts(d, "back")[h.flap_tip], h.verts(d, "front")
        mouth_y = np.median([h.to_bag(v)[1] for v in front[h.mouth_front]])
        n = sum(1 for t in tip if h.to_bag(t)[1] <= mouth_y and np.linalg.norm(front - t, axis=1).min() < GluePress.NEAR)
        return n / len(tip)

    def update(self, env):
        import bag_pack
        if not bag_pack.GLUE_FALLBACK or env.glued:
            return None
        if self.pressed_fraction(env) < self.FRAC:
            self.since = None
            return None
        self.since = env.d.time if self.since is None else self.since
        if env.d.time - self.since < self.HOLD_S:
            return None
        welds = [g for g in env.press_glue() if g[0] >= 0]
        return f"flap pressed flat: glue welds {len(welds)}"


class BagPack(Profile):
    name = "bag_pack"
    task_text = "put the item into the plastic bag and close the bag's flap"
    env_state_names = ("item_x", "item_y", "item_z", "item_yaw", "lip_x", "lip_y", "lip_z",
                       "flap_tip_x", "flap_tip_y", "flap_tip_z", "mouth_opening")
    # Hands start over the riser board's front half, 20 cm above it (board top 0.10 m).
    ready_tcp = (-0.05, 0.30)
    modes = ("a", "b", "ab")        # "ab": both arms move together (the two-handed flap fold with one controller)
    # Which way the fingers close: A along y (as the scripted policy: narrow in x at the mouth), B along x (across the
    # item's 50 mm side) by default; the wrist toggle turns it 90 deg (B needs y at the flap corner, or its wrist hits
    # its car).
    wrist = {"a": (np.pi / 2, 0.0), "b": (0.0, np.pi / 2)}

    def __init__(self):
        self.glue = GluePress()

    def make_task(self):
        from bag_pack import BagPackTask
        return BagPackTask()

    def make_env(self, task, seed, sensor_fx):
        from bag_pack import BagEnv
        return BagEnv(task, seed=seed, sensor_fx=sensor_fx)

    def make_ik(self, m, arm, yaw=None):
        from bag_pack import YawIK
        ik = YawIK(m, arm)
        y = self.wrist[arm][0] if yaw is None else yaw
        ik.u = np.array([np.cos(y), np.sin(y), 0.0])
        return ik

    def env_state(self, m, d, task):
        h = task.helper
        item = d.body("item")
        lip = h.verts(d, "front")[h.mouth_front]
        tip = h.verts(d, "back")[h.flap_tip]
        return np.concatenate([item.xpos, [yaw_of(item.xmat)], lip.mean(0), tip.mean(0), [h.mouth_opening(d)]])

    def on_reset(self, sess):
        self.glue.reset()
        self.held = {"a": 0, "b": 0}
        self.grasps = {"a": 0, "b": 0}       # film grasps per arm this episode (episodes.jsonl)

    def after_step(self, sess):
        """Glue trigger, plus a log line when the film grasp assist (BagEnv._assist) catches or lets go of film,
        so the operator sees it."""
        msgs = []
        for a in ("a", "b"):
            n = len(sess.env.pools[a].attached(sess.d))
            if n != self.held[a]:
                if n:
                    self.grasps[a] += 1
                msgs.append(f"{a.upper()}: film grasp ({n} vertices)" if n else f"{a.upper()}: let go of the film")
                self.held[a] = n
        g = self.glue.update(sess.env)
        if g:
            msgs.append(g)
        return "; ".join(msgs) or None

    def extras(self, info):
        return {**{k: info[k] for k in ("item_inside", "flap_closed", "flap_tip_on_front", "glue_welds")},
                "film_grasps": dict(self.grasps)}

    def status(self, info):
        return (f"item in bag: {'yes' if info['item_inside'] else 'no'} | flap on front {info['flap_tip_on_front']}"
                f" | glue welds {info['glue_welds']}")

    def scripted_policy(self, task):
        from bag_pack import BagPackPolicy
        return BagPackPolicy(task)


PROFILES = {p.name: p for p in (BoxBall, BagPack)}


def get(name):
    return PROFILES[name]()

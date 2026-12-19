"""The sim + policy loop shared by the browser viewer and headless runs.

    python piper_sim/sim_env.py scripted 60     # run a policy headless for 60 s of sim time, print the result
    python piper_sim/sim_env.py scripted 60 --sensor-fx   # same, policy images get D435-like noise (sensor_fx.py)
"""
import pathlib
import sys

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from policy import CONTROL_HZ, HOME, GRIP_OPEN, load_policy  # noqa: E402
from sensor_fx import SensorFX, enabled_from_env  # noqa: E402

ARMS = ("a", "b")
OBJECTS = ("can_a", "ball_a", "can_b", "ball_b")
POLICY_CAMS = ("cam3", "a/wrist", "b/wrist")     # all RGB-D, like the real cameras
# Per-camera image size (h, w) and the depth range the sensor reports; outside it depth is 0 (no reading).
# cam3 = Intel RealSense D435 (user photo IMG_2495): colour 69 x 42 deg, 16:9 (1280x720 scaled down),
#   min depth ~0.28 m at full resolution (Intel spec). Its field of view is set in build_scene.py.
# Wrist cameras: model not known yet, so size and range are placeholders.
CAMERAS = {
    "cam3":    dict(model="Intel RealSense D435", size=(180, 320), min_depth=0.28, max_depth=4.0),
    "a/wrist": dict(model="unknown", size=(240, 320), min_depth=0.0, max_depth=4.0),
    "b/wrist": dict(model="unknown", size=(240, 320), min_depth=0.0, max_depth=4.0),
}


class SimEnv:
    def __init__(self, sensor_fx=None, fx_seed=0):
        """sensor_fx: add D435-like RGB/depth effects to render() / render_depth(). None = env PIPER_SENSOR_FX."""
        self.m = mujoco.MjModel.from_xml_path(str(HERE / "scene.xml"))
        self.d = mujoco.MjData(self.m)
        self.sensor_fx = enabled_from_env() if sensor_fx is None else bool(sensor_fx)
        self.fx = SensorFX(seed=fx_seed)
        self._renderers = {}
        self.policy = None
        self.running = False
        self.reset()

    # ---- scene
    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        for arm in ARMS:
            for j, v in enumerate(HOME, 1):
                self.d.joint(f"{arm}/joint{j}").qpos = v
            self.apply({arm: list(HOME) + [GRIP_OPEN] for arm in ARMS})
        mujoco.mj_forward(self.m, self.d)
        self.running = False
        self.next_ctrl = 0.0

    def apply(self, action):
        for arm, a in action.items():
            for j in range(6):
                self.d.actuator(f"{arm}/joint{j + 1}").ctrl = a[j]
            self.d.actuator(f"{arm}/gripper").ctrl = a[6]

    def in_basket(self, obj):
        arm = obj[-1]
        b = self.m.body(f"basket_{arm}")
        half = np.abs(self.m.geom_size[b.geomadr[0]][:2])        # floor plate half size
        p = self.d.body(obj).xpos - self.d.body(f"basket_{arm}").xpos
        return bool(abs(p[0]) < half[0] and abs(p[1]) < half[1] and p[2] < 0.12)

    # ---- observation
    def obs(self, with_images=False, with_depth=False):
        o = {"time": self.d.time, "qpos": {}, "objects": {}, "baskets": {}}
        for arm in ARMS:
            q = [float(self.d.joint(f"{arm}/joint{j}").qpos[0]) for j in range(1, 7)]
            o["qpos"][arm] = q + [float(self.d.joint(f"{arm}/joint7").qpos[0])]
            o["baskets"][arm] = self.d.body(f"basket_{arm}").xpos.tolist()
        for name in OBJECTS:
            o["objects"][name] = self.d.body(name).xpos.tolist()
        if with_images:
            o["images"] = {c: self.render(c) for c in POLICY_CAMS}
        if with_depth:
            o["depth"] = {c: self.render_depth(c) for c in POLICY_CAMS}
        return o

    def _r(self, camera, size=None):
        h, w = size or (CAMERAS[camera]["size"] if camera in CAMERAS else (240, 320))
        if (h, w) not in self._renderers:
            self._renderers[(h, w)] = mujoco.Renderer(self.m, height=h, width=w)
            self._opt = mujoco.MjvOption()
            self._opt.sitegroup[:] = 0
        return self._renderers[(h, w)]

    def render(self, camera, size=None):
        """RGB, HxWx3 uint8. size=(h, w) overrides the camera's default image size."""
        r = self._r(camera, size)
        r.update_scene(self.d, camera=camera, scene_option=self._opt)
        img = r.render()
        return self.fx.rgb(img) if self.sensor_fx else img

    def render_depth(self, camera, size=None):
        """Depth along the optical axis in metres, HxW float32, like an RGB-D camera's z image.
        Pixels outside the camera's depth range are 0, as a RealSense reports no data there."""
        r = self._r(camera, size)
        r.enable_depth_rendering()
        try:
            r.update_scene(self.d, camera=camera, scene_option=self._opt)
            depth = r.render().astype(np.float32)
        finally:
            r.disable_depth_rendering()
        spec = CAMERAS.get(camera, dict(min_depth=0.0, max_depth=4.0))
        depth[(depth < spec["min_depth"]) | (depth > spec["max_depth"])] = 0.0
        if self.sensor_fx:
            depth = self.fx.depth(depth, spec["min_depth"], spec["max_depth"])
        return depth

    # ---- policy
    def start(self, name):
        self.policy = load_policy(name)
        self.policy.reset(self.m, self.d)
        self.running = True
        self.next_ctrl = self.d.time

    def stop(self):
        self.running = False

    def step(self, duration):
        """Advance physics by duration seconds, calling the policy at CONTROL_HZ while running."""
        t_end = self.d.time + duration
        while self.d.time < t_end:
            if self.running and self.d.time >= self.next_ctrl:
                self.apply(self.policy.act(self.obs(self.policy.needs_images,
                                                    getattr(self.policy, "needs_depth", False))))
                self.next_ctrl += 1.0 / CONTROL_HZ
            mujoco.mj_step(self.m, self.d)

    def status(self):
        return {
            "running": self.running,
            "policy": self.policy.name if self.policy else None,
            "phase": self.policy.status() if self.policy else "",
            "in_basket": {o: self.in_basket(o) for o in OBJECTS},
        }


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "scripted"
    seconds = float(args[1]) if len(args) > 1 else 60
    env = SimEnv(sensor_fx=True if "--sensor-fx" in sys.argv else None)
    env.start(name)
    t = 0.0
    while t < seconds:
        env.step(5.0)
        t += 5.0
        s = env.status()
        print(f"t={env.d.time:5.1f}s  {s['phase']}  in basket: {[o for o, v in s['in_basket'].items() if v]}")
    for o in OBJECTS:
        print(f"{o:7s} at {(env.d.body(o).xpos * 100).round(1)} cm  in basket: {env.in_basket(o)}")


if __name__ == "__main__":
    main()

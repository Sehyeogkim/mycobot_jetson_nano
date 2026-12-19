"""Put this arm's can, then its ball, into its basket. Closed loop, no VLM calls.

Marks (from the VLM, pixels on the cam3 frame): {"can": [u, v], "ball": [u, v], "basket": [u, v]}.
vision["skip"] lists objects already placed (after a rescue the runner starts a fresh program for what is left).

Pixel -> 3D: tools.pixel_to_base() back-projects the sim depth (median of a small window) into the arm's base
frame, in mm. The VLM points at the middle of an object, so the depth hits its near surface; the grasp point is
OBJ_RADIUS further along the camera ray (task note: both objects are 5.6-6 cm across), and never lower than
MIN_GRASP_ABOVE_FLOOR. Heights are in the base frame: the floor is robot.floor_z_mm (-310).

The basket mark is turned into 3D by intersecting the camera ray with the basket-floor plane (task note: the
basket stands on the floor, 30 cm across the arm's left-right, 20 cm deep), so an object already lying in the
basket under the mark does not throw it off.

Checks without the VLM: after closing, the finger reading tells whether something is held (an empty close reads
~0). A miss, a descent that is blocked (landed on the object), or an object lost while lifting backs off and
retries once, re-locating the object with tools.snap_to_object (fresh depth frame, no VLM). A second failure
raises ProgramError, and the runner asks the VLM to re-point (rescue).
"""
import numpy as np

from xh_sim import ProgramError

OBJ_RADIUS_MM = 28
MIN_GRASP_ABOVE_FLOOR = 40     # mm; same as the scripted policy's minimum grasp height
APPROACH_ABOVE = 120           # mm over the grasp point before going down
CARRY_ABOVE_FLOOR = 300        # mm
DROP_ABOVE_FLOOR = 220         # mm
EMPTY_MAX = 8                  # gripper reading (0-100) at or below this = nothing between the fingers
MAX_ATTEMPTS = 2
MAX_SNAP_JUMP_MM = 90          # a re-located object farther than this from the old estimate is not trusted
MAX_OBJECT_TOP_MM = 130        # a mark that lands higher than this above the floor is not on a can or ball
BASKET_FLOOR_MM = 4            # basket floor plate top, above the floor
BASKET_HALF_MM = (100, 150)    # basket half size in the base frame (x = depth toward the zone, y = across)


class Program:
    def set_task(self, instruction, tools, vision):
        self.tools, self.robot = tools, tools.robot
        marks, skip = vision["marks"], set(vision.get("skip", []))
        floor = self.robot.floor_z_mm
        self.placed = list(skip)
        self.queue = [o for o in ("can", "ball") if o not in skip]
        missing = [o for o in self.queue + ["basket"] if o not in marks]
        if missing:
            raise ProgramError(f"VLM gave no mark for {missing}")
        self.grasp = {}
        for obj in self.queue:
            surface, ray = tools.pixel_to_base(*marks[obj])
            if surface[2] - floor > MAX_OBJECT_TOP_MM:
                raise ProgramError(f"{obj} mark lands {surface[2] - floor:.0f} mm above the floor: not on the {obj}")
            c = surface + OBJ_RADIUS_MM * ray / np.linalg.norm(ray)
            c[2] = max(c[2], floor + MIN_GRASP_ABOVE_FLOOR)
            self.grasp[obj] = c
        basket = tools.pixel_to_plane(*marks["basket"], BASKET_FLOOR_MM)
        self.keep_out = ((basket[0] - BASKET_HALF_MM[0] - 15, basket[0] + BASKET_HALF_MM[0] + 15),
                         (basket[1] - BASKET_HALF_MM[1] - 15, basket[1] + BASKET_HALF_MM[1] + 15))
        self.carry_z, self.drop_z = floor + CARRY_ABOVE_FLOOR, floor + DROP_ABOVE_FLOOR
        self.basket = basket
        self.attempt = 1
        self.phase = "open" if self.queue else "done"
        self.history = []

    @property
    def obj(self):
        return self.queue[0]

    def get_action(self):
        r = self.robot
        if self.phase == "done":
            return {"done": True, "success": True, "reason": f"placed {self.placed}"}
        g = self.grasp[self.obj]
        bx, by = self.basket[0], self.basket[1]
        steps = {
            "open": lambda: r.gripper(100),
            "above": lambda: r.move_xyz(g[0], g[1], g[2] + APPROACH_ABOVE),
            "down": lambda: r.move_xyz(g[0], g[1], g[2]),
            "close": lambda: r.gripper(0),
            "lift": lambda: r.move_xyz(g[0], g[1], self.carry_z),
            "to_basket": lambda: r.move_xyz(bx, by, self.carry_z),
            "lower": lambda: r.move_xyz(bx, by, self.drop_z),
            "release": lambda: r.gripper(100),
            "up": lambda: r.move_xyz(bx, by, self.carry_z),
            "back_off": lambda: r.move_xyz(g[0], g[1], g[2] + APPROACH_ABOVE),
        }
        return {"run": steps[self.phase]}

    def _retry(self, why):
        self.attempt += 1
        if self.attempt > MAX_ATTEMPTS:
            raise ProgramError(f"{self.obj}: {why}, attempt {self.attempt - 1} of {MAX_ATTEMPTS}")
        self.phase = "back_off"

    def update_step(self, outcome, tools):
        p = self.phase
        self.history.append((self.obj, p))
        if "error_mm" in outcome and not outcome.get("settled"):
            if p == "down":
                return self._retry(f"down did not reach its target (error {outcome['error_mm']} mm)")
            raise ProgramError(f"{self.obj}: {p} did not reach its target (error {outcome['error_mm']} mm)")
        if p == "close":
            if outcome["reached"] <= EMPTY_MAX:
                return self._retry(f"grasp missed (gripper closed to {outcome['reached']})")
            self.phase = "lift"
            return
        if p in ("lift", "to_basket", "lower"):
            held = self.robot.gripper_value()
            if held <= EMPTY_MAX:
                if p == "lift":
                    self.robot.gripper(100)
                    return self._retry(f"lost the object during lift (gripper {held})")
                raise ProgramError(f"{self.obj}: lost the object during {p} (gripper {held})")
        if p == "back_off":
            g = self.grasp[self.obj]
            found = tools.snap_to_object(g, keep_out=self.keep_out)
            if found is None:
                raise ProgramError(f"{self.obj}: not found near the mark after a failed grasp")
            xy, top = found
            if np.hypot(*(xy - g[:2])) > MAX_SNAP_JUMP_MM:
                raise ProgramError(f"{self.obj}: nearest object after the miss is {np.hypot(*(xy - g[:2])):.0f} mm "
                                   "away; may be the other object")
            floor = self.robot.floor_z_mm
            self.grasp[self.obj] = np.array([xy[0], xy[1], max(floor + MIN_GRASP_ABOVE_FLOOR, floor + top / 2)])
            self.phase = "open"
            return
        if p == "up":
            self.placed.append(self.queue.pop(0))
            self.attempt = 1
            self.phase = "open" if self.queue else "done"
            return
        self.phase = {"open": "above", "above": "down", "down": "close", "lift": "to_basket",
                      "to_basket": "lower", "lower": "release", "release": "up"}[p]

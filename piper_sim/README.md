# piper_sim — 2-arm PIPER MuJoCo sim (WeGo floor)

Run everything from the repo root with the local venv (`.venv/`, gitignored):

```sh
uv venv .venv && uv pip install --python .venv/bin/python mujoco numpy pillow matplotlib
.venv/bin/python piper_sim/build_scene.py      # scene.xml from LAYOUT + RENDER
.venv/bin/python piper_sim/web_viewer.py       # http://127.0.0.1:8810
.venv/bin/python piper_sim/sim_env.py scripted 60
```

## Rendering (NOR-202, 2026-12-19)

This change affects only how things look. Layout, body poses, masses and cameras did not change. I checked this:

- Every body's position, mass and inertia, and every camera's position, orientation and fovy, match the old `scene.xml`.
  The only mass that changed is on the fixed car bodies, because their look-only wheels now weigh 0.
- `sim_env.py scripted 40`: the objects end at the same positions as on the old scene (difference 0.0 mm), and all 4 land in the baskets.
- Depth images with the effects off are the same as before, except where the old scene showed black void (now walls).
- `cams.py` coverage table: same numbers as before.

What changed (in `build_scene.py`; look settings are in `RENDER`):

- **Room:** 8 × 8 m, 3.3 m high. Inward-facing walls and ceiling (planes, so they are not drawn when the free camera
  is outside the room), baseboards, a window on the −x wall, gradient skybox, haze. The room size is a GUESS.
- **Lights:** 5 ceiling lamps (spot lights with emissive panels). The 2 over the task zone cast soft shadows
  (`bulbradius`). There is also a cool directional fill from the window, and the headlight is dimmer.
- **Quality:** 8× MSAA (`offsamples`), 4096 shadow map. Floor reflection is off by default because it costs about
  4 ms per camera frame. Set `RENDER["floor_reflectance"]=0.04` to turn it on.
- **Materials:** textures are made procedurally by `make_textures.py` (numpy, fixed seeds) and saved in `textures/`.
  Nothing was downloaded. The textures are CC0, under the same terms as the code.
  - Terrazzo floor, still on the same tile and grout grid, with the grid now covering the whole room. Painted walls.
  - Can: a textured mesh with a label and aluminium lids. It has no brand.
  - Tennis ball: felt with a seam.
  - Basket: frosted clear plastic with a rim band.
  - Car: white plastic body, aluminium top deck, rubber bumper and tyres with hubs, and a front LED bar.
    The car trim is a GUESS; the real WeGo body is not modelled.
- Can and ball physics still use the old primitive cylinder and sphere. Those geoms are now in group 3 (hidden).
  The cameras see a massless, contact-free textured mesh of the same size in group 1.

### D435-like sensor effects (optional, default OFF)

`sensor_fx.py` post-processes the policy cameras' images. All parameters are in `PARAMS`. Each comment says whether
the value comes from the D435 datasheet or Intel's tuning white paper, or is a GUESS.

- RGB:
  - linear-light exposure gain jitter
  - auto-white-balance jitter and a warm bias
  - slight gaussian blur
  - shot noise (std ∝ √signal) plus read noise
- Depth:
  - stereo occlusion shadow left of near objects (50 mm baseline, 87° depth FOV)
  - holes at depth discontinuities
  - random speckle holes
  - noise with RMS = z²·subpixel/(f·B): about 3.6 mm at 1 m and 14 mm at 2 m
  - 1 mm quantisation
  - range cut-off (cam3 0.28–4 m; the wrist cameras keep their own range from `sim_env.CAMERAS`)

How to turn it on:

| Where | How |
|---|---|
| code | `SimEnv(sensor_fx=True)` (or `env.sensor_fx = True` at any time) |
| headless | `python piper_sim/sim_env.py scripted 60 --sensor-fx` |
| viewer | `python piper_sim/web_viewer.py --sensor-fx`, or the **센서 효과** button on the page |
| anywhere | environment variable `PIPER_SENSOR_FX=1` |

Note: the sim's depth comes from the colour camera, so it is already "aligned to colour".

### Before / after

`renders/compare_{cam3,a_wrist,overview,top}.jpg`. In each sheet, the top row is RGB and the bottom row is depth.
The columns are: before (commit c355bdb), after, and after with effects. The state is the same in every column:
2.5 s into the scripted policy. To regenerate: `python piper_sim/render_compare.py --tag after --grid`.
The "before" frames need the old `scene.xml`.

Render time on the Mac mini (MuJoCo 4.2.0, mean of 40 frames, ms per frame):

| | before | after | effects only (add when ON) |
|---|---|---|---|
| cam3 RGB 320×180 | 11.0 | 11.2 | +3.0 |
| cam3 depth 320×180 | 2.1 | 2.3 | +1.3 |
| wrist RGB 320×240 | 10.8 | 11.2 | +4.0 |
| wrist depth 320×240 | 2.2 | 2.1 | +1.6 |
| overview RGB 1024×640 | 12.1 | 13.5 | – |

With floor reflection on, add about 4 ms to every RGB frame.

## X-Harness task harness (NOR-203, 2026-12-19)

`harness/` ports the real-robot harness to the sim. The original is WEMINE `robot/jetson_nano/harness/` on branch `jetson_nano_jeff`; it was read only, never changed. HANDOFF.md §6 describes it. The task is "put the can and the ball into the basket", done separately by each arm, like the scripted policy.

```sh
.venv/bin/python piper_sim/harness/xh_sim.py run --seed 3                       # one episode, both arms, mock VLM
.venv/bin/python piper_sim/harness/xh_sim.py eval --episodes 20 --noise 3 --miss 0.15 --sensor-fx
.venv/bin/python piper_sim/harness/xh_sim.py cost                               # dry-run cost table, no network
```

How it works:

- **Perception:** the VLM marks only pixels on the cam3 frame (640×360, the D435 between the cars). It never outputs a 3D pose.
  - `Tools.pixel_to_base` back-projects a mark using the sim depth (median of a 7×7 window) and the pinhole intrinsics (fovy from the model), then converts it to the arm's base frame in mm.
  - Basket marks use `pixel_to_plane` instead: the camera ray meets the known basket-floor plane, so an object already in the basket can't throw the mark off.
  - `snap_to_object` re-locates an object from a fresh depth frame after a failed grasp, with no VLM call. It plays the role of `color_blobs` in the real harness.
- **Program:** `programs/put_in_basket.py` uses the same `set_task / get_action / update_step` contract.
  - Steps for each object: open → above → down → close → check the finger reading → lift → to the basket → lower → release → up.
  - A miss, a blocked descent or a drop during lift backs off and retries once via `snap_to_object`.
  - A second failure, an unreachable or refused target, or a mark more than 130 mm off the floor raises `ProgramError`.
- **Runtime:** `xh_sim.run_arm` runs the program in a closed loop with no VLM calls.
  - On `ProgramError` it logs `status: rescue`, opens the gripper, sends the arm home (clear of the camera's view) and saves a snapshot. Only then does it call the VLM again, for the objects that are left. At most 2 rescues per arm.
  - Backend or sim faults raise `InfrastructureError`, which gives `halt` and is never scored as a policy failure.
- **Robot:** `SimRobot` exposes the robot server's calls: `move_xyz` in base-frame mm, `gripper` 0–100, `state`, `home`.
  - It moves in straight lines at 0.2 m/s with IK and refuses targets that are unreachable or within 15 mm of the floor.
  - A move counts as arrived when the error is ≤ 15 mm.
- **VLM backends** (`vlm.py`) share one interface: `point(rgb, arm, labels, cam) -> {label: (u, v)}`.
  - `MockVLM`: projects the true object positions into the image (privileged information), with optional gaussian pixel noise and a "miss" rate (the point lands 25–55 px off the object).
  - `GeminiERBackend` (`gemini-robotics-er-2-preview`, `[y, x]` normalised to 0–1000), `OpenAIBackend` (Responses API) and `AnthropicBackend` (`anthropic` SDK, `claude-opus-5-5`) are written but **have never been called**. They refuse to run unless `XH_ALLOW_PAID=1` is set and the key is in the environment. Keys never go in the repo.
- **Logs** in `harness/episodes/<config>/epNN_sNNN/`:
  - `steps.jsonl`: every tool call, VLM call (marks, usage), rescue and result, plus the ground-truth judgement.
  - `summary.json`.
  - Snapshots with the marks drawn on them (`*.jpg`) and `episode.mp4` (cam3, 2× speed).
  - git only tracks the jsonl and json files under `episodes/final/`, plus two example episodes with frames and mp4. All 120 mp4s and frames stay on the Mac mini.

### Mock results (20 episodes per row, both arms per episode, `episodes/final/results.json`)

Success is judged from ground truth after the run: both objects inside that arm's basket. Seeds 100–119 are the same in every row, so the objects start in the same places in every row.

| pointing | sensor_fx | episode success | arm success | objects in basket | rescues / arm | VLM calls / episode | program said success, was wrong | wall s / episode |
|---|---|---|---|---|---|---|---|---|
| exact | off | 100% | 100% | 100% | 0.00 | 2.00 | 0 | 2.9 |
| exact | on | 100% | 100% | 100% | 0.00 | 2.00 | 0 | 5.4 |
| 3 px σ + 15% misses | off | 35% | 57% | 70% | 1.57 | 4.15 | 0 | 3.4 |
| 3 px σ + 15% misses | on | 35% | 62% | 74% | 1.43 | 4.00 | 0 | 6.6 |
| 6 px σ + 15% misses | off | 15% | 35% | 57% | 1.98 | 4.70 | 1 | 3.6 |
| 6 px σ + 15% misses | on | 15% | 40% | 60% | 1.93 | 4.60 | 0 | 6.9 |

One pixel is about 2.3 mm on the floor. The gripper tolerates only about ±7 mm off-centre on these 56–60 mm objects.

Most noisy-pointing failures happen like this: an off-centre grasp clips the object, the tennis ball rolls away (often beyond the arm's 57 cm reach or the end of the zone), and the rescue then points at it correctly but the program refuses an unreachable target.

The sensor effects do not hurt: the 7×7 depth median rides over the holes and noise.

### Cost of real backends (dry run, `harness/cost_dry_run.txt`)

Assumptions:
- Tokens per call: 640×360 JPEG + about 180 prompt tokens + 80–800 output tokens (thinking and reasoning are billed as output).
- Image tokens per call: Gemini 258–1120, OpenAI 240–765, Claude 307 (w·h/750). These are estimates; a real call's `usage` will replace them.
- Calls per episode: 2.0 (exact pointing) to 4.7 (noisy).

Prices are list prices read on 2026-12-19:
- [Gemini](https://aistudio.google.com/docs/pricing): ER 2 preview costs $1 / $5 per 1M tokens through 2026-12-31, then $2 / $10.
- [OpenAI](https://developers.openai.com/api/docs/pricing).
- Claude: the claude-api model table (cached 2026-11-03).

| model | $ per episode | $ per 20-episode eval |
|---|---|---|
| gemini-robotics-er-2-preview (to 2026-12-31) | 0.002–0.020 | 0.03–0.40 |
| gemini-robotics-er-2-preview (from 2027-01-01) | 0.003–0.040 | 0.07–0.81 |
| gemini-3-flash-preview | 0.001–0.012 | 0.02–0.23 |
| gpt-5.6-terra / luna / sol | 0.004–0.043 / 0.0004–0.004 / 0.009–0.107 | 0.07–0.85 / 0.01–0.09 / 0.18–2.14 |
| claude-opus-5-5 / sonnet-5-5 / haiku-5-5 | 0.010–0.084 / 0.005–0.042 / 0.0002–0.002 | 0.20–1.69 / 0.10–0.84 / 0.005–0.04 |

## Task 1: tennis ball into a box, close the box (NOR-205, 2026-12-20)

Everything is in `piper_sim/tasks/`. **No shared file was changed**: `build_scene.py`, `sim_env.py`, `policy.py`,
`make_textures.py`, `scene.xml` and the basket task behave and look exactly as before. The only additions outside
`tasks/` are new files: three textures in `textures/` (`kraft.png`, `flute_edge.png`, `tape.png`) and the renders below.

```sh
.venv/bin/python piper_sim/tasks/box_textures.py                      # (re)make the cardboard textures (seed 205)
.venv/bin/python piper_sim/tasks/box_ball.py run --seed 100 -v        # one episode, print the phases
.venv/bin/python piper_sim/tasks/box_ball.py run --seed 100 --video piper_sim/renders/box_ball.mp4
.venv/bin/python piper_sim/tasks/box_ball.py eval --episodes 20 --out piper_sim/tasks/results/box_ball_eval.json
.venv/bin/python piper_sim/tasks/box_compare.py                       # renders/box_ball_compare_{cam3,a_wrist,b_wrist}.jpg
.venv/bin/python piper_sim/tasks/box_ball.py scene                    # write tasks/box_ball_scene.xml (inspection)
```

The video shows cam3 (640×360) on top and the A and B wrist cameras (320×240 each) below, in real time.

### The box and why it has one lid

- The box is a mailer-style cardboard box: inside 16 × 14 × 10 cm, 4 mm board.
- It has **one full-width lid**, hinged on the top edge nearest the arms (+y). The lid rests open at 115°, against a stop.
- Why not 2–4 flaps: the PIPER has a parallel gripper, and our IK keeps it pointing down.
  - It can push, but it cannot hold one flap down while it folds the next.
  - Four-flap boxes need the flaps closed in order, and real flaps spring back open.
  - A single lid only has to be pushed past about 75°. Gravity then shuts it, and one press seats it.
- The hinge has damping and dry friction, like a cardboard crease. Checked in the sim:
  - Released at 80°, the lid stays.
  - Released at 100°, it falls open.
  - In the scripted runs, the lid goes from 75° to closed in about 1.1 s while B is still pushing. The last ~30° it
    falls on its own, in about 0.25 s.
- The lid is the box's child body, and MuJoCo skips parent–child contacts. So explicit `<pair>`s between the lid and the
  four walls let it rest on the rim.
- The box is a free body (55 g), so pushes can slide it. Over seeds 100–119 it moved 1.7 mm on average and at most
  13 mm. The success check uses the box's final pose, so a slid box still counts.
- The box sits between the two cars at (−0.04, −0.07) m. Per seed it moves ±2 cm and turns ±8.6°.
  - This is the only place both arms reach with the gripper down. Each arm reaches about 0.48 m from its base.
  - At y = −0.12, arm A could not reach the drop point at its 0.30 m carry height. IK missed by up to 17 cm and the
    success rate was 16/20. So the carry height is now 0.22 m.

### Scripted policy (`BoxBallPolicy`, privileged: reads the true ball, box and lid poses)

- **Arm A:** open → above the ball → down → grip → lift to 0.22 m → over the box → lower (ball 4 cm above the rim) →
  release → up → home.
- **Arm B:**
  - It waits until A has let go and is moving up.
  - Then, with its fingers closed as a pusher, it touches the lid's outer face, 75% of the way out from the hinge and
    5 cm toward B's side. It sweeps an arc about the hinge from the lid's current angle down to 15°.
  - It presses the middle of the closed lid (on B's side), then retreats and goes home.
- `max_ik_err_mm` in each result is the worst IK error when the arm arrives at a waypoint.
  - It is under 1 mm, except up to about 28 mm for B at the start of the push. There, the lid's contact holds the fingers back.

### Success check (`BoxBallTask.success`, ground truth)

- **Ball inside:** the ball's centre, in the box frame, is inside the inner volume: |x| < 8 cm, |y| < 7 cm, and
  between the floor and the rim.
- **Lid closed:** the hinge angle is below 8°. A closed lid rests at about 0°.
- Success needs both.
- Checked that it fails:
  - with no action (ball on the floor, lid at 115°);
  - with the ball in the box but the lid open.

### Results (`tasks/results/box_ball_eval.json`)

| seeds | success | ball in box | lid closed | sim time per episode | wall time (Mac mini) |
|---|---|---|---|---|---|
| 100–119 | **20/20** | 20/20 | 20/20 | ~20–21 s | ~0.2 s |
| 1000–1199 (extra check) | 200/200 | | | | |

This is a privileged, open-loop scripted policy, so 100% only shows that the task, the physics and the success check
work. It says nothing about how hard the task is for a learned policy.

After the drop, the ball rolls to a corner of the box: the ball has no rolling resistance. A real felt ball would stop sooner.

### Realistic look (box scene only)

- **Physics geoms** are plain boxes in hidden group 3.
- **What the cameras see** is look-only geometry in group 1, the same pattern as the can and ball in NOR-202:
  - board panels with kraft faces and corrugated cut edges (the corrugation shows on the rims and on the lid's free edge);
  - rounded folds as cylinders at the corners, along the bottom and at the hinge crease;
  - a packing-tape strip up each end.
- **Textures:** `tasks/box_textures.py` makes them procedurally with numpy and a fixed seed. Nothing is downloaded (CC0).
  - It is a separate file so the random stream of `make_textures.py` does not change.
  - Feature sizes are real: the texture coordinates are in metres, so the flute washboard repeats every 6.5 mm.
- **Lighting:** `SCENE_LOOK` in `box_ball.py` applies only when this task builds its scene. The target lab is unknown, so
  every value is a GUESS (a university lab, LED ceiling panels likely).
  - The orange task-zone tint is hidden. It is a planning marker, not a floor colour.
  - One 60 × 60 cm LED panel (spot light, `bulbradius` 0.3) casts the shadows.
    - It hangs up and behind the work area, so the box, the open lid and the arms throw soft shadows forward, where the
      cameras see them.
    - Its shadow map covers only about ±1 m (`shadowscale` 0.25). That removed the jagged shadow edges inside the box.
  - The two room lamps over the zone stop casting shadows, and their diffuse drops from 0.36 to 0.12. Headlight ambient
    drops from 0.12 to 0.10.
    - Without the tint, the bare floor had clipped: 79% of cam3 pixels were at 255. Now 0.7% are, against 7.7% in the
      basket scene.
  - Cardboard materials have low specular, so lamps don't blow them out.
- `box_ball.REALISTIC = False` gives the physics-only look (flat boxes, shared lighting) for comparisons.
- **Compare sheets** (`renders/box_ball_compare_{cam3,a_wrist,b_wrist}.jpg`, seed 100):
  - Columns: physics-only look | realistic | realistic + D435 effects. Rows: RGB, then depth.
  - Depth hardly changes between the two looks: the look-only geometry is within a few mm of the physics boxes.
  - The wrist cameras also get the D435 stereo shadows. That is existing `sensor_fx` behaviour; the wrist camera model is still unknown.

### Parameters and GUESS list (`BOX`, `BALL`, `SCENE_LOOK` in `box_ball.py`)

| value | GUESS? | note |
|---|---|---|
| box inside 16 × 14 × 10 cm, wall 4 mm, lid 4 mm | GUESS | small mailer box that fits a 6 cm ball |
| box 55 g, lid 15 g, friction 0.5 on the floor | GUESS | about 0.6 kg/m² single-wall board |
| hinge damping 0.005 N·m·s/rad, friction 0.002 N·m | GUESS | lid stays near vertical; falls the last ~30° in ~0.25 s |
| lid rest angle 115°, closed threshold 8° | chosen | |
| box position (−0.04, −0.07) m, jitter ±2 cm / ±8.6° | chosen for reach | real placement unknown |
| ball start x −0.50…−0.32, y −0.22…−0.06 m | chosen for reach | |
| ball r 3.0 cm, 58 g (same ball as the basket task) | from NOR-202 | a real tennis ball is r 3.3 cm |
| B-flute 6.5 mm, kraft colour, tape colour | GUESS | |
| lab panel position, intensities, ambient | GUESS | real lab unknown |

### Generic vs box-specific (for the next tasks, e.g. the bag task)

- **Generic, in `tasks/base.py`:**
  - `base_spec()` (scene hook): it is the shared scene minus the basket task's props.
  - `Task` template: `build(spec)`, `randomize(m, d, rng)`, `extra_obs`, `success(m, d) -> (bool, details)`, `policy()`.
  - `TaskEnv`: a `SimEnv` that compiles the task scene in memory, with the same render / depth / `sensor_fx` / step.
    Its `obs` has `objects`, `poses` and `task`.
  - `run_episode`, `evaluate` (JSON results), `Recorder` (cam3 + both wrists → mp4).
  - `WaypointArm`: a per-arm step machine with `move` / `grip` / `wait` / `until` / `call` / `home`.
    `until` and `call` let one arm wait for the other and plan from the live scene.
- **Reusable look pieces, in `box_ball.py`:** `panel_meshes` / `add_panel` (any board panel with textured faces and
  edges), the cardboard materials, and the box-scene lighting pattern (`SCENE_LOOK`).
- **Box-specific:** `BOX`, `BALL`, `BoxBallTask` (props, randomisation, success), `BoxBallPolicy` (lid arc).

### For teleop demos (later)

- `WaypointArm` already keeps a Cartesian TCP target and turns it into joint targets with IK at 20 Hz.
- An end-effector velocity mode is a small addition: `cur += v · dt` each tick, plus a gripper open/close.
- `TaskEnv.obs(with_images=True)` already gives the three camera images, the joint states (6 + gripper per arm) and
  the task state, and `act()` returns the 7-per-arm action. Recording a demo means saving those each tick.

## Teleop and demo recording (NOR-206 Task 1, NOR-207 Task 2, 2026-12-20)

Drive the two PIPER arms with a PS VR2 Sense controller or the keyboard, watch the cameras in a browser, and record
LeRobot episodes. Tasks: `box_ball` (Task 1, the default) and `bag_pack` (Task 2, see "Task 2 under teleop" below).
The code is in `teleop/`; per-task settings are in `teleop/profiles.py`. No shared sim file was changed, and
`tasks/bag_pack.py` / `tasks/flexbag.py` are used as they are.

### Start

```bash
.venv/bin/python piper_sim/teleop/teleop.py                    # keyboard; open http://127.0.0.1:8811/ and click the page
.venv/bin/python piper_sim/teleop/teleop.py --input sense      # PS VR2 Sense (keyboard still works as a fallback)
.venv/bin/python piper_sim/teleop/teleop.py --task bag_pack    # Task 2 -> piper_sim/datasets/bag_pack
```

- Useful options:
  - `--task box_ball | bag_pack`.
  - `--root DIR`: dataset folder (default `piper_sim/datasets/<task>`, which is gitignored).
  - `--seed N`: first scene (default 5000). A reset moves to the next seed.
  - `--headless`: no browser viewer; images are rendered only while recording.
  - `--sensor-fx`: D435 noise on the images.
- The viewer is bound to 127.0.0.1 only. It shows cam3 large, both wrist cameras, and status pills: input, task,
  active arm and both grippers, REC and frame count, task progress or SUCCESS, seed, episodes saved, and loop rate.
  - Task progress: box_ball shows ball in box / lid angle; bag_pack shows item in bag / flap on front / glue welds.
  - The log under the pictures shows events, including bag_pack's film grasps, releases and the glue.
- Ctrl+C or a kill signal discards an open recording, so no half-written episode is left behind.

### Controls

| Sense (right) | Keyboard | Action |
|---|---|---|
| stick | W A S D | move the hand in x/y, in cam3's picture frame (up = away from cam3) |
| R2 trigger | Down arrow | move down (analog on the trigger) |
| circle (hold) | Up arrow | move up |
| grip (R1) held | Space held | close the driven gripper(s); release to open |
| cross, short press | Enter | start recording / save the episode |
| cross, long press (1 s) | Backspace | discard the current recording |
| stick click, short | Tab | next arm mode: A → B → A (box_ball), A → B → A+B → A (bag_pack) |
| options (GUESS name) | R | turn the driven wrist 90° (bag_pack only) |
| stick click, long (1 s) | N | reset the scene with the next seed (discards an open recording) |
| — | Shift held | slow mode (×0.3) |

- Limits: 0.12 m/s in x/y and 0.10 m/s in z. Deadzone 0.12 on the stick and 0.08 on the trigger, then an expo curve
  for fine control near the centre.
- Grippers act on a change of the grip button only: switching arms never opens or closes a gripper. So an arm can keep
  holding something while you drive the other one; to open it later, switch back, then press and release grip.
- A+B mode (bag_pack) sends the same motion and grip to both arms: for the two-handed flap fold with one controller.
- With both controllers connected, left drives arm A and right drives arm B at the same time. Arm switching is then
  off.
- The options button's element name in `sense_pair.m` is a GUESS too ("Button Options", "Button Menu" or "Button
  Home"). If none exists, use the R key for the wrist.
  - The left controller's button names in `sense_pair.m` are a GUESS. Check them with `./sense_pair --list`.
- How a command reaches the arm: `WaypointArm.servo()` in `tasks/base.py` does `cur += v·dt`, clamps to the workspace,
  and solves the same IK the scripted policy uses (gripper pointing down).
  - The target does not run away from the hand. If IK misses by more than 1 cm, the target stays put. If the hand is
    blocked (by the box or a car), the target can't lead it by more than 3 cm.
- Both arms start each episode in a READY pose: hand over its own car's front edge, gripper down.

### Controller bridge (macOS)

```bash
cd piper_sim/teleop/controller
clang -fobjc-arc -framework Foundation -framework GameController sense_pair.m -o sense_pair
./sense_pair --list      # lists connected controllers and their button names
```

- `sense_pair` prints one JSON line per frame at 60 Hz: `{"R": {...} | null, "L": {...} | null}`. `teleop.py --input
  sense` starts it itself.
- `sense-gc.m` and `bridge.mjs` are the original right-hand-only bridge from the Air, copied unchanged for reference.
- The binaries are gitignored.

### Data

- **Format:** LeRobotDataset **v2.1** (`codebase_version` "v2.1"). lerobot 0.1–0.3.x reads it directly. lerobot ≥ 0.4
  uses v3.0; convert with `python -m lerobot.datasets.v30.convert_dataset_v21_to_v30`.
- **Layout:**
  - `meta/info.json`, `tasks.jsonl`, `episodes.jsonl`, `episodes_stats.jsonl`
  - `data/chunk-000/episode_NNNNNN.parquet`
  - `videos/chunk-000/observation.images.{cam3,a_wrist,b_wrist}/episode_NNNNNN.mp4` (h264)
- **Features, at 20 fps:**

| key | shape | content |
|---|---|---|
| `observation.images.cam3` | 180×320×3 | third-person D435 view |
| `observation.images.a_wrist`, `b_wrist` | 240×320×3 | wrist cameras |
| `observation.state` | 14 | per arm: 6 joints (rad) and the gripper opening (m), A then B |
| `observation.tcp` | 6 | tcp xyz of A, then B (m) |
| `observation.environment_state` | 8 / 11 | privileged task state; leave it out for training. box_ball (8): ball xyz, box xyz, box yaw, lid angle. bag_pack (11): item xyz, item yaw, lip centre xyz, flap-tip centre xyz, mouth opening (m) |
| `action` | 14 | joint targets and gripper command sent to the sim, same layout as the state |
| `action.tcp_target` | 6 | the Cartesian target behind the action |
| `next.reward`, `next.done`, `next.success` | 1 | reward and success are 1 when the task check passes |

- Each line of `episodes.jsonl` also carries `source` (teleop / scripted), `seed`, `input` and `success`, plus per task:
  `lid_deg` (box_ball); `item_inside`, `flap_closed`, `flap_tip_on_front`, `glue_welds`, `film_grasps` (bag_pack).
  Every saved episode is kept, including failed ones, so filter on `success` when needed.
- One dataset per task (`datasets/box_ball`, `datasets/bag_pack`): their task text and environment state differ.
- Each frame's observation is recorded before its action is applied.

### Scripted demos in the same format

```bash
.venv/bin/python piper_sim/teleop/export_scripted.py --episodes 20 --first-seed 100     # appends to datasets/box_ball
.venv/bin/python piper_sim/teleop/export_scripted.py --task bag_pack --episodes 5 --first-seed 100   # datasets/bag_pack
```

- This runs the task's scripted policy (`BoxBallPolicy`, `BagPackPolicy`) from the READY pose through the same session, cameras and writer, with `source` "scripted".
  The dataset can be appended to again later with teleop episodes.
- From READY, B now first lifts to 0.36 m, travels level to above the lid, and only then goes down. A straight line
  from READY cut through the front corner of its car and failed 3 of 20 seeds.
  - These steps are added only when B starts below 0.36 m. From HOME (0.68 m) the plan is exactly the committed one.
  - Task eval from HOME is still 20/20, and 200/200 on seeds 1000–1199. From READY it is 20/20 and 200/200.

### Testing without hardware

```bash
.venv/bin/python piper_sim/teleop/make_fake_stream.py --seed 5000      # writes teleop/fake_streams/three_episodes.jsonl
.venv/bin/python piper_sim/teleop/teleop.py --input replay:piper_sim/teleop/fake_streams/three_episodes.jsonl \
    --headless --lockstep --seed 5000 --root piper_sim/datasets/fake_test
.venv/bin/python piper_sim/teleop/verify_dataset.py piper_sim/datasets/fake_test
```

- `make_fake_stream.py` is a scripted "operator". It produces the raw right-hand controller JSON a person would: stick,
  trigger, circle, grip, cross and stick click.
  - It records 3 episodes on seeds 5001, 5003 and 5004, plus one discarded attempt on 5002.
  - It switches arms with the stick click, through the same Mapper and session as the live tool.
- The replay saves 3 episodes, all successful (616, 627 and 618 frames).
- `verify_dataset.py`:
  - checks the structure with pyarrow and ffprobe (meta agrees, indices are contiguous, timestamps are i/fps, video
    frame counts match);
  - when lerobot imports, loads the dataset with `LeRobotDataset` and decodes frames from the start, middle and end of
    every episode.
- Checked with lerobot 0.3.3 (Python 3.12, torch 2.7.1) on 3 teleop + 3 scripted episodes, and on the 20 scripted
  episodes. Both loaded.
  - That lerobot needs PyAV < 14 for `video_backend="pyav"` (13.1 works): torchvision 0.22 passes an argument PyAV 14+
    removed.

### Task 2 under teleop (`--task bag_pack`, NOR-207)

What a person does, one-handed (A+B only for the fold):

1. **A:** go down to the middle of the front lip at the mouth, close (the film grasp catches it), lift about 12 cm.
   The mouth opens.
2. **B** (Tab): pick up the item; the default wrist closes across its 50 mm side. Carry it high to a lane beside A's
   hand, come down outside the mouth, push it in under the lip, let go, back out.
   - Go around A's wrist on your way to the lane, not straight past it (see "Fake operator" below).
3. **A** (Tab twice): A's gripper is still closed. Press and release grip to let go of the lip, then move up.
4. **A:** pinch the flap near its left corner.
5. **B:** press R / options to turn B's wrist 90°, so its fingers close along y. Otherwise B's wrist hits its own car at
   the flap corner. Pinch the flap near its right corner.
6. **A+B** (Tab): fold the flap over the mouth line together (up, over away from the cars, and down onto the front panel) and press it flat.
   Hold it there until the log says "flap pressed flat: glue welds N", then press and release grip to let go.

**Assists under human control (both checked through the full teleop path with the fake operator):**

- **Film grasp (`BagEnv`'s `AttachPool`):** it runs inside `BagEnv.apply`, so it works the same for teleop, the
  scripted policy and a learned policy. Closing the gripper with film between the pads attaches up to 2 film vertices;
  opening releases them.
  - The viewer logs each catch and release ("A: film grasp (1 vertices)").
  - The window is small: the pads must be within a few mm of the film. In the fake stream, a 4 mm stop distance missed
    by 0.5 mm; the operator now goes down to 1.5 mm.
  - It makes one attempt per close: if it catches nothing, open and close again.
  - Each episode records `film_grasps` per arm (the fake episodes: A 2 (lip, flap), B 1 (flap)).
- **Flap glue (`BagEnv.press_glue`):** the scripted policy fires it from its own plan flags ("both arms pressed"). A
  person or a learned policy has no flags, so teleop fires it from the state instead (`profiles.GluePress`):
  - Once per episode, when at least 5 of the 7 flap-tip vertices are folded past the mouth line and within 3 cm of the
    front panel for 0.5 s.
  - `press_glue` then welds every folded tip vertex within 4 cm, as in the scripted run.
  - The same trigger is used for scripted export, so both sources share one rule.
  - The 3 cm was measured: during the scripted press, 71–86% of the tip lies within 3 cm for about 1 s before release,
    but rarely within 2 cm.
  - A first version (2 cm, or `flap_closed`'s ≥ 0.6) fired too early or never, welding only 0–1 vertex.
- **Neither assist is hidden:** both are listed in Task 2's Assists section above.

**Speed:** with the bag, about 19 Hz while recording (close to the 20 Hz target), 0.75–1× real time. MuJoCo
sometimes prints "Flex stiffness is too ill-conditioned ..." while the film is folded; the episode continues.

**Results:**

| what | seeds | success | notes |
|---|---|---|---|
| fake teleop stream (`fake_streams/bag_pack.jsonl`), replayed through `teleop.py --task bag_pack` | 6001, 6002 | **2/2** | glue welds 6 / 6, flap 1.0 on front, 898 / 1128 frames |
| scripted export, READY start, teleop glue trigger (`datasets/bag_pack`) | 100–104 | **4/5** | 101: item in, 6 welds, flap only 0.2 on front (kept with `success=false`) |
| sim-render's own eval (HOME start, plan-flag glue), for comparison | 100–119 | 18/20 | Task 2 section |

- Both datasets pass `verify_dataset.py` and load with `LeRobotDataset` (lerobot 0.3.3).

**Fake operator for the bag (`make_fake_stream.py --task bag_pack --seed 6000`):**

- It follows `BagPackPolicy`'s plans with the right controller only: Tab to switch arm, R for B's wrist, A+B for the
  fold.
- Two differences from the script, both things a person would do. The script gets away without them because its
  target drags the arm through contact; under teleop, the lead guard stops the hand.
  - **B goes 4 cm wider** to the insert lane. The straight path runs B's wrist into A's while A holds the lip.
    Leaning A out of the way instead slid the bag and pushed the flap corner into A's car.
  - **The flap is pinched 2 cm closer to the centre.** At the script's point, 7.3 cm out, A's wrist hits A's car.

### Not tested yet (needs Jeff)

- A real Sense controller: none is paired with the mac mini.
- To test it:
  1. Pair the right Sense, and the left one if available, with this Mac over Bluetooth.
  2. Build `sense_pair`, run `./sense_pair --list`, and allow input monitoring if macOS asks.
  3. Run `teleop.py --input sense` (or `--task bag_pack --input sense`) and record a few episodes.
  4. For bag_pack: check which button `--list` names for the options button (wrist turn), or use R on the keyboard.

## Task 2: item into a clear plastic mailer bag, close the flap (NOR-204, 2026-12-20)

Two new files in `piper_sim/tasks/`, and no shared file was changed:
- `flexbag.py`: the bag (a MuJoCo flex).
- `bag_pack.py`: the station, the scripted two-arm policy, the success check, the CLI.

They use `base.py` (Task 1) as is. The basket task, Task 1 and the teleop work behave exactly as before.

```sh
.venv/bin/python piper_sim/tasks/bag_pack.py run --seed 100 -v          # one episode, print the phases
.venv/bin/python piper_sim/tasks/bag_pack.py run --seed 100 --video piper_sim/renders/bag_pack.mp4
.venv/bin/python piper_sim/tasks/bag_pack.py eval --first-seed 100 --episodes 20 --out piper_sim/tasks/results/bag_pack_eval.json
.venv/bin/python piper_sim/tasks/bag_pack.py stills --seed 100          # renders/bag_pack_stills.jpg (cam3, A wrist, B wrist)
.venv/bin/python piper_sim/tasks/bag_pack.py scene                      # write tasks/bag_pack_scene.xml (inspection)
.venv/bin/python piper_sim/tasks/bag_pack.py run --seed 100 --no-glue   # without the flap weld fallback (see below)
```

The video has the same layout as Task 1: cam3 on top, the two wrist cameras below, real time.

### The bag (`flexbag.py`)

- **What it models:** a clear OPP mailer bag with a fold-over adhesive flap.
  - 22 × 30 cm, with a 4 cm flap.
  - Size, flap length and mesh size are parameters (`BAG`).
- **Structure:** two 2D flex shells, `back` and `front`.
  - `back` = the back panel plus the flap.
  - `front` = the front panel. It ends at the mouth.
  - The left, right and bottom seams are vertex pairs joined by stiff `connect` equalities (the heat seal).
  - It is two flexes, not one, because MuJoCo's IPC adhesion only acts between different flexes (or a flex and a
    static geom).
- **Physics:** settings follow MuJoCo 4.2's official `model/flex/bag_hoop.xml` (Apache-2.0):
  - `integrator="discrete"`: flex elasticity is refused under `implicitfast`.
  - IPC contact; the CG solver with tolerance 1e-6 (1.6× faster than Newton here).
  - Effective film values from `bag_hoop`: Young's modulus 2.17e4 Pa, thickness 0.67 mm, damping 0.015.
    These are much softer and thicker than real 50 µm OPP film. They keep the shell stable at the normal 2 ms step.
- **Look:** a glossy clear film material (alpha 0.28, specular 1, reflectance 0.15), in the NOR-202 room and lights.
- **Mesh:** a 34 mm grid (36.7 × 33.3 mm), 147 vertices in all.
- **The board trick:** the bag lies on a collision **plane** at board height, not a box.
  - IPC flex against a static box ran at 0.09× real time. Against a plane it runs at about 1.6×.
  - The plane has contact bits 2: only the film and the item touch it, the arms pass through.
  - The board you see is look-only boxes.
- **Discrete integrator vs the arms:** the scripted basket task under `implicitfast` and under `discrete` (40 s, same
  actions):
  - Joint tracking error: 0.518° vs 0.528° mean.
  - Trajectory difference: 0.015° mean, 0.95° max.
  - Gripper: within 0.3 mm.
  - Both put 4/4 in the basket.
  - So the arm PD control is the same, and the end-effector velocity path for later teleop is unaffected.
    (`BagArm.jog(v, dt)` is that hook.)

### Station and scripted policy (`bag_pack.py`, privileged: reads true vertex and item positions)

- **Station:**
  - The bag lies on a **10 cm riser board** between the cars, mouth toward the arms at (0, −0.07) m.
  - The item is a small kraft box (50 × 80 × 20 mm, 40 g) on the board at (0.19, −0.10), in B's area.
  - Per seed: the bag moves ±6 mm and the item ±12 mm and ±8.6°.
  - Why a riser: with the gripper pointing down at floor level, each arm's elbow hits its own car before the arms
    share any space. At 10 cm they share a strip around x = 0.
- **Arm A** pinches the front panel's lip at the mouth centre and lifts it 12 cm. The mouth opens about 10 cm.
  - Lifting it slides the whole bag about 4 cm toward the arms, which is why the mouth sits 7 cm in from the board edge.
- **Arm B:**
  - It grips the item across its 50 mm side and carries it high to a lane 5 cm beside A's hand.
  - It comes down **outside** the mouth, over the flap without touching it.
  - It slides the item in under the lifted lip, 1 cm above the bottom panel, then lets go and backs out.
  - The path is planned when the mouth is open, from where the lip actually is then, because the bag has moved.
- **Both arms:**
  - A lets go of the lip.
  - Each arm pinches the flap tip 7.3 cm from the centre.
  - Together they fold it over the mouth line on an arc whose radius is the flap's actual length.
  - They press it 3 cm past flat, which pulls it taut, then release and go home.
  - For the flap, B turns its wrist so the fingers close along y. Otherwise its wrist hits its own car.
- About 29 s of sim time per episode.

### Assists (disclosed: real film does not need them; this mesh does)

1. **Film grasp (`AttachPool`).**
   - When a gripper closes with film between the pads, the 2 nearest top-layer vertices are attached to the finger
     with `connect` equalities. Opening the gripper releases them.
   - The finger pads do not collide with film.
   - Why: at a 34 mm mesh, a friction pinch of flat film slides off, because the film cannot buckle into a fold
     narrower than the mesh. With pad–film contact on, vertices trapped inside the pad boxes flung the bag when the
     arm left.
   - The item is held by **friction only**: rubber pad on cardboard, μ 1.0, via contact pairs.
2. **Flap glue fallback (`GLUE_FALLBACK`, `BagEnv.press_glue`).**
   - The plan was IPC adhesion on the front panel's outer face (as in `tape_lift`/`tape_peel`, 1500 N/m², gap 2.5 mm).
     It does not hold the folded flap. The film springs back, and two pinch points leave the middle of the 22 cm
     tape strip bowed up 2–3 cm.
   - So when both arms press, every flap-tip vertex that is folded past the mouth line and within 4 cm of the front
     panel is pulled onto the nearest front vertex by a soft weld (solref 0.05 s) and held there.
     This is what a hand running along the tape does.
   - Each result reports `glue_welds`: 6 of 7 in the runs below.
   - `--no-glue` turns it off: on seed 100 the item still goes in, but the flap ends only 0.4 on the front panel, so it is not closed.
3. **Film mass 30 g, not 6.3 g.** At this mesh a 6.3 g film (0.03 g per vertex) cannot hold a 40 g item: the item
   sinks through, with or without IPC. A minimal 7 × 7 sheet shows the same. At 30 g it rests on the film.
   (`bag_hoop` uses 60 g.)

### Success check (`BagPackTask.success`, ground truth)

- **Item inside:**
  - Of the film vertices over the item's footprint, at least 60% of the front panel's are above the item's centre,
    and at least 60% of the back panel's are below it.
  - The item is between the left and right seams **where they are now**. Lifting the lip pulls the seams inward;
    in one early version the right seam ended 75 mm in, with the item outside it.
  - The item is past the mouth.
- **Flap closed:** at least 70% of the interior flap-tip vertices are folded past the mouth line and lie within 15 mm
  of the front panel. Checked 1 s after both arms let go.
- Success needs both.
- The first version of the check (nearest 3 vertices) passed a run in which the item had slid **over** the top
  panel. The check above catches that, and the policy was fixed afterwards.
- Each result also reports `front_above`, `back_above`, `seams_mm`, `item_bag_frame_mm`, `flap_tip_on_front` and
  `glue_welds`.

### Results (`tasks/results/bag_pack_eval.json`)

| seeds | success | item inside | flap closed | glue welds | sim time per episode | wall time (Mac mini, one process) |
|---|---|---|---|---|---|---|
| 100–119 | **18/20** | 20/20 | 18/20 | 6–7 of 7 | 29–31 s | ~29 s (≈1.0× real time, model compile included) |
| 100, `--no-glue` | 0/1 | 1/1 | 0/1 | 0 | 29 s | |

- **The 2 failures (seeds 104, 117):** only 3 of the 5 interior flap-tip vertices ended on the front panel (0.6 < 0.7).
  The item was inside in both.
- **IK:** A's worst IK error on arriving at a waypoint is ≤ 1 mm. B's is up to 26 mm in some episodes, on a high
  waypoint near the edge of its reach; the run continues and the item still goes in.

- **Speed:**
  - Bag alone at rest: 1.0–1.4× real time.
  - Full episode with both arms: about 1.0× real time (29 s of wall time per 29 s episode).
  - 100 scripted demos ≈ 50 min on one core. Runs are independent, so 2–4 processes in parallel divide that.
- **What works:** the mouth opens to about 10 cm, and the item goes in between the panels on every seed. The film
  visibly sags over the item, and the flap folds over and stays shut, with the weld fallback.
- **What does not, honestly:**
  - The flap stays shut only with the weld fallback.
  - At the 34 mm mesh, the film crumples in large facets and does not wrinkle finely.
  - A friction pinch on film does not work; the grasp assist stands in for it.
  - The policy is open-loop with privileged state: 100% would say nothing about a learned policy.
- A finer mesh would look better but costs speed. In the first single-panel test, 25 mm ran at 0.5–0.6× real time vs
  2.0× at 35 mm.

### Parameters and GUESS list (`BAG` in `flexbag.py`, `STATION` and the policy constants in `bag_pack.py`)

| What | Value | Note |
|---|---|---|
| Bag type and size | OPP mailer, 22 × 30 cm, 4 cm fold-over flap | GUESS (Jeff's real bag unknown) |
| Film elasticity | E 2.17e4 Pa, ν 0.4, thickness 0.67 mm, damping 0.015 | effective values from `bag_hoop`, not real OPP |
| Film mass | 30 g | numeric: real ≈ 6.3 g, see assist 3 |
| Mesh | 34 mm grid | speed vs look |
| Friction | film 0.3, item 0.15 (glossy box, priority 1), pad–item 1.0 | GUESS |
| Adhesion | 1500 N/m², gap 2.5 mm, front outer face | GUESS (`tape_lift` uses 6200) |
| Item | 50 × 80 × 20 mm, 40 g | GUESS; the sim gripper squeezes only ~1 N, so heavier items slip |
| Riser | 10 cm board, mouth at (0, −0.07) m | layout GUESS, see Station |
| Lip lift / insert lane | 12 cm up / 5 cm beside A's hand | tuned |
| Weld fallback | tips within 4 cm, solref 0.05 | assist 2 |

### Reusable vs bag-specific ("env reuse")

- **Reusable as is, for any film or cloth task:**
  - In `flexbag.py`:
    - `bag_mesh` + `add_bag`: a parametric sealed two-layer pouch, added to any MjSpec scene with the right solver
      settings.
    - `BagHelper`: vertex queries, bag frame, mouth opening, inside and closed checks.
    - `AttachPool`: a runtime pool of `connect` equalities, for grasping film or gluing. A teleop grip button can use
      it the same way.
    - The surface-plane contact bits (`SURFACE_BITS`).
  - In `bag_pack.py`:
    - `BagEnv`'s grasp assist, which runs on every action, scripted or teleop.
    - `YawIK`: gripper yaw control on top of `ArmIK`.
    - `BagArm.jog`: the end-effector velocity hook.
    - The finger-pad contact setup: pads touch the item but not the film.
  - From Task 1: `base.py` (`Task`, `TaskEnv`, `WaypointArm`, `Recorder`, `run_episode`).
- **Lessons that carry over:**
  - Flex needs the discrete integrator, and the arm PD is unchanged under it.
  - Use planes, not static boxes, under IPC flexes.
  - Light flexes need numerically heavier vertices to carry a rigid item.
  - Plan from the deformable's current shape, not its rest pose.
  - Watch for state leaking through `apply()` during `reset()`.
- **Bag-specific:**
  - `STATION`: the riser, positions and item.
  - The `BagPackPolicy` waypoints: lip pinch, insert lane, flap fold.
  - The glue fallback thresholds and the success thresholds.
- A new deformable item in this scene should be one generator module plus one task file, as here. The arms, cameras,
  room, harness and recorder are untouched.

## Task 2b: item into a clear zip bag (지퍼백), press the zip shut (NOR-208, 2026-12-20)

A second bag type on the same station. Two new files in `piper_sim/tasks/`, and no shared file was changed
(`flexbag.py`, `bag_pack.py` and `base.py` are untouched):
- `zipbag.py`: the zip bag (70 lines; built on `flexbag.py`).
- `zip_pack.py`: the task, the zip assist, the closing plan, the CLI (238 lines; built on `bag_pack.py`).

```sh
.venv/bin/python piper_sim/tasks/zip_pack.py run --seed 100 -v          # one episode, print the phases
.venv/bin/python piper_sim/tasks/zip_pack.py run --seed 100 --video piper_sim/renders/zip_pack.mp4
.venv/bin/python piper_sim/tasks/zip_pack.py eval --episodes 20 --out piper_sim/tasks/results/zip_pack_eval.json
.venv/bin/python piper_sim/tasks/zip_pack.py stills --seed 100          # renders/zip_pack_stills.jpg (cam3, A wrist, B wrist)
.venv/bin/python piper_sim/tasks/zip_pack.py scene                      # write tasks/zip_pack_scene.xml (inspection)
.venv/bin/python piper_sim/tasks/zip_pack.py run --seed 100 --no-zip    # without the zip assist (see below)
```

### What happens

1. A pinches the front lip and lifts it. This step is the same as the mailer.
2. B carries the item in under the lip, lets go and backs out. Also the same as the mailer, except the item goes in
   3.5 cm off the bag's centre line, not 5 cm.
3. A lets go of the lip, and the lip falls back onto the back panel.
4. A closes its fingers and presses along its half of the zip, from the sealed end to just past the middle, then
   lifts away.
5. B then presses the other half the same way. One arm at a time, so the hands never meet over the middle.

### The bag (`zipbag.py`)

- **Size:** 20 × 25 cm (GUESS). The parameters are `ZIPBAG`, a copy of `flexbag.BAG` with these changes:
  - No glue.
  - No fold-over flap. The back panel goes only 12 mm past the zip (GUESS), as the strip above a real zip.
    - With the two edges flush, lifting the front lip dragged the back edge up with it, and the item went under the
      bag. The 12 mm strip fixes that.
    - The front strip above the zip is left out: the arm pinches the front lip there.
- **Same as the mailer:** film material, mesh builder (`flexbag.bag_mesh` + `add_bag`), seams, mass trick and
  solver settings.
- **The zip:** the mouth row of the back panel and the lip row of the front panel are the two zip strips. The 5
  interior vertex pairs count; the two end pairs are sealed seams.

### Assists (disclosed)

- **Film grasp:** the same as Task 2. Connect equalities (`AttachPool`) hold the lip; the pads touch only the item.
- **Zip assist (`ZipEnv`):** a real zip shuts because two plastic profiles snap together under a finger. A 33 mm
  shell mesh has no profile, so the sim joins a pair with a soft connect weld when all of these hold:
  - The gripper is commanded shut, and the fingers are shut on nothing (not on film, not on the item).
  - The fingertip passes within 2 cm (xy) and 2 cm above the pair's front vertex.
  - The two strips are already within 3 cm of each other.
- The fingers still do not touch the film: the press is a trigger, not a contact. A teleop user closes the gripper
  and runs it along the zip the same way.
- **Without the assist** (`--no-zip`, seed 100): the item still goes in, but 0 of 5 pairs are joined, so the task
  fails. The strips do touch (4 of 5 within 6 mm), because the open bag lies flat.

### Success check (`ZipPackTask.success`)

Judged 1 s after both arms are done:
- **Item inside:** the same test as Task 2 (`BagHelper.item_inside`).
- **Zip closed:** at least 80 % of the 5 interior pairs are joined. A pair is joined when the zip weld is engaged
  and the two strips are within 6 mm.
  - Touching alone does not count, because an open bag lying flat touches too. It is reported as `zip_touching`.
  - Since the weld pulls the strips together, "joined" says the zip was pressed where the strips were close. It does
    not say the zip would hold if pulled.

### Results (`tasks/results/zip_pack_eval.json`)

| seeds | success | item inside | zip closed | pairs joined | sim time per episode | wall time (Mac mini, one process) |
|---|---|---|---|---|---|---|
| 100–119 | **20/20** | 20/20 | 20/20 | 5/5 in 18 seeds, 4/5 in 2 | 31–33 s | ~12.6 s (≈2.5× real time) |
| 100, `--no-zip` | 0/1 | 1/1 | 0/1 | 0/5 (4/5 touching) | 31.6 s | |

- **Seeds 103 and 106** pass at exactly the 80 % line: the pair nearest B's sealed end stays 38 mm open (the lip had
  not settled there), so it is out of the assist's 3 cm reach. In seed 106 the right seam was also pulled in to 66 mm.
- **Speed:** the smaller bag (7 × 9 vertices per panel) runs about 2.5× faster than the mailer, so 100 scripted
  demos ≈ 21 min on one core.
- **IK:** A's worst error on arriving at a waypoint is ≤ 1 mm in 19 seeds (15 mm once). B's is up to 38 mm, briefly,
  while backing out of the bag deep in its reach. The same happens in the mailer task (26 mm).

### GUESS list

- Bag 20 × 25 cm, 12 mm back strip above the zip, film as `flexbag.BAG`, mass 30 g (real: ~5.5 g of 60 µm PE).
- Item insert line 3.5 cm off the centre (`STATION["insert_x"]`). At 5 cm the item hits the side seam of this
  narrower bag (lifting pulls the seams in) and pushes the bag away.
- Item insert height 28 mm (tcp above the board, `ZipPackPolicy.INSERT_Z`; the mailer uses 20 mm).
  - There is no flap on the board in front of the mouth for the item to ride on.
  - Lower, the item catches the back panel's edge.
- Zip thresholds: press reach 2 cm, strips within 3 cm, joined at 6 mm, 80 % of pairs.
- The bag lies flat, zip toward the arms. Jeff's other option, a bag with handles tied in a knot, was left out:
  a knot is too hard to simulate.

### Reused vs new (env-reuse hypothesis)

Result: a second bag type took one generator module (70 lines) and one task file (238 lines). No shared file was
changed, so the mailer eval is unchanged by construction.
- **Reused unchanged:**
  - `base.py`: Task, TaskEnv, WaypointArm, Recorder, run_episode.
  - `flexbag.py`:
    - `bag_mesh` and `add_bag`: the mesh, film, seams and solver settings.
    - `BagHelper`: vertices, bag frame, `item_inside`.
    - `AttachPool`: the grasp assist and the zip welds.
  - `bag_pack.py`:
    - `riser_spec`, `STATION`, the item and pad contact setup.
    - `BagEnv`: the film grasp assist and reset handling.
    - `YawIK` and `BagArm`.
    - `BagPackPolicy`: lip lift, item pick, the insert plan (`ZipPackPolicy` subclasses it).
    - `stills()`.
- **New:**
  - `ZIPBAG` parameters.
  - `ZipHelper`: zip pairs, gaps, engaged/closed.
  - `ZipEnv`: the zip assist.
  - `ZipPackPolicy._flap_plan`: the zip press, replacing the flap fold.
  - `ZipPackTask.success`.
- **Changed by subclassing or override, not by editing:**
  - `INSERT_Z` (class attribute).
  - `insert_x`: the insert plan is called with this module's `STATION`.
  - `ZipPackTask.build`: copies `BagPackTask.build`'s item and pad lines, because the bag call sits inside it.
- **What did not carry over without tuning:** the insert geometry.
  - The mailer's flap had been doing a job nobody wrote down: it was the ramp the item slid in on.
  - A narrower bag needs the item further from the seams.
  - Both were found from the first failed runs (item under the bag; bag pushed away) and fixed in two parameters.

## 알려진 한계 (known limits): the film passes through the hands (NOR-209, bag_pack and zip_pack)

**Default mode (what eval, teleop and scripted export use):** the fingers and the gripper plate have no film
collision. In the videos the film passes through them. Measured on seed 100 at every 2 ms step with
`renders/nor209/measure.py`:

| | bag_pack | zip_pack |
|---|---|---|
| film inside the finger meshes | **up to 16.8 mm**; > 2 mm for 19 s of a 29 s episode | **up to 15.2 mm**; > 2 mm for 16 s of 32 s |
| film inside the wrist / gripper plate | 7.2 mm | 6.9 mm |
| film inside the item | 1.3 mm | 2.7 mm |
| film through the board / through film | 0 / 0 | 0 / 0 |

- Stills with the overlap marked: `renders/nor209/bag_stills.jpg`, `renders/nor209/zip_stills.jpg`.
- Clips: `renders/nor209/bag_clip.mp4`, `renders/nor209/zip_clip.mp4`.
- Causes and method: `renders/nor209/README.md`.
- This is a simulation gap, not a rendering artifact. Success numbers (bag 18/20, zip 20/20) are measured with it.

**Experimental accurate mode:** `--hand-film on` on `bag_pack.py` / `zip_pack.py`, or `PIPER_HAND_FILM=on` in the
environment. It is meant for videos and penetration measurement only, not for evals or data. It adds:
- film-only collision boxes on the fingers and the plate (contact bit `flexbag.HAND_BITS = 8`);
- a stiffer item contact;
- grip and press heights that keep the fingertips on the film;
- a lip release that lowers the lip first and rises slowly.

Default off leaves the default results unchanged: the 20-seed evals and the fake teleop stream
(`fake_streams/bag_pack.jsonl`, 2/2, 898 / 1128 frames) match HEAD exactly.

Measured on seeds 100–103 (2026-12-21):

| accurate mode | success | finger max | item max | speed |
|---|---|---|---|---|
| bag_pack | **2/4** (101, 103: the bag slides as the item goes in; the item stays out) | 11.6 mm (5.8 mm on seed 100, only at the grasp) | 0.4 mm | 2–11.5× slower than real time, ~178 s physics per episode (default: ~28 s) |
| zip_pack | **0/4** (item not in, or the zip not joined) | 6.3 mm (at the grasp) | 0 | 0.46× real time |

**Plan:** the remaining overlap is mostly while B pushes the item in. B's fingers push on the lifted front panel, and
the light bag slides or crumples. The insert fixture will be decided after the 12/26 real-robot session: a bag
support, a funnel, or a wider mouth opening. Until then, default mode stays as it is.

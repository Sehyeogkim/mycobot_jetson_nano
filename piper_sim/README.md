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

## Teleop and demo recording for Task 1 (NOR-206, 2026-12-20)

Drive the two PIPER arms in the box task with a PS VR2 Sense controller or the keyboard, watch the cameras in a
browser, and record LeRobot episodes. The code is in `teleop/`. No shared sim file was changed.

### Start

```bash
.venv/bin/python piper_sim/teleop/teleop.py                    # keyboard; open http://127.0.0.1:8811/ and click the page
.venv/bin/python piper_sim/teleop/teleop.py --input sense      # PS VR2 Sense (keyboard still works as a fallback)
```

- Useful options:
  - `--root DIR`: dataset folder (default `piper_sim/datasets/box_ball`, which is gitignored).
  - `--seed N`: first scene (default 5000). A reset moves to the next seed.
  - `--headless`: no browser viewer; images are rendered only while recording.
  - `--sensor-fx`: D435 noise on the images.
- The viewer is bound to 127.0.0.1 only. It shows cam3 large, both wrist cameras, and status pills: input, active arm,
  REC and frame count, ball in box / lid angle / SUCCESS, seed, episodes saved, and loop rate.
- Ctrl+C or a kill signal discards an open recording, so no half-written episode is left behind.

### Controls

| Sense (right) | Keyboard | Action |
|---|---|---|
| stick | W A S D | move the hand in x/y, in cam3's picture frame (up = away from cam3) |
| R2 trigger | Down arrow | move down (analog on the trigger) |
| circle (hold) | Up arrow | move up |
| grip (R1) held | Space held | close the gripper; release to open |
| cross, short press | Enter | start recording / save the episode |
| cross, long press (1 s) | Backspace | discard the current recording |
| stick click, short | Tab | switch arm A ↔ B |
| stick click, long (1 s) | N | reset the scene with the next seed (discards an open recording) |
| — | Shift held | slow mode (×0.3) |

- Limits: 0.12 m/s in x/y and 0.10 m/s in z. Deadzone 0.12 on the stick and 0.08 on the trigger, then an expo curve
  for fine control near the centre.
- With both controllers connected, left drives arm A and right drives arm B at the same time. Arm switching is then
  off.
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
| `observation.environment_state` | 8 | ball xyz, box xyz, box yaw, lid angle (privileged; leave it out for training) |
| `action` | 14 | joint targets and gripper command sent to the sim, same layout as the state |
| `action.tcp_target` | 6 | the Cartesian target behind the action |
| `next.reward`, `next.done`, `next.success` | 1 | reward and success are 1 when the task check passes |

- Each line of `episodes.jsonl` also carries `source` (teleop / scripted), `seed`, `input`, `success` and `lid_deg`.
  Every saved episode is kept, including failed ones, so filter on `success` when needed.
- Each frame's observation is recorded before its action is applied.

### Scripted demos in the same format

```bash
.venv/bin/python piper_sim/teleop/export_scripted.py --episodes 20 --first-seed 100     # appends to datasets/box_ball
```

- This runs `BoxBallPolicy` from the READY pose through the same session, cameras and writer, with `source` "scripted".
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

### Not tested yet (needs Jeff)

- A real Sense controller: none is paired with the mac mini.
- To test it:
  1. Pair the right Sense, and the left one if available, with this Mac over Bluetooth.
  2. Build `sense_pair`, run `./sense_pair --list`, and allow input monitoring if macOS asks.
  3. Run `teleop.py --input sense` and record a few episodes.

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

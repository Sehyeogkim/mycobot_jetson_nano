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

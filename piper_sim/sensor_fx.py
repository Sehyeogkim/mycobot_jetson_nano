"""Optional Intel RealSense D435-like sensor effects for the sim cameras (post-process, numpy only).

Off by default. Turn on with SimEnv(sensor_fx=True), `--sensor-fx` on sim_env.py / web_viewer.py, the viewer's
"센서 효과" button, or the environment variable PIPER_SENSOR_FX=1.

    rgb   = SensorFX().rgb(img)            # HxWx3 uint8 -> HxWx3 uint8
    depth = SensorFX().depth(z)           # HxW float32 metres (0 = no reading) -> same

All the numbers are in PARAMS below. Where a value comes from Intel's D400 datasheet (doc 337029, rev 0.15+) or
its depth-quality white paper ("Tuning depth cameras for best performance", RMS formula), the comment says so;
everything else is a hand-tuned guess to look like real frames and is marked GUESS.

Notes on what the sim does differently from a real D435:
- The sim renders depth from the colour camera's pose and FOV, i.e. it is already "aligned to colour"
  (rs.align(rs.stream.color)). The stereo shadow is computed as if the left IR imager sat at the colour camera.
- The wrist cameras' model is unknown, so they get the same D435 effects for now.
"""
import os

import numpy as np

PARAMS = dict(
    # ---- depth (D435, datasheet / white paper)
    baseline_m=0.050,          # stereo baseline 50 mm (datasheet)
    depth_hfov_deg=87.0,       # depth FOV 87 x 58 deg (datasheet). Used for the stereo focal length in pixels
    depth_width_px=848,        # recommended depth resolution 848x480 (white paper: best depth quality)
    subpixel=0.08,             # stereo matching subpixel RMS, 0.05-0.1 typical (white paper). RMS error =
                               #   z^2 * subpixel / (focal_px * baseline) -> ~3.6 mm at 1 m, ~14 mm at 2 m,
                               #   inside the datasheet's "<2 % at 2 m" absolute-accuracy spec.
    min_z_m=0.28,              # min-Z ~0.28 m at 1280x720 (datasheet; 0.195 m at 848x480). Below -> 0
    max_z_m=4.0,               # usable range we report; datasheet "ideal range" 0.3-3 m, max ~10 m. GUESS cut-off
    depth_unit_m=0.001,        # default depth units 1 mm (z16 stream). Values are quantised to this
    edge_rel_jump=0.03,        # a neighbour > 3 % farther counts as a depth discontinuity. GUESS
    edge_drop_p=0.5,           # probability a discontinuity pixel reads 0 (flying-pixel filter / failed match). GUESS
    edge_width_px=1,           # discontinuities are dilated by this many pixels before dropping. GUESS
    stereo_shadow=True,        # invalid band left of foreground objects (seen by the left imager only), datasheet
                               #   "occlusion shadow" on the left side of objects for the left-imager reference
    speckle_p=0.002,           # random isolated holes (low texture / IR saturation). GUESS
    # ---- colour (D435 RGB sensor OV2740, 1920x1080 rolling shutter, datasheet). Noise values are GUESSES
    blur_sigma_px=0.6,         # slight optical blur / demosaic softness, at 320 px width; scales with width
    shot_noise=0.012,          # photon shot noise: std = shot_noise * sqrt(level) (level in 0..1)
    read_noise=0.006,          # sensor read noise std (0..1 scale)
    exposure_jitter=0.06,      # auto-exposure gain varies frame to frame by +-6 % (1 sigma)
    wb_jitter=0.025,           # auto white balance per-channel gain jitter, 1 sigma
    wb_bias=(1.03, 1.0, 0.95),  # constant slightly warm cast of indoor auto-WB. GUESS
    ref_width_px=320,          # width the pixel-sized values above are tuned for
)


def enabled_from_env():
    return os.environ.get("PIPER_SENSOR_FX", "0").lower() in ("1", "true", "yes", "on")


def _blur(img, sigma):
    """Separable gaussian blur on HxW or HxWxC float, edge-padded."""
    if sigma <= 0.05:
        return img
    r = max(1, int(np.ceil(2.5 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = img
    for axis in (0, 1):
        pad = [(0, 0)] * img.ndim
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        n = out.shape[axis]
        out = sum(k[i] * np.take(p, np.arange(i, i + n), axis=axis) for i in range(2 * r + 1))
    return out


def _dilate(mask, r):
    out = mask.copy()
    for _ in range(r):
        m = out.copy()
        m[1:] |= out[:-1]
        m[:-1] |= out[1:]
        m[:, 1:] |= out[:, :-1]
        m[:, :-1] |= out[:, 1:]
        out = m
    return out


class SensorFX:
    def __init__(self, seed=0, **overrides):
        self.p = dict(PARAMS, **overrides)
        self.rng = np.random.default_rng(seed)

    # ---- colour
    def rgb(self, img):
        p, rng = self.p, self.rng
        h, w = img.shape[:2]
        scale = w / p["ref_width_px"]
        x = (img.astype(np.float32) / 255.0) ** 2.2                      # to linear light
        gain = 1.0 + rng.normal(0, p["exposure_jitter"])
        wb = np.asarray(p["wb_bias"]) * (1.0 + rng.normal(0, p["wb_jitter"], 3))
        x = x * (gain * wb).astype(np.float32)
        x = _blur(x, p["blur_sigma_px"] * scale)
        std = np.sqrt((p["shot_noise"] ** 2) * np.clip(x, 0, None) + p["read_noise"] ** 2)
        x = x + rng.standard_normal(x.shape).astype(np.float32) * std
        x = np.clip(x, 0, 1) ** (1 / 2.2)
        return (x * 255 + 0.5).astype(np.uint8)

    # ---- depth
    def focal_px(self, width):
        """Stereo focal length in pixels of a depth image `width` wide (D435 depth imager FOV)."""
        f848 = (self.p["depth_width_px"] / 2) / np.tan(np.radians(self.p["depth_hfov_deg"] / 2))
        return f848 * width / self.p["depth_width_px"]

    def depth(self, z, min_z=None, max_z=None):
        """min_z / max_z override the D435 range (e.g. for the wrist cameras, whose model is unknown)."""
        p, rng = self.p, self.rng
        min_z = p["min_z_m"] if min_z is None else min_z
        max_z = p["max_z_m"] if max_z is None else max_z
        z = z.astype(np.float32).copy()
        h, w = z.shape
        valid = z > 0
        f = self.focal_px(w)
        bf = f * p["baseline_m"]

        # 1. Stereo occlusion shadow: a pixel is invalid if something nearer to its right hides it from the
        #    right imager. Disparity d = f*B/z; pixel u is hidden if max_{u2>u}(d(u2) - (u2-u)) > d(u).
        if p["stereo_shadow"]:
            d = np.where(valid, bf / np.maximum(z, 1e-6), 0.0)
            run = np.full(h, -np.inf, np.float32)
            hidden = np.zeros_like(valid)
            for u in range(w - 1, -1, -1):
                hidden[:, u] = run > d[:, u] + 0.5
                run = np.maximum(run - 1.0, d[:, u])
            z[hidden] = 0.0

        # 2. Holes along depth discontinuities.
        zz = np.where(valid, z, np.inf)
        jump = np.zeros_like(valid)
        for a, b in ((zz[1:], zz[:-1]), (zz[:, 1:], zz[:, :-1])):
            both = np.isfinite(a) & np.isfinite(b)
            j = np.zeros_like(both)
            j[both] = np.abs(a[both] - b[both]) > p["edge_rel_jump"] * np.minimum(a[both], b[both])
            if a.shape[0] < h:
                jump[1:] |= j
                jump[:-1] |= j
            else:
                jump[:, 1:] |= j
                jump[:, :-1] |= j
        jump = _dilate(jump, max(0, p["edge_width_px"] - 1))
        z[jump & (rng.random(z.shape) < p["edge_drop_p"])] = 0.0
        z[rng.random(z.shape) < p["speckle_p"]] = 0.0

        # 3. Range-dependent noise (RMS error grows with z^2), quantisation, range cut-off.
        sigma = z ** 2 * p["subpixel"] / bf
        z = z + rng.standard_normal(z.shape).astype(np.float32) * sigma
        z = np.round(z / p["depth_unit_m"]) * p["depth_unit_m"]
        z[(z < min_z) | (z > max_z)] = 0.0
        return z.astype(np.float32)

"""Procedural cardboard textures for the box task (numpy only, fixed seed, nothing downloaded: CC0 like the code).

    .venv/bin/python piper_sim/tasks/box_textures.py     # writes piper_sim/textures/{kraft,flute_edge,tape}.png

Kept out of make_textures.py on purpose: adding to that file's main() would shift its random stream and change
the existing textures. This uses its own seed and only adds new files.

Scale (the box mesh's texture coordinates are in metres divided by these, so features have real sizes):
  kraft.png       512 px = KRAFT_M (208 mm): liner paper, fibre streaks, specks, faint flute washboard every 6.5 mm
  flute_edge.png  256 px along the cut = EDGE_M (26 mm = 4 flutes), 64 px across the board thickness
  tape.png        256 px = TAPE_M (64 mm): brown packing tape, faint lengthwise streaks
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_textures import fft_noise, save  # noqa: E402

FLUTE_PITCH = 0.0065      # B-flute is ~6.5 mm (C-flute ~7.9 mm). Which one the real box uses: GUESS
KRAFT_M = 32 * FLUTE_PITCH
EDGE_M = 4 * FLUTE_PITCH
TAPE_M = 0.064
KRAFT_RGB = np.array([0.72, 0.54, 0.35])   # unbleached kraft liner, sRGB. GUESS from typical boxes


def aniso_noise(n, m, beta, stretch, rng):
    """Periodic noise with streaks along the image's x axis (paper machine direction)."""
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(m)[None, :] * stretch
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1
    spec = (rng.standard_normal((n, m)) + 1j * rng.standard_normal((n, m))) / f ** beta
    spec[0, 0] = 0
    x = np.real(np.fft.ifft2(spec))
    return (x - x.min()) / (x.max() - x.min())


def kraft(rng, n=512):
    img = KRAFT_RGB + (fft_noise(n, n, 1.4, rng)[..., None] - 0.5) * 0.07          # blotchy pulp density
    img += (aniso_noise(n, n, 1.0, 8.0, rng)[..., None] - 0.5) * 0.06               # fibre streaks
    img += (rng.random((n, n, 1)) - 0.5) * 0.035                                    # paper grain
    yy, xx = np.mgrid[0:n, 0:n]
    for colour, count, length in (((0.30, 0.20, 0.12), 300, 7), ((0.78, 0.64, 0.46), 200, 5),
                                  ((0.18, 0.15, 0.12), 60, 3)):                     # dark / light fibres, specks
        for _ in range(count):
            cy, cx = rng.random(2) * n
            ang = rng.normal(0, 0.35)                                                # mostly along machine dir
            ln = rng.uniform(1, length)
            dx = (xx - cx + n / 2) % n - n / 2
            dy = (yy - cy + n / 2) % n - n / 2
            u = dx * np.cos(ang) + dy * np.sin(ang)
            v = -dx * np.sin(ang) + dy * np.cos(ang)
            mask = (np.abs(u) < ln) & (np.abs(v) < 0.6)
            img[mask] = img[mask] * 0.7 + np.array(colour) * 0.3
    period = n / 32                                                                  # flute washboard, 16 px
    wash = 0.5 + 0.5 * np.cos(2 * np.pi * yy / period)
    img *= (1 - 0.035 * wash)[..., None]
    return img


def flute_edge(rng, w=256, h=64):
    """Cut edge of single-wall corrugated board: two liners with the wavy fluting between, dark air gaps."""
    v, u = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]       # v across the thickness, u along the cut
    liner = 0.11                                                       # each liner ~0.45 mm of 4 mm
    img = np.zeros((h, w, 3)) + np.array([0.20, 0.13, 0.08])           # shadow inside the flutes
    wave = 0.5 + (0.5 - liner - 0.04) * np.sin(2 * np.pi * u * 4)        # 4 flutes across the tile
    flute = np.abs(v - wave) < 0.06
    img[flute] = KRAFT_RGB * 0.95
    edge_light = (v < liner) | (v > 1 - liner)
    img[edge_light] = KRAFT_RGB * 1.05
    img += (rng.random((h, w, 1)) - 0.5) * 0.05
    return img


def tape(rng, n=256):
    """Tan polypropylene packing tape: smooth, faint lengthwise streaks (tape runs along the image's y axis)."""
    base = np.array([0.80, 0.60, 0.34])
    streak = aniso_noise(n, n, 1.0, 0.08, rng)                          # stretched along y
    return base + (streak[..., None] - 0.5) * 0.05 + (rng.random((n, n, 1)) - 0.5) * 0.01


def main():
    rng = np.random.default_rng(205)
    save("kraft", kraft(rng))
    save("flute_edge", flute_edge(rng))
    save("tape", tape(rng))
    print("wrote kraft.png, flute_edge.png, tape.png")


if __name__ == "__main__":
    main()

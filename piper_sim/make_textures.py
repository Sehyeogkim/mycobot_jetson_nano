"""Generate the sim's textures procedurally (numpy only, fixed seeds) into piper_sim/textures/.

    python piper_sim/make_textures.py

Nothing is downloaded: every texture is made here, so they carry no third-party license (CC0, same as the code).
Tiling textures are made periodic (FFT noise, wrap-around chips) so they repeat without seams.
"""
import pathlib

import numpy as np
from PIL import Image

OUT = pathlib.Path(__file__).parent / "textures"


def fft_noise(n, m, beta, rng):
    """Periodic 1/f^beta noise, n x m, scaled to 0..1."""
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(m)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1
    spec = (rng.standard_normal((n, m)) + 1j * rng.standard_normal((n, m))) / f ** beta
    spec[0, 0] = 0
    x = np.real(np.fft.ifft2(spec))
    return (x - x.min()) / (x.max() - x.min())


def save(name, arr):
    OUT.mkdir(exist_ok=True)
    Image.fromarray(np.clip(arr * 255 + 0.5, 0, 255).astype(np.uint8)).save(OUT / f"{name}.png", optimize=True)


def terrazzo(rng, n=512):
    """Warm grey terrazzo floor tile: fine noise + wrap-around chips of stone."""
    base = np.array([0.80, 0.78, 0.74])
    img = base + (fft_noise(n, n, 1.2, rng)[..., None] - 0.5) * 0.06
    img += (rng.random((n, n, 1)) - 0.5) * 0.05
    yy, xx = np.mgrid[0:n, 0:n]
    chips = [([0.60, 0.58, 0.55], 900, (1.2, 3)), ([0.90, 0.89, 0.86], 700, (1.2, 3.5)),
             ([0.70, 0.64, 0.58], 300, (1.2, 3)), ([0.45, 0.45, 0.46], 200, (1, 2))]
    for colour, count, (rmin, rmax) in chips:
        for _ in range(count):
            cy, cx = rng.random(2) * n
            r = rng.uniform(rmin, rmax)
            dy = (yy - cy + n / 2) % n - n / 2
            dx = (xx - cx + n / 2) % n - n / 2
            ang = rng.uniform(0, np.pi)
            u = dx * np.cos(ang) + dy * np.sin(ang)
            v = -dx * np.sin(ang) + dy * np.cos(ang)
            mask = (u / r) ** 2 + (v / (r * rng.uniform(0.5, 1))) ** 2 < 1
            img[mask] = np.array(colour) + rng.normal(0, 0.02)
    return img


def wall(rng, n=512):
    """Off-white painted wall with faint roller mottling."""
    img = np.array([0.90, 0.89, 0.86]) + (fft_noise(n, n, 1.6, rng)[..., None] - 0.5) * 0.05
    return img + (rng.random((n, n, 1)) - 0.5) * 0.015


def plastic(rng, n=256, colour=(0.92, 0.92, 0.90), amp=0.025):
    """Matte moulded plastic: base colour + fine grain."""
    return np.array(colour) + (fft_noise(n, n, 0.6, rng)[..., None] - 0.5) * amp


def can_label(rng, w=512, h=256):
    """Generic soda can: label wraps u = 0..1 around, v 0.08..0.92 = side; v > 0.95 = aluminium for the lids.
    Deliberately brand-free: red with a white wave band and silver rims."""
    v, u = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    img = np.zeros((h, w, 3)) + [0.70, 0.06, 0.08]
    img += (fft_noise(h, w, 1.0, rng)[..., None] - 0.5) * 0.04
    wave = 0.55 + 0.07 * np.sin(2 * np.pi * u * 2) + 0.02 * np.sin(2 * np.pi * u * 5)
    img[(v > wave - 0.06) & (v < wave)] = [0.95, 0.94, 0.92]
    img[(v > wave - 0.11) & (v < wave - 0.08)] = [0.95, 0.80, 0.20]
    for v0 in range(4):                                     # four simple "text" bars, not real letters
        sel = (u % 0.25 > 0.06) & (u % 0.25 < 0.19) & (v > 0.30) & (v < 0.38)
        sel &= np.sin(u * 2 * np.pi * 40) > -0.2
        img[sel] = [0.97, 0.96, 0.94]
    metal = np.array([0.78, 0.79, 0.80]) + (rng.random((h, w, 1)) - 0.5) * 0.05
    rim = (v < 0.08) | (v > 0.92)
    img[rim] = metal[rim] * (0.85 + 0.15 * np.cos(v[rim] * 60))[..., None]
    return img


def tennis_ball(rng, w=512, h=256):
    """Equirectangular texture (u = longitude, v = latitude) of an optic-yellow felt ball with the white seam."""
    v, u = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    lon, lat = u * 2 * np.pi, (v - 0.5) * np.pi
    p = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    t = np.linspace(0, 2 * np.pi, 800)
    a, b = 0.75, 0.25                                       # classic seam curve on the sphere
    c = np.stack([a * np.cos(t) + b * np.cos(3 * t), a * np.sin(t) - b * np.sin(3 * t),
                  2 * np.sqrt(a * b) * np.sin(2 * t)], -1)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    dist = np.arccos(np.clip((p.reshape(-1, 3) @ c.T).max(1), -1, 1)).reshape(h, w)
    felt = np.array([0.80, 0.90, 0.22]) + (rng.random((h, w, 1)) - 0.5) * 0.10
    felt += (fft_noise(h, w, 0.8, rng)[..., None] - 0.5) * 0.06
    seam = np.clip(1 - (dist - 0.045) / 0.015, 0, 1)[..., None]
    return felt * (1 - seam) + np.array([0.93, 0.93, 0.88]) * seam


def main():
    rng = np.random.default_rng(7)
    save("terrazzo", terrazzo(rng))
    save("wall", wall(rng))
    save("car_plastic", plastic(rng))
    save("rubber", plastic(rng, colour=(0.10, 0.10, 0.11), amp=0.04))
    save("can_label", can_label(rng))
    save("tennis_ball", tennis_ball(rng))
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()

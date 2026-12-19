"""Pluggable VLM pointing backends for the sim harness.

Every backend implements
    point(rgb, arm, labels, cam, context="") -> {"points": {label: (u, v) px}, "usage": {...}}
on the cam3 frame (HxWx3 uint8). The VLM only marks pixels; xh_sim turns pixels into 3D with depth.

Backends:
  MockVLM          - privileged: projects the true object positions into the image, plus optional gaussian
                     pixel noise and a "miss" rate (the point lands beside the object), to exercise rescue.
  GeminiERBackend  - Gemini Robotics-ER (points as [y, x] normalised to 0-1000, its native format).
  OpenAIBackend    - OpenAI Responses API with an image input.
  AnthropicBackend - Claude Messages API (anthropic SDK) with an image input.

The three paid backends are written but have NOT been called. They refuse to run unless the environment has
XH_ALLOW_PAID=1 and the provider's key variable (GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY or an
`ant auth login` profile). Keys are only read from the environment; never put them in this repo.

    python piper_sim/harness/xh_sim.py cost     # dry-run cost table, no network
"""
import base64
import io
import json
import os
import re
import urllib.request

import numpy as np
from PIL import Image

# What each label means on cam3. cam3 looks toward -y, so picture-right is world -x: robot A (x < 0) works the
# RIGHT half of the picture and robot B the left half.
SIDE = {"a": "right", "b": "left"}
DESCRIBE = {
    "can": "the red drink can",
    "ball": "the yellow-green tennis ball",
    "basket": "the centre of the clear plastic basket's floor",
}


def prompt_for(arm, labels, context=""):
    items = "; ".join(f'"{l}": {DESCRIBE[l]}' for l in labels)
    p = (f"This is a camera image looking down at the floor in front of two mobile robot arms. "
         f"Only consider the {SIDE[arm]} half of the image (robot {arm.upper()}'s work area). "
         f"Point to each of these objects in that half: {items}. "
         'Answer with JSON only: [{"label": <label>, "point": [y, x]}, ...] where y and x are normalised to '
         "0-1000 (0,0 = top-left). Leave out an object you cannot see.")
    if context:
        p += f" Note: the previous attempt failed ({context}); the objects may have moved, look again."
    return p


def parse_points(text, labels, w, h):
    """Parse [{"label", "point": [y, x] 0-1000}] (possibly inside ``` fences) into {label: (u, v) px}."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        raise ValueError(f"no JSON list in reply: {text[:200]!r}")
    out = {}
    for item in json.loads(m.group(0)):
        label, (y, x) = item.get("label"), item.get("point", (None, None))
        if label in labels and x is not None:
            out[label] = (float(x) / 1000 * w, float(y) / 1000 * h)
    return out


def jpeg_b64(rgb, quality=90):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- mock
class MockVLM:
    """Ground-truth pointing. Uses privileged object positions, so it measures the harness, not a model."""

    name = "mock"
    TARGETS = {"can": ("can_{arm}", 0.0), "ball": ("ball_{arm}", 0.0), "basket": ("basket_{arm}", 0.004)}

    def __init__(self, noise_px=0.0, miss_rate=0.0, miss_px=(25, 55)):
        self.noise_px, self.miss_rate, self.miss_px = noise_px, miss_rate, miss_px
        self.env, self.rng = None, np.random.default_rng(0)

    def bind(self, env, rng):
        self.env, self.rng = env, rng

    def describe(self):
        return {"backend": self.name, "noise_px": self.noise_px, "miss_rate": self.miss_rate}

    def point(self, rgb, arm, labels, cam, context=""):
        h, w = rgb.shape[:2]
        pts = {}
        for label in labels:
            body, dz = self.TARGETS[label]
            p = self.env.d.body(body.format(arm=arm)).xpos.copy()
            p[2] += dz
            u, v = cam.project(p)
            u, v = u + self.rng.normal(0, self.noise_px), v + self.rng.normal(0, self.noise_px)
            if label != "basket" and self.rng.random() < self.miss_rate:
                a, r = self.rng.uniform(0, 2 * np.pi), self.rng.uniform(*self.miss_px)
                u, v = u + r * np.cos(a), v + r * np.sin(a)
            pts[label] = (float(np.clip(u, 0, w - 1)), float(np.clip(v, 0, h - 1)))
        prompt = prompt_for(arm, labels, context)
        return {"points": pts, "usage": {"prompt_chars": len(prompt), "image_px": [w, h]}}


# ---------------------------------------------------------------- paid backends (not called)
class PaidBackend:
    name = "paid"
    key_env = None

    def __init__(self, model=None):
        self.model = model or self.default_model

    def describe(self):
        return {"backend": self.name, "model": self.model}

    def _guard(self):
        if os.environ.get("XH_ALLOW_PAID") != "1":
            raise RuntimeError(f"{self.name}: paid calls are disabled (set XH_ALLOW_PAID=1 after approval)")

    def _key(self):
        key = os.environ.get(self.key_env)
        if not key:
            raise RuntimeError(f"{self.name}: {self.key_env} is not set")
        return key

    def _post(self, url, body, headers):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", **headers})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())


class GeminiERBackend(PaidBackend):
    """Gemini Robotics-ER via the Gemini API generateContent endpoint. Thinking budget 0 for plain pointing."""
    name = "gemini-er"
    default_model = "gemini-robotics-er-2-preview"
    key_env = "GEMINI_API_KEY"

    def point(self, rgb, arm, labels, cam, context=""):
        self._guard()
        h, w = rgb.shape[:2]
        body = {"contents": [{"parts": [
                    {"inline_data": {"mime_type": "image/jpeg", "data": jpeg_b64(rgb)}},
                    {"text": prompt_for(arm, labels, context)}]}],
                "generationConfig": {"temperature": 0.5, "thinkingConfig": {"thinkingBudget": 0}}}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        r = self._post(url, body, {"x-goog-api-key": self._key()})
        text = "".join(p.get("text", "") for p in r["candidates"][0]["content"]["parts"])
        u = r.get("usageMetadata", {})
        return {"points": parse_points(text, labels, w, h),
                "usage": {"input_tokens": u.get("promptTokenCount"), "output_tokens": u.get("candidatesTokenCount"),
                          "thinking_tokens": u.get("thoughtsTokenCount")}}


class OpenAIBackend(PaidBackend):
    """OpenAI Responses API, low reasoning effort."""
    name = "openai"
    default_model = "gpt-5.6-terra"
    key_env = "OPENAI_API_KEY"

    def point(self, rgb, arm, labels, cam, context=""):
        self._guard()
        h, w = rgb.shape[:2]
        body = {"model": self.model, "reasoning": {"effort": "low"},
                "input": [{"role": "user", "content": [
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{jpeg_b64(rgb)}"},
                    {"type": "input_text", "text": prompt_for(arm, labels, context)}]}]}
        r = self._post("https://api.openai.com/v1/responses", body, {"Authorization": f"Bearer {self._key()}"})
        text = "".join(c.get("text", "") for o in r.get("output", []) if o.get("type") == "message"
                       for c in o.get("content", []))
        u = r.get("usage", {})
        return {"points": parse_points(text, labels, w, h),
                "usage": {"input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens")}}


class AnthropicBackend(PaidBackend):
    """Claude via the official anthropic SDK (imported only when called; not installed in .venv yet).
    Claude Opus 5.5: thinking is always on, so effort is set low; server-side refusal fallbacks enabled."""
    name = "anthropic"
    default_model = "claude-opus-5-5"
    key_env = "ANTHROPIC_API_KEY"

    def _key(self):
        return None            # the SDK resolves ANTHROPIC_API_KEY or an `ant auth login` profile itself

    def point(self, rgb, arm, labels, cam, context=""):
        self._guard()
        import anthropic
        h, w = rgb.shape[:2]
        client = anthropic.Anthropic()
        resp = client.beta.messages.create(
            model=self.model, max_tokens=2000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg_b64(rgb)}},
                {"type": "text", "text": prompt_for(arm, labels, context)}]}])
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"refused: {resp.stop_details}")
        text = "".join(b.text for b in resp.content if b.type == "text")
        return {"points": parse_points(text, labels, w, h),
                "usage": {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}}


# ---------------------------------------------------------------- dry-run cost estimate
# List prices, USD per 1M tokens, read 2026-12-19:
#   Gemini: https://aistudio.google.com/docs/pricing (ai.google.dev/gemini-api/docs/pricing redirects there).
#           gemini-robotics-er-2-preview $1.00 in / $5.00 out (incl. thinking) through 2026-12-31,
#           then $2.00 / $10.00 from 2027-01-01. Gemini 3 Flash Preview $0.50 / $3.00.
#   OpenAI: https://developers.openai.com/api/docs/pricing (standard tier, <272K context).
#           gpt-5.6-sol $5/$30, gpt-5.6-terra $2/$12, gpt-5.6-luna $0.20/$1.20.
#   Anthropic: Claude API model table (claude-api reference, cached 2026-11-03; platform.claude.com pricing).
#           claude-opus-5-5 $4/$20, claude-sonnet-5-5 $2/$10, claude-haiku-5-5 $0.10/$0.50.
# Image tokens for one 640x360 JPEG (ESTIMATES; a real call's usage replaces them):
#   Gemini: 258 (one tile) .. 1120 (Gemini 3 "high" media resolution); Anthropic: w*h/750 = 307;
#   OpenAI: ~240 (32-px patches) .. 765 (tile formula). Text prompt ~180 tokens. Output: 80 (JSON only) to
#   600 (with some reasoning/thinking tokens, which are billed as output).
MODELS = [
    # backend, model, $in, $out, image tokens (lo, hi), output tokens (lo, hi), note
    ("gemini-er", "gemini-robotics-er-2-preview", 1.00, 5.00, (258, 1120), (80, 600), "price to 2026-12-31"),
    ("gemini-er", "gemini-robotics-er-2-preview (2027)", 2.00, 10.00, (258, 1120), (80, 600), "from 2027-01-01"),
    ("gemini", "gemini-3-flash-preview", 0.50, 3.00, (258, 1120), (80, 600), ""),
    ("openai", "gpt-5.6-terra", 2.00, 12.00, (240, 765), (80, 600), "reasoning low"),
    ("openai", "gpt-5.6-luna", 0.20, 1.20, (240, 765), (80, 600), "reasoning low"),
    ("openai", "gpt-5.6-sol", 5.00, 30.00, (240, 765), (80, 600), "reasoning low"),
    ("anthropic", "claude-opus-5-5", 4.00, 20.00, (307, 307), (150, 800), "thinking always on, effort low"),
    ("anthropic", "claude-sonnet-5-5", 2.00, 10.00, (307, 307), (150, 800), ""),
    ("anthropic", "claude-haiku-5-5", 0.10, 0.50, (307, 307), (150, 800), ""),
]
PROMPT_TOKENS = 180
# VLM calls per episode (both arms), measured with the mock (episodes/final/results.json): 2.0 with exact pointing
# (one start call per arm), 4.7 with 6 px noise + 15 % misses (start calls + rescues). Real models fall in between.
CALLS_PER_EPISODE = {"clean": 2.0, "noisy": 4.7}


def cost_rows(calls=CALLS_PER_EPISODE):
    rows = []
    for backend, model, pin, pout, (ilo, ihi), (olo, ohi), note in MODELS:
        lo = ((PROMPT_TOKENS + ilo) * pin + olo * pout) / 1e6
        hi = ((PROMPT_TOKENS + ihi) * pin + ohi * pout) / 1e6
        rows.append({"backend": backend, "model": model, "per_call": (lo, hi),
                     "per_episode": (lo * calls["clean"], hi * calls["noisy"]),
                     "per_20_eval": (20 * lo * calls["clean"], 20 * hi * calls["noisy"]), "note": note})
    return rows


def print_cost_table(calls=CALLS_PER_EPISODE):
    print(f"Dry run, no API calls. Calls per episode: {calls['clean']} (clean) .. {calls['noisy']} (noisy pointing).")
    print(f"{'backend':10s} {'model':38s} {'$ per call':>18s} {'$ per episode':>20s} {'$ per 20-ep eval':>20s}  note")
    for r in cost_rows(calls):
        f = lambda t: f"{t[0]:.5f}-{t[1]:.5f}"
        print(f"{r['backend']:10s} {r['model']:38s} {f(r['per_call']):>18s} {f(r['per_episode']):>20s} "
              f"{f(r['per_20_eval']):>20s}  {r['note']}")

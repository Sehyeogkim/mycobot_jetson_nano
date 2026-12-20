"""Write episodes as a LeRobot dataset, format **v2.1** (what lerobot 0.1.x-0.3.x reads; lerobot >= 0.4 reads v3.0
and ships a converter: `python -m lerobot.datasets.v30.convert_dataset_v21_to_v30`).

Layout (one parquet + one mp4 per camera per episode):
    <root>/meta/info.json
    <root>/meta/tasks.jsonl            {"task_index": 0, "task": "..."}
    <root>/meta/episodes.jsonl         {"episode_index": 0, "tasks": [...], "length": N, + our extras: source, seed, success}
    <root>/meta/episodes_stats.jsonl   per-episode min / max / mean / std / count of every feature
    <root>/data/chunk-000/episode_000000.parquet
    <root>/videos/chunk-000/observation.images.<cam>/episode_000000.mp4

Videos are h264 / yuv420p with a keyframe every 2 frames (LeRobot's own default is AV1; h264 decodes everywhere and
LeRobot's pyav / torchcodec backends read it). Only numpy, pyarrow and the ffmpeg binary are needed: lerobot itself
is not imported (it needs Python >= 3.10 and torch).
"""
import json
import pathlib
import shutil
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CODEBASE_VERSION = "v2.1"
CHUNK = 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def vector_feature(names):
    return {"dtype": "float32", "shape": [len(names)], "names": list(names)}


def video_feature(h, w, fps):
    return {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
            "info": {"video.height": h, "video.width": w, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "video.fps": fps, "video.channels": 3, "has_audio": False}}


SCALARS = {
    "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    "frame_index": {"dtype": "int64", "shape": [1], "names": None},
    "episode_index": {"dtype": "int64", "shape": [1], "names": None},
    "index": {"dtype": "int64", "shape": [1], "names": None},
    "task_index": {"dtype": "int64", "shape": [1], "names": None},
    "next.reward": {"dtype": "float32", "shape": [1], "names": None},
    "next.done": {"dtype": "bool", "shape": [1], "names": None},
    "next.success": {"dtype": "bool", "shape": [1], "names": None},
}


def _stats(x):
    x = np.asarray(x, np.float64)
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(), "count": [int(len(x))]}


def _image_stats(frames):
    """Per-channel stats over sampled frames, scaled to 0..1, shape [3, 1, 1] like LeRobot computes."""
    x = np.stack(frames).astype(np.float64) / 255.0           # n, h, w, 3
    c = x.reshape(-1, 3)
    wrap = lambda v: [[[float(a)]] for a in v]                 # noqa: E731
    return {"min": wrap(c.min(0)), "max": wrap(c.max(0)), "mean": wrap(c.mean(0)), "std": wrap(c.std(0)),
            "count": [len(frames)]}


class LeRobotWriter:
    """features: {name: feature dict} for the non-video vectors; cams: {key: (h, w)} -> observation.images.<key>."""

    def __init__(self, root, fps, vectors, cams, robot_type="piper_x2_sim"):
        self.root = pathlib.Path(root)
        self.fps = fps
        self.cams = dict(cams)
        feats = {f"observation.images.{k}": video_feature(h, w, fps) for k, (h, w) in self.cams.items()}
        feats.update(vectors)
        feats.update(SCALARS)
        info_path = self.root / "meta" / "info.json"
        if info_path.exists():                                  # append to an existing dataset
            self.info = json.loads(info_path.read_text())
            if self.info["codebase_version"] != CODEBASE_VERSION or self.info["fps"] != fps:
                raise ValueError(f"{root}: version / fps differ from this writer")
            if set(self.info["features"]) != set(feats):
                raise ValueError(f"{root}: features differ: {sorted(set(self.info['features']) ^ set(feats))}")
            self.tasks = [json.loads(s)["task"] for s in (self.root / "meta" / "tasks.jsonl").read_text().split("\n")
                          if s.strip()]
        else:
            (self.root / "meta").mkdir(parents=True, exist_ok=True)
            self.info = {"codebase_version": CODEBASE_VERSION, "robot_type": robot_type, "total_episodes": 0,
                         "total_frames": 0, "total_tasks": 0, "total_videos": 0, "total_chunks": 0,
                         "chunks_size": CHUNK, "fps": fps, "splits": {"train": "0:0"}, "data_path": DATA_PATH,
                         "video_path": VIDEO_PATH, "features": feats}
            self.tasks = []
            self._write_meta()
        self.ep = None

    # ---- episode
    @property
    def recording(self):
        return self.ep is not None

    def start_episode(self, task, extra=None):
        idx = self.info["total_episodes"]
        chunk = idx // CHUNK
        self.ep = dict(index=idx, chunk=chunk, task=task, extra=extra or {}, rows=[], procs={}, tmp={}, samples={})
        for k, (h, w) in self.cams.items():
            path = self.root / VIDEO_PATH.format(episode_chunk=chunk, video_key=f"observation.images.{k}",
                                                 episode_index=idx)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part.mp4")
            self.ep["tmp"][k] = (tmp, path)
            self.ep["samples"][k] = []
            self.ep["procs"][k] = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                 "-r", str(self.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "2", "-crf", "20",
                 "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)

    def add_frame(self, images, values, success):
        """images: {cam: HxWx3 uint8}; values: {vector feature: array}; success: task success after this step."""
        ep = self.ep
        i = len(ep["rows"])
        for k, img in images.items():
            assert img.shape[:2] == self.cams[k], (k, img.shape)
            ep["procs"][k].stdin.write(np.ascontiguousarray(img, np.uint8).tobytes())
            if i % 5 == 0:
                ep["samples"][k].append(img[::4, ::4])          # thumbnails for image stats
        row = {k: np.asarray(v, np.float32) for k, v in values.items()}
        row.update({"timestamp": np.float32(i / self.fps), "frame_index": i, "next.reward": np.float32(success),
                    "next.success": bool(success), "next.done": False})
        ep["rows"].append(row)

    def discard(self):
        if not self.ep:
            return
        for k, p in self.ep["procs"].items():
            p.stdin.close()
            p.wait()
            self.ep["tmp"][k][0].unlink(missing_ok=True)
        self.ep = None

    def save(self):
        """Finish the episode: parquet, videos, metadata. Returns the episode index (None if it had no frames)."""
        ep, self.ep = self.ep, None
        for k, p in ep["procs"].items():
            p.stdin.close()
            if p.wait() != 0:
                raise RuntimeError(f"ffmpeg failed for {k}")
        if not ep["rows"]:
            for tmp, _ in ep["tmp"].values():
                tmp.unlink(missing_ok=True)
            return None
        for tmp, final in ep["tmp"].values():
            shutil.move(tmp, final)
        if ep["task"] not in self.tasks:
            self.tasks.append(ep["task"])
        task_index = self.tasks.index(ep["task"])
        rows = ep["rows"]
        rows[-1]["next.done"] = True
        n, idx, start = len(rows), ep["index"], self.info["total_frames"]
        cols = {}
        vec_keys = [k for k, f in self.info["features"].items() if f["dtype"] == "float32" and f["shape"] != [1]]
        for k in vec_keys:
            dim = self.info["features"][k]["shape"][0]
            cols[k] = pa.array([r[k].tolist() for r in rows], type=pa.list_(pa.float32(), dim))
        cols["timestamp"] = pa.array([r["timestamp"] for r in rows], pa.float32())
        cols["frame_index"] = pa.array(np.arange(n), pa.int64())
        cols["episode_index"] = pa.array(np.full(n, idx), pa.int64())
        cols["index"] = pa.array(np.arange(start, start + n), pa.int64())
        cols["task_index"] = pa.array(np.full(n, task_index), pa.int64())
        cols["next.reward"] = pa.array([r["next.reward"] for r in rows], pa.float32())
        cols["next.done"] = pa.array([r["next.done"] for r in rows], pa.bool_())
        cols["next.success"] = pa.array([r["next.success"] for r in rows], pa.bool_())
        path = self.root / DATA_PATH.format(episode_chunk=ep["chunk"], episode_index=idx)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), path)

        stats = {k: _stats([r[k] for r in rows]) for k in vec_keys}
        stats["timestamp"] = _stats([[r["timestamp"]] for r in rows])
        for k, arr in (("frame_index", np.arange(n)), ("episode_index", np.full(n, idx)),
                       ("index", np.arange(start, start + n)), ("task_index", np.full(n, task_index))):
            stats[k] = _stats(arr[:, None])
        for k in ("next.reward", "next.done", "next.success"):
            stats[k] = _stats([[float(r[k])] for r in rows])
        for k, frames in ep["samples"].items():
            stats[f"observation.images.{k}"] = _image_stats(frames)

        with open(self.root / "meta" / "episodes.jsonl", "a") as f:
            f.write(json.dumps({"episode_index": idx, "tasks": [ep["task"]], "length": n, **ep["extra"]}) + "\n")
        with open(self.root / "meta" / "episodes_stats.jsonl", "a") as f:
            f.write(json.dumps({"episode_index": idx, "stats": stats}) + "\n")
        I = self.info
        I["total_episodes"] += 1
        I["total_frames"] += n
        I["total_videos"] += len(self.cams)
        I["total_tasks"] = len(self.tasks)
        I["total_chunks"] = ep["chunk"] + 1
        I["splits"] = {"train": f"0:{I['total_episodes']}"}
        self._write_meta()
        return idx

    def _write_meta(self):
        (self.root / "meta" / "info.json").write_text(json.dumps(self.info, indent=2))
        (self.root / "meta" / "tasks.jsonl").write_text(
            "".join(json.dumps({"task_index": i, "task": t}) + "\n" for i, t in enumerate(self.tasks)))

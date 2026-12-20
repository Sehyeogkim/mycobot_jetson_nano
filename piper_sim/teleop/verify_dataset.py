"""Check a recorded dataset. Two levels:

  1. Structure, without lerobot (needs pyarrow + the ffprobe binary): meta files agree with each other, every
     parquet has the right columns / lengths / contiguous indices / timestamps i/fps, every video has as many
     frames as its episode, at the right size.
  2. If `lerobot` imports (v2.1 reader: lerobot 0.1-0.3, Python >= 3.10 + torch), load it with LeRobotDataset and
     decode frames from the start, middle and end of every episode.

    .venv/bin/python piper_sim/teleop/verify_dataset.py piper_sim/datasets/box_ball          # level 1
    <python with lerobot==0.3.3> piper_sim/teleop/verify_dataset.py piper_sim/datasets/box_ball  # level 1 + 2
"""
import json
import pathlib
import subprocess
import sys

import pyarrow.parquet as pq


def fail(msg):
    print("FAIL:", msg)
    sys.exit(1)


def structure(root):
    info = json.loads((root / "meta" / "info.json").read_text())
    eps = [json.loads(s) for s in (root / "meta" / "episodes.jsonl").read_text().splitlines() if s.strip()]
    stats = [json.loads(s) for s in (root / "meta" / "episodes_stats.jsonl").read_text().splitlines() if s.strip()]
    fps = info["fps"]
    if info["codebase_version"] != "v2.1":
        fail(f"codebase_version {info['codebase_version']}")
    if len(eps) != info["total_episodes"] or len(stats) != len(eps):
        fail("episode counts disagree")
    videos = {k: f for k, f in info["features"].items() if f["dtype"] == "video"}
    cols = [k for k, f in info["features"].items() if f["dtype"] != "video"]
    total = 0
    for e in eps:
        i = e["episode_index"]
        t = pq.read_table(root / info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i))
        if sorted(t.column_names) != sorted(cols):
            fail(f"episode {i} columns {t.column_names}")
        n = t.num_rows
        if n != e["length"]:
            fail(f"episode {i}: {n} rows, episodes.jsonl says {e['length']}")
        d = t.to_pydict()
        if d["frame_index"] != list(range(n)) or d["index"] != list(range(total, total + n)):
            fail(f"episode {i}: frame_index / index not contiguous")
        if max(abs(ts - k / fps) for k, ts in enumerate(d["timestamp"])) > 1e-4:
            fail(f"episode {i}: timestamps are not frame_index / fps")
        if set(d["episode_index"]) != {i} or not d["next.done"][-1] or any(d["next.done"][:-1]):
            fail(f"episode {i}: episode_index / next.done wrong")
        for k, f in info["features"].items():
            if f["dtype"] == "float32" and f["shape"] != [1] and len(d[k][0]) != f["shape"][0]:
                fail(f"episode {i}: {k} has {len(d[k][0])} values, info says {f['shape']}")
        for k, f in videos.items():
            path = root / info["video_path"].format(episode_chunk=i // info["chunks_size"], video_key=k,
                                                    episode_index=i)
            out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                                  "stream=nb_read_frames,width,height,codec_name", "-of", "json", str(path)],
                                 capture_output=True, text=True, check=True)
            s = json.loads(out.stdout)["streams"][0]
            if int(s["nb_read_frames"]) != n or [s["height"], s["width"]] != f["shape"][:2]:
                fail(f"episode {i} {k}: {s} vs {n} frames {f['shape']}")
        if set(stats[i]["stats"]) != set(info["features"]):
            fail(f"episode {i}: stats keys differ from features")
        total += n
    if total != info["total_frames"]:
        fail(f"total_frames {info['total_frames']} != {total}")
    by_src = {}
    for e in eps:
        by_src.setdefault(e.get("source", "?"), []).append(e.get("success"))
    print(f"structure OK: {len(eps)} episodes, {total} frames, {len(videos)} cameras, fps {fps}; "
          + ", ".join(f"{k}: {len(v)} episodes, {sum(bool(x) for x in v)} successful" for k, v in by_src.items()))
    return info, eps


def with_lerobot(root, info, eps):
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        try:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        except ImportError:
            print("lerobot not importable here: skipped the LeRobotDataset load")
            return
    import lerobot
    ds = LeRobotDataset("local/" + root.name, root=root, video_backend="pyav")
    if len(ds) != info["total_frames"] or ds.num_episodes != len(eps):
        fail(f"LeRobotDataset: {len(ds)} frames / {ds.num_episodes} episodes")
    start = 0
    for e in eps:
        for k in (start, start + e["length"] // 2, start + e["length"] - 1):
            item = ds[k]
            for key, f in info["features"].items():
                if f["dtype"] == "video":
                    img = item[key]
                    if tuple(img.shape) != (3, f["shape"][0], f["shape"][1]) or not (0 <= img.min() <= img.max() <= 1):
                        fail(f"{key} frame {k}: shape {tuple(img.shape)}, range {img.min()}..{img.max()}")
            if int(item["episode_index"]) != e["episode_index"]:
                fail(f"frame {k}: episode_index {item['episode_index']}")
        start += e["length"]
    item = ds[0]
    shapes = {k: tuple(v.shape) for k, v in item.items() if hasattr(v, "shape")}
    print(f"LeRobotDataset OK (lerobot {lerobot.__version__}): {len(ds)} frames, {ds.num_episodes} episodes; "
          f"item 0: {shapes}")
    print(f"  meta.stats keys: {sorted(ds.meta.stats)[:4]}...  task: {item['task']!r}")


def main():
    root = pathlib.Path(sys.argv[1]).resolve()
    info, eps = structure(root)
    with_lerobot(root, info, eps)


if __name__ == "__main__":
    main()

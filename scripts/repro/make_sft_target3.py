#!/usr/bin/env python
"""Copy the human demos of one task out of libero10_task0_sft (10 tasks x 3 demos, LeRobot v2.x) into a new dataset.

Episode numbers, the global frame index and task_index are renumbered from 0; the source is not modified.
  python make_sft_target3.py --src <libero10_task0_sft> --dst <libero10_task0_sft_target3> --task "<instruction>"
Needs pandas and pyarrow.
"""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", required=True, type=Path)
ap.add_argument("--dst", required=True, type=Path)
ap.add_argument("--task", required=True)
a = ap.parse_args()
if a.dst.exists():
    sys.exit(f"{a.dst} already exists")


def read_jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


info = json.load(open(a.src / "meta" / "info.json"))
selected = [e for e in read_jsonl(a.src / "meta" / "episodes.jsonl") if e["tasks"] == [a.task]]
if not selected:
    sys.exit(f"no episode with task {a.task!r} in {a.src}")
stats_path = a.src / "meta" / "episodes_stats.jsonl"
stats = {s["episode_index"]: s for s in read_jsonl(stats_path)} if stats_path.exists() else {}
videos = [k for k, v in info["features"].items() if v["dtype"] == "video"]

(a.dst / "meta").mkdir(parents=True)
episodes, new_stats, frames = [], [], 0
for new, episode in enumerate(selected):
    old = episode["episode_index"]
    src_args = dict(episode_chunk=old // info["chunks_size"], episode_index=old)
    dst_args = dict(episode_chunk=new // info["chunks_size"], episode_index=new)
    table = pq.read_table(a.src / info["data_path"].format(**src_args))
    n = table.num_rows
    for column, values in (("episode_index", [new] * n), ("index", range(frames, frames + n)), ("task_index", [0] * n)):
        i = table.schema.get_field_index(column)
        table = table.set_column(i, table.schema.field(i), pa.array(values, type=table.schema.field(i).type))
    out = a.dst / info["data_path"].format(**dst_args)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    for key in videos:
        v = a.dst / info["video_path"].format(video_key=key, **dst_args)
        v.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.src / info["video_path"].format(video_key=key, **src_args), v)
    episodes.append({**episode, "episode_index": new})
    if old in stats:
        s = json.loads(json.dumps(stats[old]))
        s["episode_index"] = new
        for column, lo, hi in (("episode_index", new, new), ("index", frames, frames + n - 1), ("task_index", 0, 0)):
            if column in s["stats"]:
                mean = (lo + hi) / 2
                std = math.sqrt((n * n - 1) / 12) if hi > lo else 0.0
                s["stats"][column].update(min=[lo], max=[hi], mean=[mean], std=[std])
        new_stats.append(s)
    frames += n

write_jsonl(a.dst / "meta" / "episodes.jsonl", episodes)
write_jsonl(a.dst / "meta" / "tasks.jsonl", [{"task_index": 0, "task": a.task}])
if new_stats:
    write_jsonl(a.dst / "meta" / "episodes_stats.jsonl", new_stats)
if (a.src / "meta" / "stats.json").exists():
    shutil.copyfile(a.src / "meta" / "stats.json", a.dst / "meta" / "stats.json")
info.update(total_episodes=len(episodes), total_frames=frames, total_tasks=1,
            total_videos=len(episodes) * len(videos), total_chunks=math.ceil(len(episodes) / info["chunks_size"]),
            splits={"train": f"0:{len(episodes)}"})
json.dump(info, open(a.dst / "meta" / "info.json", "w"), indent=4)
print(f"{len(episodes)} episodes, {frames} frames -> {a.dst}")

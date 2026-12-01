#!/usr/bin/env python
"""RL Token Stage 1: cache the image-token hidden states (128 x 960) of the frozen SmolVLA.

One script for what scripts/rlt/stage1/extract_{all,rest,eval,eval_rest,demo,demo_rest}.py did with fixed paths.
Output (resumable, one .done marker per file), as read by scripts/rlt/stage1/train_stage1.py:
  <out>/feats/<tag>.npy             frames t = 40..100 (every 2nd), around the first grasp
  <out>/feats_rest/<tag>.npy        all other frames (every 6th)
  <out>/feats_demo/sft_target3.npy       demo, t = 40..100 (every frame)
  <out>/feats_demo_rest/sft_target3.npy  demo, all other frames (every 6th)
Validation sets must have a tag starting with "eval_". Disk: about 250 KB per frame (about 100 GB in total).
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av, numpy as np, pandas as pd, torch

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rlinf", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--vlm", required=True)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--train", required=True, type=Path, help="LeRobot v2.1 rollout dataset")
ap.add_argument("--eval", required=True, type=Path, help="held-out rollout dataset")
ap.add_argument("--demo", required=True, type=Path, help="Task 0 human demos")
ap.add_argument("--task", required=True)
a = ap.parse_args()
sys.path.insert(0, a.rlinf)
from omegaconf import OmegaConf
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
from rlinf.models.embodiment.pi0_fast.lerobot_io import build_lerobot_batch_from_env_obs
from rlinf.models.embodiment.smolvla import get_model

NIMG = 128
cfg = OmegaConf.create(dict(model_path=a.model, num_action_chunks=10, action_dim=7, smolvla=dict(
    vlm_model_name=a.vlm, noise_seed=0, chunk_size=50, advantage_prompt=False,
    rename_map={"observation.images.image": "observation.images.camera1",
                "observation.images.image2": "observation.images.camera2"})))
m = get_model(cfg).cuda().eval()
pol, mod = m.policy, m.policy.model


def decode(path):
    with av.open(str(path)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def load(d, ep):
    chunk = f"chunk-{ep // 1000:03d}"
    name = f"episode_{ep:06d}"
    table = pd.read_parquet(d / "data" / chunk / f"{name}.parquet")
    return (decode(d / "videos" / chunk / "image" / f"{name}.mp4"),
            decode(d / "videos" / chunk / "wrist_image" / f"{name}.mp4"), table)


def features(img, wrist, state, ts):
    out = []
    for k in range(0, len(ts), 32):
        t = ts[k:k + 32]
        obs = dict(main_images=torch.from_numpy(img[t]), wrist_images=torch.from_numpy(wrist[t]),
                   states=torch.from_numpy(state[t].astype(np.float32)), task_descriptions=[a.task] * len(t))
        with torch.no_grad():
            b = m._prepare_lerobot_batch(build_lerobot_batch_from_env_obs(obs, image_size=m.image_size))
            imgs, im = pol.prepare_images(b)
            st = pol.prepare_state(b)
            embs, pad, att = mod.embed_prefix(imgs, im, b["observation.language.tokens"],
                                              b["observation.language.attention_mask"], state=st)
            hidden, _ = mod.vlm_with_expert.forward(
                attention_mask=make_att_2d_masks(pad, att), position_ids=torch.cumsum(pad, 1) - 1,
                past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
            z = hidden[0][:, :NIMG].float()
        assert torch.isfinite(z).all() and z.abs().max() < 6e4
        out.append(z.half().cpu().numpy())
    return np.concatenate(out)


def window(step):
    return lambda n: [t for t in range(40, 101, step) if t < n]


def rest(n):
    return [t for t in range(0, n, 6) if t < 40 or t > 100]


def extract(dataset, tag, subdir, select):
    out = a.out / subdir
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{tag}.done").exists():
        print("skip (done):", subdir, tag, flush=True)
        return
    lengths = [json.loads(l)["length"] for l in open(dataset / "meta" / "episodes.jsonl")]
    offsets = np.concatenate([[0], np.cumsum([len(select(n)) for n in lengths])])
    x = np.lib.format.open_memmap(out / f"{tag}.npy", mode="w+", dtype=np.float16,
                                  shape=(int(offsets[-1]), NIMG, 960))
    meta = []
    with ThreadPoolExecutor(4) as pool:
        futures = {}
        for e, n in enumerate(lengths):
            for j in range(e, min(e + 8, len(lengths))):   # decode a few episodes ahead
                futures.setdefault(j, pool.submit(load, dataset, j))
            img, wrist, d = futures.pop(e).result()
            state, action = np.stack(d.state.values), np.stack(d.actions.values)
            ts = select(n)
            if ts:
                x[offsets[e]:offsets[e + 1]] = features(img, wrist, state, ts)
            success = bool(d.is_success.any()) if "is_success" in d else True
            for t in ts:
                meta.append((e, t, success, *state[t].tolist(), float(state[t, 6] - state[t, 7]), float(action[t, 6])))
            if e % 50 == 0:
                print(subdir, tag, e, len(lengths), flush=True)
    x.flush()
    del x
    columns = ["ep", "t", "succ"] + [f"s{i}" for i in range(8)] + ["gap", "cmd"]
    pd.DataFrame(meta, columns=columns).to_parquet(out / f"{tag}_meta.parquet")
    (out / f"{tag}.done").write_text("ok")


for dataset, tag in ((a.train, "train"), (a.eval, "eval_m0")):
    extract(dataset, tag, "feats", window(2))
    extract(dataset, tag, "feats_rest", rest)
extract(a.demo, "sft_target3", "feats_demo", window(1))
extract(a.demo, "sft_target3", "feats_demo_rest", rest)

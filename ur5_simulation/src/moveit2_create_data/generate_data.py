#!/usr/bin/env python3
"""
Generate synthetic or MoveIt2-planned trajectories and save them in LeRobot dataset format.

This script supports a dry-run mode (no ROS/MoveIt2 required) which generates
parquet chunks and mp4 videos under a lerobot-style dataset layout so you can
test the rest of the pipeline locally. In a ROS2/MoveIt2 environment you can
implement or extend the `plan_with_moveit` placeholder to request real
trajectories from MoveIt2.

Output layout (default under $HOME/training_data/lerobot/<name>):
  data/chunk-000/*.parquet
  videos/chunk-000/observation.image/*.mp4
  episodes.jsonl

Run:
  python generate_data.py --mode dryrun --episodes 5 --frames-per-episode 120

Requirements for dry-run: numpy, pandas, pyarrow, opencv-python, pillow

"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile
from typing import List, Dict, Any

import numpy as np
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except Exception:
    pd = None
    PANDAS_AVAILABLE = False

try:
    import cv2
except Exception:
    cv2 = None


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def synthesize_episode(episode_index: int, frames: int, joint_dim: int = 6) -> Dict[str, List[Any]]:
    """Create synthetic episode data arrays.

    Returns a dict whose keys match the expected LeRobot dataset columns.
    """
    t = np.linspace(0.0, 1.0, frames)

    # observation.state: joint positions (6 floats)
    angles = np.stack(
        [0.5 * np.sin(2 * math.pi * (0.5 + 0.1 * i) * t) + 0.1 * i for i in range(joint_dim)],
        axis=1,
    )

    # action: simple delta angles (frame-to-frame)
    action = np.vstack([np.zeros((1, joint_dim)), np.diff(angles, axis=0)])

    # timestamps
    timestamps = (t * 5.0).astype(np.float32)  # 5 seconds episodes

    # rewards: negative distance to an imaginary target in joint space
    target = np.zeros((joint_dim,))
    dist = np.linalg.norm(angles - target[None, :], axis=1)
    rewards = -dist

    # done, success flags
    done = np.zeros((frames,), dtype=bool)
    done[-1] = True
    success = np.zeros((frames,), dtype=bool)
    # example: success if final dist small
    success[-1] = float(dist[-1]) < 0.5

    # frame_index and global index (index will be filled by caller)
    frame_index = np.arange(frames, dtype=np.int64)

    # observation.image: we will encode video separately; in the parquet we store a VideoFrame-like dict
    # LeRobot expects VideoFrame = {'path': path to mp4, 'timestamp': timestamp}

    return {
        "observation.state": [row.astype(np.float32).tolist() for row in angles],
        "action": [row.astype(np.float32).tolist() for row in action],
        "timestamp": timestamps.astype(np.float32).tolist(),
        "next.reward": rewards.astype(np.float32).tolist(),
        "next.done": done.tolist(),
        "next.success": success.tolist(),
        "frame_index": frame_index.tolist(),
        "task_index": [0] * frames,
    }


def write_episode_parquet(
    ep_dict: Dict[str, List[Any]],
    episode_index: int,
    global_start_index: int,
    out_path: Path,
    video_relpath: str | None = None,
):
    """Write a single parquet chunk file for an episode.

    The caller is responsible for passing values shaped per-frame.
    """
    rows = len(ep_dict["frame_index"])

    df = pd.DataFrame()
    # copy columns
    for k, v in ep_dict.items():
        df[k] = v

    df["episode_index"] = episode_index
    df["index"] = np.arange(global_start_index, global_start_index + rows, dtype=np.int64)

    # observation.image recorded as VideoFrame (path,timestamp) -- store path to mp4, timestamp is same as timestamp
    if video_relpath is not None:
        df["observation.image"] = [
            {"path": str(video_relpath), "timestamp": float(ts)} for ts in ep_dict["timestamp"]
        ]

    # file name
    fname = f"chunk-{episode_index:06d}.parquet"
    out = out_path / fname
    if not PANDAS_AVAILABLE:
        # fallback: write JSON lines per frame for environments missing pandas/pyarrow
        import json

        tmp = out.with_suffix(".jsonl")
        with open(tmp, "w") as f:
            for i in range(rows):
                row = {k: df.iloc[i][k] for k in df.columns}
                f.write(json.dumps(row) + "\n")
        return tmp
    else:
        df.to_parquet(out)
        return out
    return out


def make_video_from_frames(imgs: List[np.ndarray], path: Path, fps: int = 20) -> None:
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required to write videos. Install opencv-python.")

    h, w = imgs[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    for img in imgs:
        # ensure uint8 and BGR
        frame = img
        if frame.dtype != np.uint8:
            frame = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)
        if frame.shape[2] == 3:
            # assume RGB -> convert to BGR
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        vw.write(frame)
    vw.release()


def synthesize_frames_as_images(frames: int, width: int = 320, height: int = 240) -> List[np.ndarray]:
    imgs = []
    for i in range(frames):
        # simple gradient + frame number
        base = np.zeros((height, width, 3), dtype=np.uint8)
        color = int(255 * (i / max(1, frames - 1)))
        base[:, :, 0] = color
        base[:, :, 1] = 255 - color
        base[:, :, 2] = (color // 2)
        imgs.append(base)
    return imgs


def generate_dryrun_dataset(
    out_root: Path, num_episodes: int = 10, frames_per_episode: int = 120, name: str = "my_pusht"
):
    dataset_root = out_root / name
    data_dir = dataset_root / "data" / "chunk-000"
    videos_dir = dataset_root / "videos" / "chunk-000" / "observation.image"
    ensure_dir(data_dir)
    ensure_dir(videos_dir)

    episodes = []
    global_index = 0
    for ep in range(num_episodes):
        ep_dict = synthesize_episode(ep, frames_per_episode)
        # create a small mp4 for this episode
        mp4name = f"episode-{ep:06d}.mp4"
        mp4path = videos_dir / mp4name
        imgs = synthesize_frames_as_images(frames_per_episode)
        if cv2 is None:
            # fallback: write PNGs and skip mp4 when cv2 not available
            img_dir = videos_dir / f"episode-{ep:06d}-frames"
            ensure_dir(img_dir)
            for i, im in enumerate(imgs):
                import PIL.Image as PILImage

                PILImage.fromarray(im).save(img_dir / f"img{i:06d}.png")
            video_relpath = str(img_dir)
        else:
            make_video_from_frames(imgs, mp4path)
            video_relpath = str(mp4path)

        out_parquet = write_episode_parquet(ep_dict, ep, global_index, data_dir, video_relpath=video_relpath)
        episodes.append({"episode_index": int(ep), "tasks": ["Push the T-shaped block onto the T-shaped target."], "length": len(ep_dict["frame_index"])})
        global_index += len(ep_dict["frame_index"])
        print(f"Wrote {out_parquet} and video {video_relpath}")

    # write episodes.jsonl
    episodes_jsonl = dataset_root / "episodes.jsonl"
    with open(episodes_jsonl, "w") as f:
        for e in episodes:
            f.write(json.dumps(e) + "\n")

    print(f"Dataset written to {dataset_root}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["dryrun", "ros"], default="dryrun", help="dryrun: synth dataset without ROS; ros: use MoveIt2 (placeholder)")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--frames-per-episode", type=int, default=120)
    p.add_argument("--out-root", type=str, default=str(Path.home() / "training_data" / "lerobot"))
    p.add_argument("--name", type=str, default="my_pusht")
    return p.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.out_root)
    if args.mode == "dryrun":
        generate_dryrun_dataset(out_root, args.episodes, args.frames_per_episode, name=args.name)
    else:
        # TODO: implement MoveIt2 planning integration. Provide a best-effort placeholder.
        print(
            """
ROS/MoveIt2 mode selected. This placeholder currently falls back to dryrun.

To integrate MoveIt2: implement `plan_with_moveit` to query MoveIt2 for joint trajectories,
then write them using the same writer functions in this module.
"""
        )
        generate_dryrun_dataset(out_root, args.episodes, args.frames_per_episode, name=args.name)


if __name__ == "__main__":
    main()

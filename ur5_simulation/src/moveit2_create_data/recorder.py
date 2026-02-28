#!/usr/bin/env python3
"""
ROS2 recorder: subscribe image + joint_states, write LeRobot-format episode (mp4 + parquet/jsonl).
Depends on rclpy, sensor_msgs, cv_bridge, numpy, pandas, opencv-python.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from cv_bridge import CvBridge
import numpy as np

# reuse helpers from generate_data.py in same folder
import generate_data as gd


class RecorderNode(Node):
    def __init__(self, image_topic: str, joint_topic: str = "/joint_states"):
        super().__init__("lerobot_recorder")
        self.image_topic = image_topic
        self.joint_topic = joint_topic
        self.bridge = CvBridge()
        self.latest_image = None
        self.latest_image_time = 0.0
        self.latest_joints: Optional[JointState] = None
        self.create_subscription(Image, self.image_topic, self._image_cb, 10)
        self.create_subscription(JointState, self.joint_topic, self._joint_cb, 10)

    def _image_cb(self, msg: Image):
        self.latest_image = msg
        # prefer header stamp if populated
        try:
            sec = msg.header.stamp.sec
            nsec = msg.header.stamp.nanosec
            self.latest_image_time = float(sec + nsec * 1e-9)
        except Exception:
            self.latest_image_time = time.time()

    def _joint_cb(self, msg: JointState):
        self.latest_joints = msg

    def sample_loop(self, frames: int, fps: float):
        imgs = []
        joint_states = []
        timestamps = []
        dt = 1.0 / max(1.0, float(fps))
        count = 0
        while count < frames:
            rclpy.spin_once(self, timeout_sec=dt)
            if self.latest_image is not None:
                try:
                    cv_img = self.bridge.imgmsg_to_cv2(self.latest_image, desired_encoding="rgb8")
                except Exception:
                    cv_img = self.bridge.imgmsg_to_cv2(self.latest_image, desired_encoding="bgr8")
                    import cv2 as _cv

                    cv_img = _cv.cvtColor(cv_img, _cv.COLOR_BGR2RGB)
                imgs.append(np.asarray(cv_img))
                timestamps.append(float(self.latest_image_time))
            else:
                imgs.append(np.zeros((240, 320, 3), dtype=np.uint8))
                timestamps.append(time.time())

            if self.latest_joints is not None and len(self.latest_joints.position) > 0:
                joint_states.append(list(self.latest_joints.position))
            else:
                joint_states.append([0.0] * 6)
            count += 1
        return {"imgs": imgs, "joints": joint_states, "timestamps": timestamps}


def build_episode_dict_from_recording(joints: List[List[float]], timestamps: List[float]) -> dict:
    joint_arr = np.array(joints, dtype=np.float32)
    frames = len(joints)
    action = np.vstack([np.zeros((1, joint_arr.shape[1])), np.diff(joint_arr, axis=0)])
    target = np.zeros((joint_arr.shape[1],), dtype=np.float32)
    dist = np.linalg.norm(joint_arr - target[None, :], axis=1)
    rewards = -dist
    done = [False] * frames
    done[-1] = True
    success = [False] * frames
    success[-1] = float(dist[-1]) < 0.5
    frame_index = list(range(frames))
    return {
        "observation.state": [row.tolist() for row in joint_arr],
        "action": [row.tolist() for row in action],
        "timestamp": [float(t) for t in timestamps],
        "next.reward": [float(r) for r in rewards],
        "next.done": done,
        "next.success": success,
        "frame_index": frame_index,
        "task_index": [0] * frames,
    }


def compute_global_start(ds_root: Path) -> int:
    eps = ds_root / "episodes.jsonl"
    if not eps.exists():
        return 0
    total = 0
    with open(eps, "r") as f:
        for line in f:
            try:
                e = json.loads(line)
                total += int(e.get("length", 0))
            except Exception:
                continue
    return total


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--topic", required=True)
    p.add_argument("--joint-topic", default="/joint_states")
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--out-root", type=str, default=str(Path.home() / "training_data" / "lerobot"))
    p.add_argument("--name", type=str, default="isaac_run")
    p.add_argument("--episode", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = RecorderNode(args.topic, args.joint_topic)
    try:
        rec = node.sample_loop(args.frames, args.fps)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    out_root = Path(args.out_root)
    ds_root = out_root / args.name
    data_dir = ds_root / "data" / "chunk-000"
    videos_dir = ds_root / "videos" / "chunk-000" / "observation.image"
    gd.ensure_dir(data_dir)
    gd.ensure_dir(videos_dir)

    mp4name = f"episode-{args.episode:06d}.mp4"
    mp4path = videos_dir / mp4name
    gd.make_video_from_frames(rec["imgs"], mp4path, fps=int(args.fps))
    video_relpath = str(mp4path)

    ep_dict = build_episode_dict_from_recording(rec["joints"], rec["timestamps"])
    global_start = compute_global_start(ds_root)
    out_parquet = gd.write_episode_parquet(ep_dict, args.episode, global_start, data_dir, video_relpath=video_relpath)

    episodes_jsonl = ds_root / "episodes.jsonl"
    ep_entry = {"episode_index": int(args.episode), "tasks": ["Push the T-shaped block onto the T-shaped target."], "length": len(ep_dict["frame_index"])}
    with open(episodes_jsonl, "a") as f:
        f.write(json.dumps(ep_entry) + "\n")
    print(f"Saved {out_parquet} and video {video_relpath}")


if __name__ == "__main__":
    main()
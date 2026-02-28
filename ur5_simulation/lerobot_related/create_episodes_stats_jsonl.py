import pandas as pd
import os
from os import listdir
from os.path import isfile, join
import json
import numpy as np
from pathlib import Path
from PIL import Image as PILImage
import cv2


def estimate_num_samples(dataset_len: int, min_num_samples: int = 100, max_num_samples: int = 10_000, power: float = 0.75) -> int:
    if dataset_len < min_num_samples:
        min_num_samples = dataset_len
    return max(min_num_samples, min(int(dataset_len**power), max_num_samples))


def sample_indices(data_len: int) -> list[int]:
    num_samples = estimate_num_samples(data_len)
    return np.round(np.linspace(0, data_len - 1, num_samples)).astype(int).tolist()


def auto_downsample_height_width(img: np.ndarray, target_size: int = 150, max_size_threshold: int = 300):
    _, height, width = img.shape
    if max(width, height) < max_size_threshold:
        return img
    downsample_factor = int(width / target_size) if width > height else int(height / target_size)
    return img[:, ::downsample_factor, ::downsample_factor]


def get_feature_stats(array: np.ndarray, axis: tuple, keepdims: bool) -> dict:
    return {
        "min": np.min(array, axis=axis, keepdims=keepdims).tolist(),
        "max": np.max(array, axis=axis, keepdims=keepdims).tolist(),
        "mean": np.mean(array, axis=axis, keepdims=keepdims).tolist(),
        "std": np.std(array, axis=axis, keepdims=keepdims).tolist(),
        "count": np.array([len(array)]).tolist(),
    }


def get_feature_stats_img(array: np.ndarray, axis: tuple, keepdims: bool) -> dict:
    return {
        "min": np.min(array, axis=axis, keepdims=keepdims),
        "max": np.max(array, axis=axis, keepdims=keepdims),
        "mean": np.mean(array, axis=axis, keepdims=keepdims),
        "std": np.std(array, axis=axis, keepdims=keepdims),
        "count": np.array([len(array)]),
    }


def main():
    script_dir = os.path.dirname(os.path.realpath(__file__))
    default_data_dir = os.path.join(script_dir, '..', 'src', 'data_collection', 'scripts', 'collected_data')
    data_root = os.environ.get('TRAINING_DATA_DIR', default_data_dir)

    data_dir = os.path.join(data_root, 'data')
    videos_root = os.path.join(data_root, 'videos')

    if not os.path.isdir(data_dir):
        print(f"Data directory not found: {data_dir}")
        return 2

    import glob
    parquet_files = sorted(glob.glob(os.path.join(data_dir, '*', '*.parquet')))

    if not parquet_files:
        print(f"No parquet files found under {data_dir}")
        return 0

    jsonl_data = []

    for full in parquet_files:
        try:
            df = pd.read_parquet(full)
        except Exception as e:
            print(f"Skipping {full}: failed to read parquet: {e}")
            continue
        if df.empty:
            print(f"Skipping {full}: empty dataframe")
            continue

        episode_dic = {'episode_index': int(df['episode_index'].iloc[0]), 'stats': {}}
        chunk_name = os.path.basename(os.path.dirname(full))
        base = os.path.splitext(os.path.basename(full))[0]

        this_videos_root = os.path.join(videos_root, chunk_name)
        if os.path.isdir(this_videos_root):
            for sub in sorted(listdir(this_videos_root)):
                subdir = os.path.join(this_videos_root, sub)
                if not os.path.isdir(subdir):
                    continue
                candidate = os.path.join(subdir, base + '.mp4')
                if not os.path.isfile(candidate):
                    continue

                cap = cv2.VideoCapture(candidate)
                if not cap.isOpened():
                    print(f"Failed to open video {candidate}")
                    cap.release()
                    continue

                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if frame_count <= 0:
                    cnt = 0
                    while True:
                        ret, _ = cap.read()
                        if not ret:
                            break
                        cnt += 1
                    frame_count = cnt
                    cap.release()
                    cap = cv2.VideoCapture(candidate)

                if frame_count == 0:
                    print(f"Video {candidate} has zero frames, skipping")
                    cap.release()
                    continue

                sampled = sample_indices(frame_count)
                sampled_set = set(sampled)

                collected = []
                idx = 0
                got_any = 0
                while True:
                    ret, frm = cap.read()
                    if not ret:
                        break
                    if idx in sampled_set:
                        rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                        arr = np.array(rgb, dtype=np.uint8)
                        arr = np.transpose(arr, (2, 0, 1))
                        arr = auto_downsample_height_width(arr)
                        collected.append(arr)
                        got_any += 1
                        if got_any >= len(sampled):
                            break
                    idx += 1

                cap.release()

                if len(collected) == 0:
                    print(f"No sampled frames extracted from {candidate}")
                    continue

                ep_ft_array = np.stack(collected, axis=0)
                temp_video_stats = get_feature_stats_img(ep_ft_array, axis=(0, 2, 3), keepdims=True)
                video_stats = {k: v if k == 'count' else np.squeeze(v / 255.0, axis=0) for k, v in temp_video_stats.items()}
                video_stats = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in video_stats.items()}

                episode_dic['stats'][sub] = video_stats
        else:
            print(f"Videos root not found: {videos_root} (skipping video stats)")

        try:
            observation_state_list = [row.tolist() for row in df['observation.state']]
            episode_dic['stats']['observation.state'] = get_feature_stats(observation_state_list, axis=0, keepdims=0)
        except Exception as e:
            print(f"Failed to process observation.state: {e}")

        try:
            action_list = [row.tolist() for row in df['action']]
            episode_dic['stats']['action'] = get_feature_stats(action_list, axis=0, keepdims=0)
        except Exception as e:
            print(f"Failed to process action: {e}")

        numeric_cols = ['episode_index', 'frame_index', 'timestamp', 'next.reward', 'next.done', 'next.success', 'index', 'task_index']
        for col in numeric_cols:
            if col in df:
                try:
                    episode_dic['stats'][col] = get_feature_stats(df[col].to_numpy(), axis=0, keepdims=1)
                except Exception as e:
                    print(f"Failed to compute stats for {col}: {e}")

        jsonl_data.append(episode_dic)

    out_path = os.path.join(script_dir, 'episodes_stats.jsonl')
    with open(out_path, 'w') as f:
        for l in jsonl_data:
            f.write(json.dumps(l) + "\n")

    print(f"Wrote stats for {len(jsonl_data)} episodes to {out_path}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

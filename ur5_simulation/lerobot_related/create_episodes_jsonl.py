import pandas as pd
import os
from os import listdir
from os.path import isfile, join
import json


def main():
    # Default: script-relative collected_data produced by the recorder
    script_dir = os.path.dirname(os.path.realpath(__file__))
    default_data_dir = os.path.join(script_dir, '..', 'src', 'data_collection', 'scripts', 'collected_data')

    # Allow an override via TRAINING_DATA_DIR env var for flexibility
    data_root = os.environ.get('TRAINING_DATA_DIR', default_data_dir)

    # The recorder writes into data/<chunk>/episode_XXXXXX.parquet
    data_dir = os.path.join(data_root, 'data')

    if not os.path.isdir(data_dir):
        print(f"Data directory not found: {data_dir}")
        print("Set TRAINING_DATA_DIR env var to point to your collected_data directory, or run the recorder first.")
        return 2

    # find all parquet files under data/*
    import glob
    pattern = os.path.join(data_dir, '*', '*.parquet')
    parquet_files = sorted(glob.glob(pattern))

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
        episode_dic = {
            'episode_index': int(df['episode_index'].iloc[0]),
            'tasks': ["Push the T-shaped block onto the T-shaped target."],
            'length': int(len(df)),
            'source_file': full,
        }
        jsonl_data.append(episode_dic)

    # sort by episode_index so entries are deterministic
    jsonl_data.sort(key=lambda x: x['episode_index'])

    out_path = os.path.join(script_dir, 'episodes.jsonl')
    with open(out_path, 'w') as f:
        for l in jsonl_data:
            f.write(json.dumps(l) + "\n")

    print(f"Wrote {len(jsonl_data)} episode entries to {out_path}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
    
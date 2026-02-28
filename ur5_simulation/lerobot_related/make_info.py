#!/usr/bin/env python3
import json, os, datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent
episodes_j = ROOT / 'episodes.jsonl'
stats_j = ROOT / 'episodes_stats.jsonl'
out = ROOT / 'info.json'

episodes = []
if episodes_j.exists():
    with open(episodes_j) as f:
        for line in f:
            episodes.append(json.loads(line))

stats = {}
if stats_j.exists():
    with open(stats_j) as f:
        for line in f:
            o = json.loads(line)
            stats[o['episode_index']] = o

num_episodes = len(episodes)
total_frames = sum(e.get('length', 0) for e in episodes)
lengths = [e.get('length',0) for e in episodes] or [0]

# small aggregation example for numeric column next.reward (if exists)
rewards = []
for i,e in enumerate(episodes):
    si = stats.get(e['episode_index'])
    if si:
        nr = si['stats'].get('next.reward')
        if nr and 'mean' in nr:
            rewards.append(nr['mean'][0] if isinstance(nr['mean'], list) else nr['mean'])
info = {
    "name": ROOT.name + "_dataset",
    "version": "1.0",
    "description": "",
    "created_at": datetime.datetime.utcnow().isoformat() + 'Z',
    "generator": "make_info.py",
    "num_episodes": num_episodes,
    "total_frames": total_frames,
    "episode_stats": {
        "mean_length": mean(lengths) if lengths else 0,
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0
    },
    "chunks": [],
    "stats_summary": {}
}

# chunks discovery (simple): search data/* folders
data_root = ROOT.parent / 'src' / 'data_collection' / 'scripts' / 'collected_data' / 'data'
if data_root.exists():
    for ch in sorted(data_root.glob('*')):
        if ch.is_dir():
            # compute a path relative to the repo root (ROOT) in a robust way
            try:
                relpath = str(ch.relative_to(ROOT))
            except Exception:
                # fallback to os.path.relpath to handle different absolute roots
                relpath = os.path.relpath(str(ch), start=str(ROOT))
            info['chunks'].append({"name": ch.name, "path": relpath, "episodes": len(list(ch.glob('*.parquet')))})

# example global reward mean
if rewards:
    info['stats_summary']['next.reward'] = {"mean": sum(rewards)/len(rewards)}

with open(out, 'w') as f:
    json.dump(info, f, indent=2, ensure_ascii=False)

print('Wrote', out)
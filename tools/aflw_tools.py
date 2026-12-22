"""
AFLW2000 checks. Read-only: never modifies the dataset.

    python -m tools.aflw_tools pairs
    python -m tools.aflw_tools keys --limit 5
    python -m tools.aflw_tools keys --all
    python -m tools.aflw_tools visualize --count 24
    python -m tools.aflw_tools stats
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from scipy.io import loadmat

import config
from src.preprocessing.annotation_parser import find_aflw_pairs
from src.preprocessing.visualize_aflw import visualize


def cmd_pairs(args) -> None:
    pairs, missing = find_aflw_pairs(config.AFLW_ROOT)
    print(f"Matched pairs: {len(pairs)}")
    for name, items in missing.items():
        print(f"{name}: {len(items)} {items[:10]}")


def cmd_keys(args) -> None:
    pairs, _ = find_aflw_pairs(config.AFLW_ROOT)
    if not args.all:
        for _, mat in pairs[: args.limit]:
            data = loadmat(str(mat))
            print(mat.name, {k: v.shape for k, v in data.items() if not k.startswith("__")})
        return
    seen: Counter = Counter()
    for _, mat in pairs:
        try:
            data = loadmat(str(mat))
        except Exception as exc:
            seen[(mat.name, f"unreadable: {exc}")] += 1
            continue
        for k, v in data.items():
            if not k.startswith("__"):
                seen[(k, str(v.shape))] += 1
    print(f"Key/shape counts over {len(pairs)} files:")
    for (key, shape), n in sorted(seen.items()):
        print(f"  {key:<16} {shape:<12} {n}")


def cmd_visualize(args) -> None:
    visualize(samples=args.count)


def cmd_stats(args) -> None:
    found = False
    for path in (config.AFLW_STATS_JSON, config.COMBINED_STATS_JSON):
        if path.is_file():
            found = True
            print(f"===== {path} =====")
            print(json.dumps(json.loads(path.read_text()), indent=2))
    if not found:
        print("No statistics yet. Run: python main.py prepare --dataset aflw2000")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pairs").set_defaults(func=cmd_pairs)
    k = sub.add_parser("keys")
    k.add_argument("--limit", type=int, default=5)
    k.add_argument("--all", action="store_true")
    k.set_defaults(func=cmd_keys)
    v = sub.add_parser("visualize")
    v.add_argument("--count", type=int, default=24)
    v.set_defaults(func=cmd_visualize)
    sub.add_parser("stats").set_defaults(func=cmd_stats)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

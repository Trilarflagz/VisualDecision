"""Join original source questions with their native images and annotations."""

import argparse
import json
from pathlib import Path

from visualdecision.sources import SOURCES, source_items


def main():
    """Write one JSONL source file for the version builder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=SOURCES)
    parser.add_argument("--root", type=Path, required=True, help="unpacked downloads for this source and split")
    parser.add_argument("--out", type=Path, required=True, help="output JSONL, e.g. sources/plotqa.jsonl")
    parser.add_argument("--versions", type=Path, help="limit joins to native items in the recipe JSONL")
    args = parser.parse_args()
    wanted = None
    if args.versions:
        with args.versions.open() as handle:
            wanted = {row["native_case_id"].split("::", 2)[2] for row in map(json.loads, handle)
                      if row["variant_axis"] == "base" and row["source"] == args.source}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for item in source_items(args.source, args.root, wanted):
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

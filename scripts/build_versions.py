"""Build images and closed-choice rows in the order of a JSONL recipe table.

Every recipe has variant_id, base_variant_id, parent_variant_id (null on base),
variant_axis and operation. Keep parameters, strength and transform_family for
the relevant operations and paired_control_variant_id / renderer_control_variant_id
for matched controls. Bases also have source, the package case_id,
native_case_id and native_case_group.
The suffix of native_case_id after source::split:: is the official source_id.
Use each row's own package base_variant_id when a question has several bases.

For authored choices put options (verbatim strings) and gold_text on the base.
Native choices and accepted answers come from the source. Use display_order
(canonical IDs) to specify a version's display sequence explicitly, or use
parameters.permutation for choice_reorder. Language rows supply question.
Noise requires generation_seed and recipe_id. JPEG requires rule_id. Crop expands
the source annotations by parameters.margin.

Read prepared SOURCE.jsonl files from --sources. Write versions.jsonl to --out
with dataset, images (one relative path), question, choices, reference_answers, gold_choice_id
and the grouping, operation and pairing fields. Image files retain their encoding.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from visualdecision.build import build_version


def build_versions(versions, sources, out):
    """Build each recipe from its native image and write its image and version record."""
    with versions.open(encoding="utf-8") as stream:
        recipes = [json.loads(line) for line in stream]
    bases = {r["variant_id"]: r for r in recipes if r["variant_axis"] == "base"}
    wanted = defaultdict(set)
    for base in bases.values():
        wanted[base["source"]].add(base["native_case_id"].split("::", 2)[2])
    items = {}
    for source, ids in wanted.items():
        with (sources / f"{source}.jsonl").open(encoding="utf-8") as stream:
            for item in map(json.loads, stream):
                if item["source_id"] in ids:
                    items[source, item["source_id"]] = item

    (out / "images").mkdir(parents=True, exist_ok=True)
    with (out / "versions.jsonl").open("w", encoding="utf-8") as records:
        for recipe in recipes:
            base = bases[recipe["base_variant_id"]]
            item = items[base["source"], base["native_case_id"].split("::", 2)[2]]
            inherited = {k: base[k] for k in ("source", "case_id", "native_case_id", "native_case_group",
                                               "options", "gold_text") if k in base}
            data, row = build_version(item, inherited | recipe)
            (out / row["images"][0]["path"]).write_bytes(data)
            records.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    """Rebuild the recipe table using prepared source indexes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--versions", type=Path, required=True, metavar="RECIPES_FILE")
    parser.add_argument("--sources", type=Path, required=True, metavar="DIR")
    parser.add_argument("--out", type=Path, required=True, metavar="DIR")
    args = parser.parse_args()
    build_versions(args.versions, args.sources, args.out)


if __name__ == "__main__":
    main()

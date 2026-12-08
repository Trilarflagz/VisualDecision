"""Bind authored distractors and native options to stable closed-choice IDs."""

import hashlib
import json


def _hash(parts):
    text = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bind_choices(base, recipe):
    """Return displayed options and accepted canonical IDs for a version."""
    group = recipe["native_case_group"]
    if base["choices"]:
        ids = {c["choice_id"]: "cc-" + _hash([group, "native", c["choice_id"]]) for c in base["choices"]}
        options = [(ids[c["choice_id"]], c["text"]) for c in base["choices"]]
        gold = ids[base["reference_answers"][0]]
    else:
        options = [("cc-" + _hash([group, "constructed", text]), text) for text in recipe["options"]]
        gold = next(choice_id for choice_id, text in options if text == recipe["gold_text"])
        options.sort(key=lambda c: _hash([2026103004, group, c[0]]))

    if "display_order" in recipe:
        by_id = dict(options)
        options = [(choice_id, by_id[choice_id]) for choice_id in recipe["display_order"]]
    elif "permutation" in recipe.get("parameters", {}):
        permutation = recipe["parameters"]["permutation"]
        if permutation == "reverse":
            options.reverse()
        elif permutation == "cycle_shift_1":
            options = options[1:] + options[:1]
        else:
            raise ValueError(f"Unknown option permutation {permutation!r}")
    displayed = [{"choice_id": choice_id, "canonical_choice_id": choice_id, "label": chr(65 + i), "text": text}
                 for i, (choice_id, text) in enumerate(options)]
    return displayed, [gold]

"""Run closed-choice versions in the study's source-interleaved R3 order."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import monotonic

import requests

from .models import build_request, call_model, generate_continuously
from .profiles import PROFILES


def canonical_json(value):
    """Serialize the UTF-8 JSON used for row keys, schedule draws, and prompts."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    """Hash a canonical JSON value."""
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def read_jsonl(path):
    """Yield objects from a JSON Lines file."""
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def row_key(row):
    """Return the observation key for a version."""
    return digest([row["case_id"], row["variant_id"]])


def schedule(rows, condition, repeats):
    """Interleave source-local shuffles separately for every replicate."""
    for repeat in range(repeats):
        sources = defaultdict(list)
        for key, row in rows.items():
            sources[row["dataset"]].append(key)
        order = sorted(sources, key=lambda s: digest([2026103001, repeat, s]))
        for queue in sources.values():
            queue.sort(key=lambda k: digest([2026103001, condition, repeat, k]))
        while any(sources.values()):
            for source in order:
                if sources[source]:
                    yield sources[source].pop(), repeat


def _canonical_q(mapping, probabilities):
    if not isinstance(probabilities, dict) or probabilities.keys() != mapping.keys():
        return None
    if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in probabilities.values()):
        return None
    total = sum(probabilities.values())
    if abs(total - 1) > 1e-3:
        return None
    return {mapping[label]: value / total for label, value in probabilities.items()}


def _cost(condition, inputs, outputs):
    rates = {"typesafe_jev": (0.042, 0), "openai_decisions": (0.125, 0),
             "luna_responses_greedy": (0.125, 0.5)}
    if condition in rates and inputs is not None:
        input_rate, output_rate = rates[condition]
        if outputs is not None or output_rate == 0:
            return (inputs * input_rate + (outputs or 0) * output_rate) / 1e6
    return None


def observation(condition, row, repeat_index, output, latency_seconds):
    """Map a decoded response into the public per-repeat scientific fields."""
    profile = PROFILES[condition]
    generation = profile["kind"] == "generation"
    response = output.get("response", True)
    returned = output.get("returned_model")
    mismatch = response and returned != profile["model_id"]
    usage = output.get("usage") or {}
    inputs = usage.get("input_tokens", usage.get("prompt_tokens"))
    outputs = usage.get("output_tokens", usage.get("completion_tokens"))
    exceeded = inputs is not None and inputs + (8192 if generation else 0) > 32768
    refusal = bool(output.get("refusal"))
    status = choice = q = None
    if response and not mismatch and not exceeded:
        if generation:
            status = "pending" if output.get("final_text") is not None else "missing_final_channel"
            if refusal:
                status = "refusal"
        elif not refusal:
            mapping = {c["label"]: c["choice_id"] for c in row["choices"]}
            choice = mapping.get(output.get("choice"))
            q = _canonical_q(mapping, output.get("probabilities"))
    return {
        "repeat_index": repeat_index, "status": output.get("transport_status", "finished"),
        "response": response, "attempts_count": 1, "answer_valid": choice is not None,
        "choice": choice, "probability_valid": q is not None, "q": q, "extraction_status": status,
        "latency_seconds": latency_seconds if response else None,
        "cost_usd": output.get("cost_usd", _cost(condition, inputs, outputs)),
        "refusal": refusal, "model_mismatch": mismatch, "capability_failure": exceeded,
        "truncated": output.get("finish_reason") in {"length", "max_tokens", "max_output_tokens",
                                                    "incomplete", "token_limit"} or output.get("status") == "incomplete",
    }


def _serial_calls(condition, payloads):
    for invocation, payload in payloads:
        start = monotonic()
        try:
            output = call_model(condition, payload)
        except requests.HTTPError:
            output = {"response": False, "transport_status": "finished"}
        except (requests.Timeout, requests.ConnectionError):
            output = {"response": False, "transport_status": "unknown"}
        yield invocation, {**output, "latency_seconds": monotonic() - start}


def completed_pairs(path):
    """Read the completed (version, repeat) pairs for one output file."""
    records = list(read_jsonl(path)) if path.exists() else []
    return {(r["row_key"], r["repeat_index"]) for r in records}


def run(versions, images, condition, out, repeats=3):
    """Call the selected condition once per scheduled repeat and append its observation."""
    rows = {row_key(row): row for row in read_jsonl(versions)}
    images, out = Path(images).resolve(), Path(out)
    done = completed_pairs(out)
    jobs = {f"{condition}/{key}/{repeat}": (key, repeat)
            for key, repeat in schedule(rows, condition, repeats) if (key, repeat) not in done}
    if not jobs:
        return

    def requests_for_jobs():
        for invocation, (key, _) in jobs.items():
            row = rows[key]
            image = images / Path(row["images"][0]["path"]).name
            yield invocation, build_request(condition, row, image)

    profile = PROFILES[condition]
    execute = generate_continuously if profile.get("generation_backend") == "vllm" else _serial_calls
    with out.open("a", encoding="utf-8", buffering=1) as stream:
        for invocation, output in execute(condition, requests_for_jobs()):
            key, repeat = jobs[invocation]
            obs = observation(condition, rows[key], repeat, output, output["latency_seconds"])
            record = {"condition": condition, "row_key": key, "repeat_index": repeat,
                      "invocation_id": invocation, "source_provenance": {"returned_model": output.get("returned_model")},
                      "observation": obs}
            if profile["kind"] == "generation":
                record.update(final_text=output.get("final_text"), finish_reason=output.get("finish_reason"))
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

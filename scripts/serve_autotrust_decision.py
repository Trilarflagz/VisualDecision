"""Serve the AutoTrust decision head and its choice calibration on loopback."""

import argparse
import json
import os
from pathlib import Path
import sys

from visualdecision.profiles import PROFILES


def main():
    """Launch the pinned AutoTrust author's server with the study's visual and LoRA settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="AutoTrust model snapshot directory")
    parser.add_argument("--python", default=sys.executable, help="Python with the author's vLLM runtime")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--port", type=int, default=8317)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.68)
    args = parser.parse_args()
    root = args.snapshot.resolve()
    profile = PROFILES["autotrust"]
    calibration = root / "calibration.json"
    if json.loads(calibration.read_text())["per_kind"]["choice"] != profile["calibration_temperature"]:
        raise ValueError("Snapshot choice calibration differs from the study setting")
    pixels = {key: profile[key] for key in ("min_pixels", "max_pixels")}
    command = [
        args.python, str(root / "serve_decide.py"), "--model", str(root),
        "--served-model-name", profile["model_id"],
        "--enable-lora", "--max-lora-rank", "32", "--lora-modules", f"jev-decision={root / 'adapter_vllm'}",
        "--logprobs-mode", "processed_logprobs", "--max-model-len", str(profile["max_context_tokens"]),
        "--enable-prefix-caching", "--mamba-cache-mode", "align", "--limit-mm-per-prompt", '{"image":1}',
        "--max-num-seqs", str(profile["max_num_seqs"]), "--trust-request-chat-template",
        "--mm-processor-kwargs", json.dumps(pixels, separators=(",", ":")), "--dtype", profile["dtype"],
        "--gpu-memory-utilization", str(args.gpu_memory_utilization), "--host", "127.0.0.1",
        "--port", str(args.port), "--no-enable-log-requests",
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               JEV_DECIDE_CALIBRATION=str(calibration), JEV_DECIDE_THINKING="off",
               JEV_DECIDE_STRATEGY=profile["strategy"])
    os.execvpe(args.python, command, env)


if __name__ == "__main__":
    main()

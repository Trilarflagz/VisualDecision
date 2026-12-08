"""Model inputs, native decisions and free-answer generation."""

import base64
import hashlib
import importlib.util
import io
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import requests
from PIL import Image

from .profiles import GENERATION_SYSTEM, NATIVE_STATE, PROFILES, generation_prompt


def _image_url(path, jev_policy=None):
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        mime = Image.MIME[image.format]
        if jev_policy:
            minimum, maximum = jev_policy["min_side"], jev_policy["max_side"]
            short, long = sorted(image.size)
            if short < minimum or long > maximum:
                scale = maximum / long if long > maximum else min(minimum / short, maximum / long)
                target = tuple(max(1, round(side * scale)) for side in image.size)
                resized = image.resize(target, Image.Resampling.LANCZOS)
                canvas = tuple(max(minimum, side) for side in target)
                if target != canvas:
                    fill = jev_policy["padding_fill"][image.mode]
                    padded = Image.new(image.mode, canvas, fill if image.mode == "L" else tuple(fill))
                    padded.paste(resized, tuple((a - b) // 2 for a, b in zip(canvas, target)))
                    resized = padded
                encoded = io.BytesIO()
                resized.save(encoded, "PNG", optimize=False, compress_level=jev_policy["compress_level"])
                raw, mime = encoded.getvalue(), "image/png"
    data = base64.b64encode(raw).decode("ascii")
    if jev_policy:
        reference = "vd-image-" + hashlib.sha256(raw).hexdigest()
        return reference, {reference: {"type": "image", "format": "png" if mime == "image/png" else "jpg",
                                       "data_base64": data}}
    return f"data:{mime};base64,{data}"


def build_request(condition, row, image_path):
    """Project a version row into the arguments seen by the condition's model or server."""
    p = PROFILES[condition]
    question = row["question"].strip()
    options = {c["label"]: c["text"] for c in row["choices"]}
    path = Path(image_path)
    questions = {"decision": {"type": "choice", "instructions": question, "criteria": options}}
    if condition == "typesafe_jev":
        reference, assets = _image_url(path, p["image_transport_policy"])
        return {"model": p["model_id"], "state": [reference, NATIVE_STATE],
                "assets": assets, "questions": questions}
    if condition in ("openai_decisions", "luna_responses_greedy"):
        content = [{"type": "input_image", "image_url": _image_url(path), "detail": p["image_detail"]}]
        body = {"model": p["model_id"], "input": [{"role": "user", "content": content}]}
        if condition == "openai_decisions":
            content.append({"type": "input_text", "text": NATIVE_STATE})
            body["questions"] = [{"name": "decision", "type": "choice", "instructions": question,
                                  "choices": [{"value": k, "description": v} for k, v in options.items()]}]
        else:
            content.append({"type": "input_text", "text": generation_prompt(question, options)})
            return {"model": p["model_id"], "instructions": GENERATION_SYSTEM, "input": body["input"],
                    "reasoning": p["reasoning"], "temperature": p["temperature"], "top_p": p["top_p"],
                    "max_output_tokens": p["max_new_tokens"]}
        return body
    if condition in ("jev_omni", "autotrust"):
        descriptions = [f"{label}: {text}" for label, text in options.items()]
        if condition == "autotrust":
            return {"kind": "choice", "state": [{"image": _image_url(path)}, NATIVE_STATE],
                    "question": question, "options": descriptions, "thinking": "off",
                    "strategy": p["strategy"], "system2_only": p["system2_only"]}
        return {"state": NATIVE_STATE, "question": question, "options": descriptions,
                "media": str(path), "modality": "image"}
    if condition in ("d3", "pplx_decider"):
        return {"state": NATIVE_STATE, "questions": questions, "images": [str(path)]}
    if condition != "lfm_greedy":
        with Image.open(path) as source:
            image = source.copy()
    if p["kind"] == "native":
        return {"state": NATIVE_STATE, "questions": questions, "images": [image]}
    picture = {"url": str(path)} if condition == "lfm_greedy" else {"image": image}
    return {"messages": [{"role": "system", "content": GENERATION_SYSTEM},
                         {"role": "user", "content": [{"type": "image", **picture},
                          {"type": "text", "text": generation_prompt(question, options)}]}]}


def post_json(condition, payload):
    """Send one model request and return the provider's JSON response."""
    p = PROFILES[condition]
    headers = {}
    if "api_key_env" in p:
        headers["Authorization"] = "Bearer " + os.environ[p["api_key_env"]]
    endpoint = p["endpoint"]
    if condition == "typesafe_jev":
        headers["TypeSafe-Danger-Zone-Images"] = "true"
    elif condition == "autotrust":
        endpoint = os.environ.get("AUTOTRUST_ENDPOINT", endpoint)
    response = requests.post(endpoint, json=payload, headers=headers,
                             timeout=(15, 600 if p["kind"] == "generation" else 120))
    response.raise_for_status()
    return response.json()


def _result(*, choice=None, probabilities=None, final_text=None, finish_reason=None,
            refusal=None, returned_model=None, usage=None, status=None):
    return dict(choice=choice, probabilities=probabilities, final_text=final_text, finish_reason=finish_reason,
                refusal=refusal, returned_model=returned_model, usage=usage, status=status)


def decode_response(condition, raw, labels):
    """Read the native choice and candidate probabilities, or the assistant's free answer."""
    p = PROFILES[condition]
    if condition == "luna_responses_greedy":
        refusal = raw.get("refusal")
        parts = []
        for message in raw.get("output") or []:
            if message.get("type") not in (None, "message") or message.get("role") not in (None, "assistant"):
                continue
            for block in message.get("content") or []:
                if block.get("type") in ("refusal", "output_refusal"):
                    message_refusal = block.get("refusal")
                    refusal = message_refusal if isinstance(message_refusal, str) else "provider refusal"
                elif block.get("type") in ("output_text", "text") and isinstance(block.get("text"), str):
                    parts.append(block["text"])
        text = raw.get("output_text") or ""
        if not text.strip():
            text = "\n".join(parts)
        reason = raw.get("finish_reason") or (raw.get("incomplete_details") or {}).get("reason")
        terminal = raw.get("status") in {"failed", "incomplete", "cancelled", "queued", "in_progress"} or raw.get("error")
        if refusal or (not terminal and not text.strip()):
            text, reason = "", None
        return _result(final_text=text, refusal=refusal, finish_reason=reason,
                       returned_model=raw.get("model"), usage=raw.get("usage"), status=raw.get("status"))
    if condition == "autotrust":
        index, probs = raw.get("choice_index"), raw.get("probabilities")
        choice = labels[index] if type(index) is int and 0 <= index < len(labels) else None
        q = dict(zip(labels, probs)) if isinstance(probs, list) and len(probs) == len(labels) else None
        answer = {"choice": choice, "probabilities": q}
    elif condition == "openai_decisions":
        answer = next((a for a in raw.get("answers", []) if a.get("name") == "decision"), {})
        entries = answer.get("probabilities")
        if isinstance(entries, list):
            q = {e["value"]: e["probability"] for e in entries
                 if isinstance(e, dict) and e.get("value") in labels and "probability" in e}
            complete = len(entries) == len(labels) and set(q) == set(labels)
            answer = {**answer, "probabilities": q if complete else None}
        if answer.get("type") == "refusal":
            answer = {**answer, "refusal": answer.get("refusal", "provider_refusal")}
    else:
        answer = raw.get("answers", {}).get("decision", {})
    returned = raw.get("model", p["model_id"]) if "endpoint" in p else p["model_id"]
    return _result(choice=answer.get("choice"), probabilities=answer.get("probabilities"),
                   finish_reason=answer.get("error"), refusal=answer.get("refusal"),
                   returned_model=returned, usage=raw.get("usage"))


def snapshot_path(condition):
    """Locate the condition's pinned HF cache entry or a materialized snapshot."""
    p = PROFILES[condition]
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    pinned = cache / ("models--" + p["model_id"].replace("/", "--")) / "snapshots" / p["revision"]
    return Path(os.environ.get("MODEL_SNAPSHOT", pinned))


def _author_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _load(condition):
    import torch
    import transformers as hf

    p = PROFILES[condition]
    root = snapshot_path(condition)
    device = "cuda:0"
    if condition == "d3":
        os.environ["D3_FAST"] = "0"
        model = hf.AutoModel.from_pretrained(root, trust_remote_code=True, local_files_only=True,
                                             device=device, batch_size=p["batch_size"], verify="fast").eval()
        model.runtime.max_length = p["max_context_tokens"]
        return model, None, None
    if condition == "pplx_decider":
        sys.path.insert(0, str(root / "source/src"))
        from pplx_decider import Decider
        engine = Decider.from_pretrained(root, device=device, fast=p["fast"], max_length=p["max_context_tokens"],
                                         max_pixels=p["max_pixels"], batch_tokens=32768)
        return engine, None, None
    proc = hf.AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=True)
    if condition == "d1":
        model = hf.AutoModel.from_pretrained(root, trust_remote_code=True, local_files_only=True,
                                             dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        model.engine.token_budget = p["max_context_tokens"]
        model.engine.processor = proc
        return model, proc, None
    if condition == "clef":
        author = _author_module(root / "joint_schema_model.py")
        proc.image_processor.size = {"shortest_edge": p["min_pixels"], "longest_edge": p["max_pixels"]}
        model, _ = author.load_release_model(root, device=device, dtype=torch.bfloat16, local_files_only=True)
        return model.eval(), proc, author
    if condition == "jev_omni":
        author = _author_module(root / "jev_omni.py")
        proc.image_processor.max_soft_tokens = p["max_soft_tokens"]
        cfg = hf.AutoConfig.from_pretrained(root, local_files_only=True)
        model = getattr(hf, cfg.architectures[0]).from_pretrained(
            root, dtype=torch.bfloat16, device_map={"": device}, local_files_only=True).eval()
        config = json.loads((root / "decision_config.json").read_text())
        head = author._Head256(config["hidden_size"]).to(device).eval()
        head.load_state_dict(torch.load(root / "head.pt", map_location=device, weights_only=True))
        _, decoder = author._find_backbone(model)
        return author.JevOmni(model, head, proc, decoder, device), proc, author
    model = hf.AutoModelForImageTextToText.from_pretrained(root, dtype=torch.bfloat16, device_map={"": device},
                                                           local_files_only=True, attn_implementation="sdpa").eval()
    return model, proc, None


def _lfm_generate(model, proc, payload):
    from transformers import GenerationConfig

    p = PROFILES["lfm_greedy"]
    inputs = proc.apply_chat_template(payload["messages"], add_generation_prompt=True, tokenize=True,
                                      return_dict=True, return_tensors="pt")
    inputs = {key: value.to(model.device) if hasattr(value, "to") else value for key, value in inputs.items()}
    defaults = model.generation_config
    config = GenerationConfig(do_sample=p["do_sample"], num_beams=p["num_beams"], max_new_tokens=p["max_new_tokens"],
                              repetition_penalty=p["repetition_penalty"], eos_token_id=defaults.eos_token_id,
                              pad_token_id=defaults.pad_token_id, bos_token_id=defaults.bos_token_id,
                              return_dict_in_generate=True)
    length = inputs["input_ids"].shape[-1]
    ids = model.generate(**inputs, generation_config=config).sequences[0, length:]
    return _result(final_text=proc.decode(ids, skip_special_tokens=True),
                   returned_model=p["model_id"], finish_reason="length" if len(ids) >= p["max_new_tokens"] else "stop",
                   usage={"input_tokens": length, "output_tokens": len(ids)})


def call_model(condition, payload):
    """Run one native, Transformers or HTTP request and decode its response."""
    p = PROFILES[condition]
    if "endpoint" in p:
        raw = post_json(condition, payload)
        if condition == "autotrust":
            labels = [option.split(": ", 1)[0] for option in payload["options"]]
        elif condition == "openai_decisions":
            labels = [c["value"] for c in payload["questions"][0]["choices"]]
        else:
            labels = []
        return decode_response(condition, raw, labels)

    import torch
    model, proc, author = _load(condition)
    with torch.inference_mode():
        if condition == "lfm_greedy":
            return _lfm_generate(model, proc, payload)
        if condition in ("d1", "d3"):
            raw = model.system_one(**payload)
        elif condition == "pplx_decider":
            raw = model.decide(payload)
        elif condition == "clef":
            encoded = author.encode_record(proc.tokenizer, payload, max_length=2**31 - 1, processor=proc)
            batch = author.collate_records([encoded], proc.tokenizer.pad_token_id, next(model.parameters()).device)
            logits = model(batch)[0][0]
            probs = dict(zip(encoded.questions[0].option_ids, logits.float().softmax(-1).cpu().tolist()))
            return _result(choice=max(probs, key=probs.__getitem__), probabilities=probs,
                           returned_model=p["model_id"], usage={"input_tokens": len(encoded.input_ids), "output_tokens": 0})
        elif condition == "jev_omni":
            native = model.predict(**payload)
            options = payload["options"]
            probs = {o.split(": ", 1)[0]: native["probabilities"][o] for o in options}
            choice = options[native["prediction_index"]].split(": ", 1)[0]
            return _result(choice=choice, probabilities=probs, returned_model=p["model_id"])
        else:
            raise ValueError("Use generate_continuously for the vLLM controls")
    return decode_response(condition, raw, [])


def _vllm_prompt(proc, payload):
    messages = payload["messages"]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    # Match the HF processor before vLLM's RGBA parser can composite the image onto white.
    image = messages[1]["content"][0]["image"].convert("RGB")
    return {"prompt": text, "multi_modal_data": {"image": image}}


def _vllm_result(condition, proc, encoded, item):
    ids = item.token_ids
    p = PROFILES[condition]
    prompt_ids = encoded["prompt_token_ids"]
    try:
        if condition == "gemma4_greedy":
            raw_text = proc.decode(ids, skip_special_tokens=False)
            prefix = proc.decode(prompt_ids, skip_special_tokens=False)
            parsed = proc.parse_response(raw_text, prefix=prefix)
            text = parsed if isinstance(parsed, str) else parsed.get("content")
        else:
            text = proc.decode(ids, skip_special_tokens=True)
        if not isinstance(text, str):
            text = None
    except Exception:
        # An unreadable final channel affects only this completion.
        text = None
    return _result(final_text=text, returned_model=p["model_id"],
                   finish_reason="length" if len(ids) >= p["max_new_tokens"] else item.finish_reason,
                   usage={"input_tokens": len(prompt_ids), "output_tokens": len(ids)})


def generate_continuously(condition, requests):
    """Yield each completed vLLM request and refill the engine in the supplied schedule order."""
    from time import monotonic
    from transformers import AutoProcessor

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import EngineArgs, SamplingParams
    from vllm.engine.llm_engine import LLMEngine
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.executor.abstract import Executor

    p = PROFILES[condition]
    root = str(snapshot_path(condition))
    proc = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=True)
    kwargs = {}
    if condition == "gemma4_greedy":
        proc.image_processor.max_soft_tokens = p["max_soft_tokens"]
        kwargs["mm_processor_kwargs"] = {"max_soft_tokens": p["max_soft_tokens"]}
    args = EngineArgs(model=root, tokenizer=root, dtype=p["dtype"], max_model_len=p["max_context_tokens"],
                      max_num_seqs=p["max_in_flight"], **p["engine_config"], kv_cache_dtype="auto",
                      enable_prefix_caching=False, mm_processor_cache_gb=0, generation_config="vllm",
                      mm_device_do_normalize=False, enable_chunked_prefill=True,
                      limit_mm_per_prompt={"image": 1, "video": 0, "audio": 0}, disable_log_stats=True, **kwargs)
    config = args.create_engine_config()
    engine = LLMEngine(config, Executor.get_class(config), log_stats=False, multiprocess_mode=False)
    params = SamplingParams(n=1, temperature=0, top_p=1, top_k=-1, min_p=0,
                            repetition_penalty=p["repetition_penalty"], presence_penalty=0, frequency_penalty=0,
                            max_tokens=p["max_new_tokens"], min_tokens=0, stop_token_ids=p["stop_token_ids"],
                            ignore_eos=False, detokenize=False, seed=p["engine_config"]["seed"],
                            output_kind=RequestOutputKind.FINAL_ONLY)
    requests = iter(requests)
    pending = {}
    while True:
        while len(pending) < p["max_in_flight"]:
            request = next(requests, None)
            if request is None:
                break
            key, payload = request
            encoded = engine.renderer.render_cmpl([_vllm_prompt(proc, payload)])[0]
            pending[key] = (encoded, monotonic())
            engine.add_request(key, encoded, params)
        if not pending:
            break
        for response in sorted(engine.step(), key=lambda r: r.request_id):
            if response.finished:
                key = response.request_id
                encoded, start = pending.pop(key)
                result = _vllm_result(condition, proc, encoded, response.outputs[0])
                result["latency_seconds"] = monotonic() - start
                yield key, result

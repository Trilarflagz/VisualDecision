"""Model revisions, instructions, and decoding settings for the thirteen conditions."""

NATIVE_STATE = "Use the supplied image as evidence."
GENERATION_SYSTEM = "Answer the visual multiple-choice question using the supplied image and options."


def generation_prompt(question: str, options: dict) -> str:
    """Render the question and its options in displayed order."""
    choices = "\n".join(f"{label}. {text}" for label, text in options.items())
    return f"Question: {question}\nOptions:\n{choices}\nAnswer:"


_GREEDY = dict(kind="generation", do_sample=False, num_beams=1, max_new_tokens=8192,
               repetition_penalty=1.0)
_VLLM = dict(**_GREEDY, generation_backend="vllm")
_ENGINE = dict(enforce_eager=False, max_num_batched_tokens=32768, seed=2026103002)

PROFILES = {
    "typesafe_jev": dict(
        model_id="jev-1.14.0", endpoint="https://api.typesafe.ai/v1/systemone",
        api_key_env="TYPESAFE_API_KEY",
        image_transport_policy=dict(
            min_side=280, max_side=1568, compress_level=6,
            padding_fill={"L": 255, "RGB": [255, 255, 255], "RGBA": [255, 255, 255, 0]},
        ),
    ),
    "openai_decisions": dict(
        model_id="gpt-6-luna", endpoint="https://api.openai.com/v1/decisions",
        api_key_env="OPENAI_API_KEY", image_detail="high",
    ),
    "d1": dict(
        model_id="LiquidAI/d1-3B", revision="051bcc464b01b9f92942b364d9586b0ef5912432",
        compile=False, max_pixels=1048576,
    ),
    "clef": dict(
        model_id="Cloudflare/clef-flash", revision="f0b7d3cd65296abfe459e6c228b618f5d8b26d2f",
        max_length=32768, min_pixels=65536, max_pixels=16777216,
        softmax_dtype="float32", truncate_state=False,
    ),
    "d3": dict(
        model_id="vllm-sr/d3-flash", revision="13dc1cc8ef23caefa765907e1d764751e5629f7d",
        max_pixels=1638400, readout_dtype="float32", readout_temperature=1.0,
        batch_size=1, fast=False,
    ),
    "jev_omni": dict(
        model_id="akhilaaa3/Jev-Omni", revision="fee89b076e2263bfa8bce8d34142caa4ca733a48",
        max_soft_tokens=280, head_dtype="float32", head_compute_autocast="bfloat16",
        head_logits_dtype="bfloat16", softmax_dtype="float32",
    ),
    "autotrust": dict(
        model_id="autotrust/JEV-27B-VL", revision="9e53b8a809d2ab98e3e6a55b2b2dbf94b4c1e84a",
        endpoint="http://127.0.0.1:8317/v1/decide", strategy="single", system2_only=False,
        max_num_seqs=8, readout_temperature=1.0, top_p=1.0, top_k=0, min_p=0.0,
        repetition_penalty=1.0, max_tokens=1, calibration_temperature=1.0161280671450397,
        min_pixels=65536, max_pixels=16777216,
    ),
    "pplx_decider": dict(
        model_id="perplexity-ai/pplx-decider-v1.2", revision="cce0f3f80033e9d89d80831d5281fd72124aacce",
        fast=False, max_pixels=1638400, calibration_temperature=1.3823494677922652,
    ),
    "lfm_greedy": dict(
        **_GREEDY, model_id="LiquidAI/LFM2.5-VL-3B", revision="35a118d938ce6d123ac2d371649f24a8efb69058",
        generation_backend="transformers", image_loading="official_chat_template_local_path",
    ),
    "qwen35_greedy": dict(
        **_VLLM, model_id="Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        engine_config=dict(**_ENGINE, gpu_memory_utilization=0.68), max_in_flight=16,
        stop_token_ids=[248044],
    ),
    "gemma4_greedy": dict(
        **_VLLM, model_id="google/gemma-4-12B-it", revision="707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7",
        engine_config=dict(**_ENGINE, gpu_memory_utilization=0.68), max_in_flight=32,
        stop_token_ids=[1, 106, 50], max_soft_tokens=280,
    ),
    "qwen38_greedy": dict(
        **_VLLM, model_id="Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        engine_config=dict(**_ENGINE, gpu_memory_utilization=0.85), max_in_flight=16,
        stop_token_ids=[248046, 248044],
    ),
    "luna_responses_greedy": dict(
        **_GREEDY, model_id="gpt-6-luna", endpoint="https://api.openai.com/v1/responses",
        generation_backend="responses", api_key_env="OPENAI_API_KEY", image_detail="high",
        reasoning={"effort": "none"}, temperature=0, top_p=1,
    ),
}

for condition, profile in PROFILES.items():
    profile.update(condition_id=condition, thinking=False, max_context_tokens=32768)
    profile.setdefault("kind", "native")
    if "revision" in profile:
        profile["dtype"] = "bfloat16"

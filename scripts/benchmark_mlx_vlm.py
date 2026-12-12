"""Loopback benchmark routes for the pinned MLX-VLM server."""

import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from threading import Lock

REVISION = "bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1"
SOURCE_SHA256 = "b54cd03f675656c701b3b3d4afecfd1659806a46512702cf4167127cf864e7e6"
METADATA = {
    "config.json": "bdbe3b2d72d1a5b32b0b11a5a71ab9330631c150ce9cdf7b1cbd3731efed9066",
    "model.safetensors.index.json": "5ace46422784a7c05e4b43015ebf009035139efcc2fdd12793c74dfff4ece333",
}
TOKENIZER = {
    "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    "tokenizer_config.json": "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
    "chat_template.jinja": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
}
PREFILL_METRIC = "vllm:request_prefill_time_seconds_sum"


def source_digests(swift):
    if not swift:
        return METADATA
    # Swift and base have identical shard names, sizes and index. Use the
    # converter's payload pins in the separate MLX-VLM environment too.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/converter"))
    try:
        from stark_convert.qwen4_oq4e import PACKS, SWIFT_CHOICE
    finally:
        sys.path.pop(0)
    pack = PACKS[SWIFT_CHOICE]
    return pack.source_metadata | pack.shards


def verify_metadata(directory, digests):
    for name, expected in digests.items():
        with (directory / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError("reference_metadata_mismatch")


def stage(source, tokenizer, output, *, swift=False):
    verify_metadata(source, source_digests(swift))
    verify_metadata(tokenizer, TOKENIZER)
    files = {path.name: path for path in source.iterdir() if path.is_file()}
    files.update({name: tokenizer / name for name in TOKENIZER})
    index = json.loads((source / "model.safetensors.index.json").read_bytes())
    if not set(index["weight_map"].values()) <= files.keys():
        raise ValueError("reference_shards_missing")
    output.mkdir(mode=0o700)
    for name, path in files.items():
        (output / name).symlink_to(path.resolve())


def verify_distribution():
    distribution = importlib.metadata.distribution("mlx-vlm")
    source = json.loads(distribution.read_text("direct_url.json"))["url"]
    if not source.endswith(f"/{REVISION}.tar.gz") or importlib.metadata.version("mlx") != "0.32.5":
        raise ValueError("reference_distribution_mismatch")
    root = Path(distribution.locate_file("mlx_vlm"))
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError("reference_source_mismatch")


class TokenPrompt(tuple):
    """Internal marker for a validated raw completion request."""


def completion_input(payload, model, vocab_size):
    prompt = payload.get("prompt")
    maximum = payload.get("max_tokens")
    if (
        payload.get("model") != model
        or payload.get("stream") is not True
        or type(maximum) is not int
        or not 1 <= maximum <= 300
        or payload.get("temperature") != 0
        or any(payload.get(field) for field in ("enable_mtp", "enable_pld", "enable_drafter", "ignore_eos"))
    ):
        raise ValueError("reference_completion_options")
    if isinstance(prompt, list):
        if not prompt or len(prompt) > 34816 or any(type(token) is not int or not 0 <= token < vocab_size for token in prompt):
            raise ValueError("reference_completion_ids")
        prompt = TokenPrompt(prompt)
    elif not isinstance(prompt, str) or not prompt:
        raise ValueError("reference_completion_prompt")
    return prompt, maximum


def qwen_template_effort(options):
    if options.get("enable_thinking") is False and options.get("reasoning_effort") == "none":
        return {**options, "reasoning_effort": "off"}
    return options


def install_routes(server, model):
    import mlx.core as mx
    from fastapi import HTTPException
    from fastapi.responses import PlainTextResponse, StreamingResponse
    from mlx_vlm.server.generation import GenerationArguments, ResponseGenerator
    from mlx_vlm.server.runtime import runtime

    original_preprocess = ResponseGenerator._preprocess_request
    original_prefill_completed = ResponseGenerator._log_prefill_completed
    original_template_options = GenerationArguments.to_template_kwargs
    lock = Lock()
    prefill_seconds = 0.0

    def preprocess(self, prompt, *args, **kwargs):
        if isinstance(prompt, TokenPrompt):
            ids = mx.array([list(prompt)], dtype=mx.int32)
            return {"input_ids": ids, "attention_mask": mx.ones_like(ids)}
        return original_preprocess(self, prompt, *args, **kwargs)

    def prefill_completed(uid, info, progress):
        nonlocal prefill_seconds
        # PromptProgress.prompt_time comes from the native prompt batch. A
        # separate kernel-level decode counter is absent in this upstream pin.
        with lock:
            prefill_seconds += progress.prompt_time
        original_prefill_completed(uid, info, progress)

    ResponseGenerator._preprocess_request = preprocess
    ResponseGenerator._log_prefill_completed = staticmethod(prefill_completed)

    def template_options(self):
        # llmprobe uses OpenAI's `none`; Qwen4's template calls that mode `off`.
        return qwen_template_effort(original_template_options(self))

    GenerationArguments.to_template_kwargs = template_options

    def ready_generator():
        generator = runtime.response_generator
        if runtime.preload_failures:
            raise HTTPException(503, "reference_preload_failed")
        if generator is None or runtime.preload_in_progress:
            raise HTTPException(503, "reference_preload_pending")
        if runtime.apc_manager is not None or generator.draft_model is not None:
            raise HTTPException(503, "reference_execution_policy")
        return generator

    # Discovery must signal completion of the preload, not the presence of a
    # directory. Replace only the benchmark discovery and metric wire formats.
    server.app.router.routes[:] = [
        route for route in server.app.router.routes
        if getattr(route, "path", None) not in ("/v1/models", "/metrics")
    ]

    @server.app.get("/v1/models")
    def models():
        ready_generator()
        return {"data": [{"id": model, "object": "model"}]}

    @server.app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        with lock:
            return f"{PREFILL_METRIC} {prefill_seconds:.12f}\n"

    @server.app.post("/tokenize")
    def tokenize(payload: dict):
        generator = ready_generator()
        content = payload.get("content")
        if not isinstance(content, str) or len(content) > 1_000_000:
            raise HTTPException(400, "reference_tokenize_input")
        with generator._tokenizer_lock:
            return {"tokens": generator.tokenizer.encode(content, add_special_tokens=False)}

    @server.app.post("/v1/completions")
    def complete(payload: dict):
        generator = ready_generator()
        try:
            prompt, maximum = completion_input(payload, model, len(generator.tokenizer))
        except ValueError:
            raise HTTPException(400, "reference_completion_input") from None

        def stream():
            iterator = None
            try:
                context, iterator = generator.generate(
                    prompt, args=GenerationArguments(max_tokens=maximum, temperature=0, top_p=1.0, enable_thinking=False)
                )
                if isinstance(prompt, TokenPrompt) and context.prompt_tokens != len(prompt):
                    raise ValueError("reference_input_count")
                tokens = cached = 0
                for chunk in iterator:
                    if chunk.prompt_progress is not None:
                        continue
                    tokens += chunk.token_count
                    cached = chunk.cached_tokens
                    if chunk.text or chunk.finish_reason:
                        yield event({"choices": [{"text": chunk.text, "finish_reason": chunk.finish_reason}]})
                yield event({"choices": [], "usage": {
                    "prompt_tokens": context.prompt_tokens, "completion_tokens": tokens,
                    "prompt_tokens_details": {"cached_tokens": cached},
                }})
                yield "data: [DONE]\n\n"
            except Exception:  # noqa: BLE001 - keep engine errors out of the stream
                yield event({"error": "reference_generation_failed"})
            finally:
                if iterator is not None:
                    iterator.close()

        return StreamingResponse(stream(), media_type="text/event-stream")


def event(data):
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def main():
    # Consume the Stark profile flag before invoking the stock server CLI.
    swift = "--swift-qwen4" in sys.argv
    if swift:
        sys.argv.remove("--swift-qwen4")
    if len(sys.argv) == 5 and sys.argv[1] == "--stage":
        stage(*(Path(value) for value in sys.argv[2:]), swift=swift)
        return
    model = sys.argv[sys.argv.index("--model") + 1]
    model_path = Path(model)
    if sys.argv[sys.argv.index("--host") + 1] != "127.0.0.1":
        raise ValueError("reference_loopback_required")
    verify_distribution()
    verify_metadata(model_path, source_digests(swift) | TOKENIZER)
    for name in tuple(os.environ):
        if name.startswith(("APC_", "MLX_VLM_", "KV_", "MLX_TRUST_REMOTE_CODE", "QUANTIZED_KV_")):
            del os.environ[name]
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from mlx_vlm import server
    from mlx_vlm.server.cli import main as launch

    install_routes(server, model)
    print("mlx_vlm_reference_pinned", flush=True)
    launch()


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - report only the fixed startup failure code
        print("mlx_vlm_reference_startup_failed", file=sys.stderr)
        sys.exit(1)

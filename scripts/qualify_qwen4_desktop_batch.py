"""Check the prepared Qwen4 artifact through Stark Desktop's real listener.

Run once with the incumbent worker and --control, then supply that receipt to
the candidate with --control-receipt. Keep both receipts under runtime/. The
optional standard raw burst uses the benchmark gateway solely for its HTTP
contract. Desktop still owns each admission and native worker request.
"""

import argparse
import base64
import contextlib
import hashlib
import http.client
import json
import os
import secrets
import statistics
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import benchmark_lily_fixed_corpus as helpers
import benchmark_standard as bench
from benchmark_qwen4_four_row_burst import (
    ARTIFACT_SHA,
    TOKENIZER_SHA,
    QuietHost,
    archive_inputs,
    hardware_activity,
    log,
    require,
    safe_failure,
    shared_gpu_lock,
)
from qualify_flashnext_images import red_png
from stark_convert.desktop import Desktop
from tokenizers import Tokenizer

MODEL_ID = "qwen4-35b-a3b-oq4e-mtp"
CONTEXT = 8192
WIDTH = bench.BURST_WIDTH
CAP = bench.BURST_CAP


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def native_fingerprint(reply):
    tokens = reply["generated_token_ids"]
    mtp = reply.get("mtp") or {}
    return {
        "ids_sha256": bench.ids_digest(tokens),
        "output_tokens": reply["output_tokens"],
        "native_finish": reply["finish_reason"],
        "row_steps": reply.get("qwen4_batch_steps_by_rows") or [],
        "drafts": mtp.get("drafts", 0),
        "draft_fallback": mtp.get("fallback_reason"),
        "proposed": (mtp.get("stats") or {}).get("proposed", 0),
        "cached_tokens": reply.get("reused_input_tokens", 0),
    }


def row_participation(rows):
    counts = Counter()
    for row in rows:
        counts.update({width: count for width, count in enumerate(row["row_steps"]) if count})
    require(0 not in counts, "zero_width_forward")
    return dict(sorted(counts.items()))


def complete_forwards(counts):
    require(all(count % width == 0 for width, count in counts.items()), "incomplete_forward_accounting")
    return {width: count // width for width, count in counts.items()}


def exact(left, right):
    fields = (
        "input_ids_sha256",
        "ids_sha256",
        "output_tokens",
        "native_finish",
        "http_finish",
        "text_sha256",
        "prompt_tokens",
    )
    return all(left[field] == right[field] for field in fields)


def chat(prompt, maximum, **settings):
    return {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": maximum,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": 31,
        **settings,
    }


class ChatClient:
    """Observe native terminal receipts without changing Desktop inference."""

    def __init__(self, host):
        self.host = host
        self.key = secrets.token_hex(32)
        host.start_api(self.key, 0)
        self.port = host.api_port
        require(isinstance(self.port, int), "production_api_bind")
        self.terminals = {}
        self.cancelled = set()
        self.lock = threading.Lock()
        infer = host.infer
        input_digest = threading.local()

        def instrument(lane):
            request = lane.request

            def observed_request(payload, *args, **kwargs):
                if payload.get("operation") == "generate":
                    ids = payload["input_token_ids"]
                    input_digest.value = {
                        "input_ids_sha256": bench.ids_digest(ids),
                        "native_input_tokens": len(ids),
                        "native_context_tokens": payload["context_tokens"],
                    }
                return request(payload, *args, **kwargs)

            lane.request = observed_request

        for lane in (host.worker, *host.api_auxiliary_workers()):
            instrument(lane)

        def observe(messages, *args, **kwargs):
            content = next(message["content"] for message in reversed(messages) if message["role"] == "user")
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content)
            key = digest(content)
            input_digest.value = {"input_ids_sha256": None}
            try:
                reply = infer(messages, *args, **kwargs)
            except Exception:
                if kwargs.get("cancelled") is not None and kwargs["cancelled"].is_set():
                    with self.lock:
                        self.cancelled.add(key)
                raise
            with self.lock:
                self.terminals[key] = native_fingerprint(reply) | input_digest.value
            return reply

        host.infer = observe

    def request(self, path, body=None):
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        data = None if body is None else json.dumps(body).encode()
        req = Request(f"http://127.0.0.1:{self.port}/v1/{path}", data=data, headers=headers)
        try:
            return urlopen(req, timeout=180)
        except HTTPError as error:
            with error:
                code = json.load(error).get("error", {}).get("code", "unknown")
            raise RuntimeError(f"http_{error.code}_{code}") from None

    def health(self):
        with self.request("health") as response:
            return json.load(response)

    def wait(self, predicate, failure):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            status = self.health()
            if predicate(status):
                return status
            time.sleep(0.01)
        require(False, failure)

    def complete(self, payload, *, first_text=None, color=None):
        started = time.monotonic()
        text, usage, finish, ttft = [], None, None, None
        with self.request("chat/completions", payload) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    break
                entry = json.loads(line[6:])
                if "error" in entry:
                    raise RuntimeError("production_sse_" + entry["error"].get("code", "error"))
                if entry.get("usage"):
                    usage = entry["usage"]
                for choice in entry["choices"]:
                    if piece := choice["delta"].get("content"):
                        if ttft is None:
                            ttft = time.monotonic() - started
                            if first_text:
                                first_text.set()
                        text.append(piece)
                    finish = choice.get("finish_reason") or finish
            else:
                require(False, "incomplete_production_stream")
        require(isinstance(usage, dict) and finish and ttft is not None, "production_stream_usage")
        content = payload["messages"][0]["content"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content)
        with self.lock:
            terminal = self.terminals.pop(digest(content))
        require(usage["completion_tokens"] == terminal["output_tokens"], "public_native_usage_parity")
        if "native_input_tokens" in terminal:
            require(usage["prompt_tokens"] == terminal["native_input_tokens"], "public_native_prompt_usage_parity")
        joined = "".join(text)
        if color:
            require(color in joined.lower(), "image_color_control")
        return {
            **terminal,
            "text_sha256": bench.text_digest(joined),
            "http_finish": finish,
            "prompt_tokens": usage["prompt_tokens"],
            "ttft_s": ttft,
            "wall_s": time.monotonic() - started,
        }

    def disconnect(self, payload):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
        try:
            connection.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(payload),
                {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            )
            with connection.getresponse() as response:
                require(response.status == 200, "disconnect_admission")
                for line in response:
                    if line.startswith(b"data: {"):
                        entry = json.loads(line[6:])
                        require("error" not in entry, "disconnect_sse_error")
                        if any(choice["delta"].get("content") for choice in entry["choices"]):
                            return
                require(False, "disconnect_before_output")
        finally:
            connection.close()


def group(client, payloads):
    barrier = threading.Barrier(len(payloads) + 1)

    def request(payload):
        barrier.wait()
        return client.complete(payload)

    with ThreadPoolExecutor(max_workers=len(payloads)) as pool:
        futures = [pool.submit(request, payload) for payload in payloads]
        started = time.monotonic()
        barrier.wait()
        rows = [future.result() for future in futures]
        wall = time.monotonic() - started
    return {
        "wall_s": wall,
        "aggregate_tok_s": sum(row["output_tokens"] for row in rows) / wall,
        "median_ttft_s": statistics.median(row["ttft_s"] for row in rows),
        "forward_steps_by_width": complete_forwards(row_participation(rows)),
        "requests": rows,
    }


def fixtures():
    prompts = bench.burst_prompts()
    default = [chat(prompt, CAP) for prompt in prompts]
    ragged = [chat(prompts[index], maximum, mtp=False) for index, maximum in enumerate((180, 29, 83, 121))]
    fallback = [chat(prompts[7], 49, mtp=True), chat(prompts[8], 53, temperature=0.7, top_p=0.9, mtp=False)]
    image = chat(
        [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + base64.b64encode(red_png()).decode()},
            },
            {"type": "text", "text": "Name the main color. Answer with one color word."},
        ],
        16,
    )
    prefix = chat(
        "The harbor pilot checked the chart before sunrise and compared the tides. " * 340 + prompts[11], 32, mtp=True
    )
    return default, ragged, fallback, image, prefix


def serial_controls(client):
    default, ragged, fallback, image, prefix = fixtures()
    result = {}
    for name, payloads in (("default", default), ("ragged", ragged), ("fallback", fallback)):
        result[name] = [client.complete(payload) for payload in payloads]
        log(stage="serial_" + name, count=len(payloads))
    result["image"] = client.complete(image, color="red")
    result["prefix"] = [client.complete(prefix) for _ in range(2)]
    require(result["prefix"][1]["cached_tokens"] > 0, "serial_prefix_hit")
    require(all(row["proposed"] > 0 for row in result["default"]), "incumbent_default_mtp_proposals")
    require(all(row["input_ids_sha256"] for row in result["default"]), "native_chat_input_digests_observed")
    return result


def staggered_defaults(client, default):
    offsets = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = []
        for payload in default[:4]:
            first = threading.Event()
            offsets.append(time.monotonic() - started)
            futures.append(pool.submit(client.complete, payload, first_text=first))
            require(first.wait(15), "staggered_first_text")
            time.sleep(0.035)
        loaded = client.wait(lambda status: status["running_requests"] >= 3, "staggered_actual_overlap")
        rows = [future.result() for future in futures]
    require(all(right - left >= 0.035 for left, right in pairwise(offsets)), "staggered_admission_gap")
    require(rows[0]["proposed"] > 0, "staggered_initial_solo_mtp")
    return {
        "submission_offsets_s": offsets,
        "observed_running_requests": loaded["running_requests"],
        "requests": rows,
        "forward_steps_by_width": complete_forwards(row_participation(rows)),
    }


def public_candidate(client, control, repeats, result):
    default, ragged, fallback, image, prefix = fixtures()
    candidate_solo = [client.complete(payload) for payload in default]
    result["solo_default"] = candidate_solo
    require(
        all(
            exact(left, right) and left["proposed"] > 0 and not left["row_steps"]
            for left, right in zip(candidate_solo, control["default"], strict=True)
        ),
        "candidate_solo_default_mtp_parity",
    )
    result["solo_median_e2e_speed_ratio"] = statistics.median(
        right["wall_s"] / left["wall_s"] for left, right in zip(candidate_solo, control["default"], strict=True)
    )
    result["solo_median_client_decode_speed_ratio"] = statistics.median(
        (right["wall_s"] - right["ttft_s"]) / (left["wall_s"] - left["ttft_s"])
        for left, right in zip(candidate_solo, control["default"], strict=True)
    )
    log(stage="candidate_solo_default", e2e_speed_ratio=result["solo_median_e2e_speed_ratio"])
    result["default_bursts"] = []
    for index in range(repeats + 1):
        trial = group(client, default)
        result["default_bursts"].append(trial | {"warmup": index == 0})
        require(
            all(exact(left, right) for left, right in zip(trial["requests"], control["default"], strict=True)),
            "production_default_serial_parity",
        )
        require(any(width > 1 for width in trial["forward_steps_by_width"]), "production_default_no_overlap_forwards")
        require(
            any(row["draft_fallback"] == "concurrent_batch" for row in trial["requests"]),
            "production_default_mtp_adapted",
        )
        log(
            stage="production_default_burst",
            index=index,
            aggregate_tok_s=trial["aggregate_tok_s"],
            widths=list(trial["forward_steps_by_width"]),
        )
    result["public_measured_full_width"] = all(
        trial["forward_steps_by_width"].get(WIDTH, 0) > 0 for trial in result["default_bursts"] if not trial["warmup"]
    )

    result["staggered"] = staggered = staggered_defaults(client, default)
    require(
        all(exact(left, right) for left, right in zip(staggered["requests"], control["default"][:4], strict=True)),
        "staggered_default_serial_parity",
    )
    require(
        any(width > 1 for width in staggered["forward_steps_by_width"]),
        "staggered_default_no_overlap_forwards",
    )
    log(stage="staggered_production_default", widths=list(staggered["forward_steps_by_width"]))

    natural = [
        chat(prompt, 96)
        for prompt in (
            "Describe what a harbor pilot checks before boarding a ship in poor visibility.",
            "Explain why groundwater recharge varies between a paved street and an adjacent garden.",
            "Describe how a proofreader might identify dialogue that obscures who is speaking.",
            "Explain how a small telescope can show the phases of Venus over several months.",
        )
    ]
    natural_control = [client.complete(payload) for payload in natural]
    result["natural_text"] = natural_group = group(client, natural)
    require(
        all(exact(left, right) for left, right in zip(natural_group["requests"], natural_control, strict=True)),
        "natural_text_serial_parity",
    )
    require(any(width > 1 for width in natural_group["forward_steps_by_width"]), "natural_text_no_overlap_forwards")

    log(stage="natural_text_production_default", exact_requests=len(natural))

    cold, hit = client.complete(prefix), client.complete(prefix)
    require(
        cold["cached_tokens"] == 0 and hit["cached_tokens"] == control["prefix"][1]["cached_tokens"],
        "production_prefix_hit",
    )
    require(
        all(exact(row, control["prefix"][0]) and row["proposed"] > 0 for row in (cold, hit)),
        "production_prefix_mtp_parity",
    )
    solo_image = client.complete(image, color="red")
    require(exact(solo_image, control["image"]) and solo_image["drafts"] == 0, "solo_image_serial_parity")
    after_image = client.complete(prefix)
    require(after_image["cached_tokens"] == 0 and exact(after_image, cold), "image_invalidates_prefix")

    # Submit more work after the first stream emits. Requests are different lengths,
    # with a disconnect after its first content while the other streams are live.
    first = threading.Event()
    dropped = chat("[disconnect fixture] " + bench.burst_prompts()[5], 550, mtp=False)
    with ThreadPoolExecutor(max_workers=7) as pool:
        lead = pool.submit(client.complete, ragged[0], first_text=first)
        require(first.wait(15), "ragged_first_stream")
        peers = [pool.submit(client.complete, payload) for payload in ragged[1:]]
        dropped_future = pool.submit(client.disconnect, dropped)
        client.wait(lambda status: status["running_requests"] >= 2, "ragged_overlap_admitted")
        queued_image = pool.submit(client.complete, image, color="red")
        client.wait(lambda status: status["queued_requests"] >= 1, "image_waited_for_active_text")
        dropped_future.result()
        rows = [future.result() for future in [lead, *peers]]
        picture = queued_image.result()
    client.wait(lambda status: not status["busy"] and not status["queued_requests"], "ragged_queue_drain")
    require(digest(dropped["messages"][0]["content"]) in client.cancelled, "disconnect_observed_by_desktop")
    require(
        all(exact(left, right) for left, right in zip(rows, control["ragged"], strict=True)), "ragged_serial_parity"
    )
    widths = row_participation(rows)
    require(any(width > 1 for width in widths), "ragged_no_partial_forwards")
    require(
        exact(picture, control["image"]) and picture["drafts"] == 0 and not picture["row_steps"],
        "production_image_parity",
    )
    after_ragged = client.complete(prefix)
    require(after_ragged["cached_tokens"] == 0 and exact(after_ragged, cold), "prefix_survives_ragged_lifecycle")
    fallback_group = group(client, [*fallback, *ragged[2:]])
    require(
        all(
            exact(left, right) and not left["row_steps"]
            for left, right in zip(fallback_group["requests"][:2], control["fallback"], strict=True)
        ),
        "unsupported_batch_options_fallback_parity",
    )
    require(fallback_group["requests"][0]["proposed"] > 0, "explicit_mtp_retained")
    require(fallback_group["requests"][1]["drafts"] == 0, "sampled_mtp0_retained")
    require(
        all(
            exact(left, right)
            for left, right in zip(fallback_group["requests"][2:], control["ragged"][2:], strict=True)
        ),
        "compatible_outputs_during_fallback_parity",
    )
    result.update(
        ragged={"requests": rows, "row_participation": widths, "disconnect_observed": True},
        solo_image=solo_image,
        queued_image=picture,
        prefix=[cold, hit, after_image, after_ragged],
        fallback=fallback_group,
    )


def automatic_context_candidate(client, model):
    default = fixtures()[0][:4]
    control = [client.complete(payload) for payload in default]
    staggered = staggered_defaults(client, default)
    require(
        all(exact(left, right) for left, right in zip(staggered["requests"], control, strict=True)),
        "automatic_context_staggered_serial_parity",
    )
    require(any(width > 1 for width in staggered["forward_steps_by_width"]), "automatic_context_no_overlap_forwards")
    root = Path(__file__).resolve().parents[1]
    sources = ("docs/GENERATION.md", "docs/WORKER_PROTOCOLS.md", "docs/BENCHMARK.md")
    source_text = "\n\n".join((root / name).read_text() for name in sources)
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    offsets = tokenizer.encode(source_text, add_special_tokens=False).offsets
    require(len(offsets) >= 13_000, "long_fixture_source_size")
    text = source_text[: offsets[12_999][1]]
    long = chat(
        text + "\n\nSummarize the generation pipeline and its request isolation in three concise sentences.",
        64,
        mtp=False,
    )
    peer = chat(bench.burst_prompts()[9], 48, mtp=False)
    serial = client.complete(long)
    require(12_000 <= serial["native_input_tokens"] <= 16_000, "long_fixture_native_tokens")
    peer_control = client.complete(peer)
    first = threading.Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        lead = pool.submit(client.complete, long, first_text=first)
        require(first.wait(45), "long_overlap_first_text")
        overlapped_peer = pool.submit(client.complete, peer)
        concurrent = lead.result()
        peer_result = overlapped_peer.result()
    widths = complete_forwards(row_participation([concurrent, peer_result]))
    require(exact(serial, concurrent) and exact(peer_control, peer_result), "long_overlap_serial_parity")
    require(serial["cached_tokens"] == concurrent["cached_tokens"] == 0, "long_overlap_cold_input")
    require(concurrent["native_context_tokens"] == serial["native_context_tokens"], "long_overlap_context_parity")
    require(widths.get(2, 0) > 0, "long_request_did_not_join_batch")
    log(
        stage="production_automatic_long_request",
        prompt_tokens=serial["native_input_tokens"],
        context=serial["native_context_tokens"],
        forward_steps_by_width=widths,
    )
    return {
        "staggered": staggered,
        "long_input": {
            "sources": sources,
            "source_text_sha256": bench.text_digest(text),
            "serial": serial,
            "overlapped": concurrent,
            "peer": peer_result,
            "forward_steps_by_width": widths,
        },
    }


def standard_raw_burst(host, args, report):
    tokenizer, prompts, tokens, _, _ = archive_inputs(args.model, args.standard_run, args.four_slot_receipt)
    for prompt in prompts:
        native = host.worker.request({"operation": "tokenize", "text": prompt})["token_ids"]
        require(native == tokenizer.encode(prompt, add_special_tokens=False).ids, "standard_native_tokenizer_parity")
    context = host.api_context
    status = host.api_status()
    capacity = {key: status.get(key) for key in ("worker_slots", "qwen4_batch_rows", "queue_limit")}
    log(stage="production_raw_ready", **capacity)
    report["raw_standard"] = result = {
        "context_tokens": context,
        "production_readiness": capacity,
        "trials": [],
        "standard_client_sha256": helpers.sha256_file(Path(bench.__file__)),
        "archives": [helpers.sha256_file(root / "manifest.json") for root in args.standard_run],
        "four_slot_receipt_sha256": helpers.sha256_file(args.four_slot_receipt),
    }
    host.api_queue_limit = max(host.api_queue_limit, WIDTH)
    lock = threading.Lock()
    rows = {}

    class Dispatcher:
        def request(self, payload, on_delta=None):
            if payload["operation"] == "tokenize":
                ids = tokenizer.encode(payload["text"], add_special_tokens=False).ids
                return {"token_ids": ids, "token_count": len(ids)}
            require(
                payload["operation"] == "generate"
                and payload["max_new_tokens"] == CAP
                and payload["stream"]
                and payload["mtp_drafts"] == 0
                and payload["sampling"] == {"mode": "greedy"}
                and payload["context_tokens"] == context
                and not payload.get("cache_scope"),
                "standard_raw_policy",
            )
            ids = payload["input_token_ids"]
            index, expected_ids, expected_output = tokens[bench.ids_digest(ids)]
            require(ids == expected_ids, "standard_raw_input_parity")
            cancelled = threading.Event()
            with host.lock:
                lane = host.reserve_api_request(host.epoch, host.active_model, cancelled, text=True, maximum=CAP)
            try:
                reply = lane.request(payload, on_delta=on_delta, cancelled=cancelled)
            finally:
                with host.lock:
                    host.release_api_request()
            observed = native_fingerprint(reply)
            with lock:
                require(index not in rows, "duplicate_standard_raw_result")
                rows[index] = observed | {"archived_output_match": observed["ids_sha256"] == expected_output}
            return reply

    class Receipts(bench.Receipts):
        def write(self, kind, row):
            if kind != "burst":
                return super().write(kind, row)
            with lock:
                require(set(rows) == set(range(WIDTH)), "incomplete_standard_raw_results")
                native = [rows[index] for index in range(WIDTH)]
                rows.clear()
            widths = complete_forwards(row_participation(native))
            result["trials"].append(row | {"native": native, "forward_steps_by_width": widths})
            require(
                row["valid"] and all(item["archived_output_match"] for item in native), "standard_raw_serial_parity"
            )
            require(
                all(item["cached_tokens"] == item["drafts"] == item["proposed"] == 0 for item in native),
                "standard_raw_cold_mtp0",
            )
            log(
                stage="standard_raw_burst",
                warmup=row["warmup"],
                aggregate_tok_s=row["aggregate_tok_s"],
                forward_steps_by_width=widths,
            )
            super().write(kind, row)

    directory = args.output.with_suffix("")
    directory.mkdir(mode=0o700)
    receipts = Receipts(directory)
    with bench.Gateway(
        Dispatcher(),
        receipts=receipts,
        burst_mode=True,
        cache=False,
        renderer=None,
        stream_factory=None,
        parse_reply=None,
        model_id=MODEL_ID,
        min_context=context,
        max_context=context,
        burst_context=context,
        vocab_size=host.api_vocab,
    ) as gateway:
        thread = threading.Thread(target=gateway.serve_forever, daemon=True)
        thread.start()
        try:
            bench.burst(
                gateway.server_port, MODEL_ID, receipts, warmups=1, repeats=args.repeats, native_decode_metric=False
            )
        finally:
            gateway.shutdown()
            thread.join(timeout=5)
    status = host.api_status()
    require(not status["busy"] and not status["queued_requests"], "standard_raw_queue_drain")
    result["measured_full_width"] = all(
        trial["forward_steps_by_width"].get(WIDTH, 0) > 0 for trial in result["trials"] if not trial["warmup"]
    )


@contextlib.contextmanager
def desktop_session(args, context, *, serial=False, measurements=None):
    env = {"STARK_GENERATION_SLOTS": "1"} if serial else {}
    with (
        bench.scoped_environ(env, ("STARK_GENERATION_SLOTS",)),
        tempfile.TemporaryDirectory(prefix="desktop-qwen4-", dir=args.output.parent) as path,
        open(os.devnull, "w") as quiet,
    ):
        state = Path(path)
        registry = [
            {
                "id": MODEL_ID,
                "name": MODEL_ID,
                "path": str(args.model),
                "source": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
                "artifact_mode": "vision-language",
            }
        ]
        (state / "models.json").write_text(json.dumps(registry))
        host = Desktop(args.worker, state, output=quiet, timeout=240)
        if measurements is not None:
            report_memory = host.report_gpu_memory

            def observe_memory(epoch, identifier, mode, source, amount):
                if type(amount) is int:
                    peak = measurements.get("metal_allocation_bytes_sampled_peak", 0)
                    measurements["metal_allocation_bytes_sampled_peak"] = max(peak, amount)
                report_memory(epoch, identifier, mode, source, amount)

            host.report_gpu_memory = observe_memory
        try:
            host.run(host.epoch, MODEL_ID, guided_context=context)
            require(host.api_maximum >= CAP, "desktop_generation_admission")
            if context is None:
                require(host.api_context >= CONTEXT, "desktop_automatic_context")
            else:
                require(host.api_context == context, "desktop_matched_context")
            require(host.worker.image_input["artifact_sha256"] == ARTIFACT_SHA, "desktop_artifact_identity")
            if measurements is not None:
                measurements["before_scoring"] = hardware_activity()
            yield host
        finally:
            if measurements is not None:
                measurements["after_scoring"] = hardware_activity()
            host.stop(quiet=True)
            if host.api is not None:
                host.api.close()


def readiness(client):
    status = client.health()
    require(
        status["model_loaded"] and status["capabilities"]["images"] and status["defaults"]["mtp"],
        "production_image_loaded_mtp_default",
    )
    admission = {
        key: status.get(key) for key in ("worker_slots", "qwen4_batch_rows", "queue_limit", "image_verification")
    }
    return admission | {
        "api_context_tokens": client.host.api_context,
        "playground_context_tokens": client.host.context,
        "primary_context_limit": client.host.context_limit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--idle-resident-worker", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--standard-run", type=Path, action="append")
    parser.add_argument("--four-slot-receipt", type=Path)
    controls = parser.add_mutually_exclusive_group(required=True)
    controls.add_argument("--control", action="store_true")
    controls.add_argument("--control-receipt", type=Path)
    controls.add_argument("--raw-only", action="store_true")
    controls.add_argument("--auto-only", action="store_true")
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    args.worker = args.worker.resolve(strict=True)
    args.output = args.output.resolve()
    require(not args.output.exists(), "output_exists")
    require(helpers.sha256_file(args.model / "tokenizer.json") == TOKENIZER_SHA, "tokenizer_identity")
    require(args.repeats >= 1, "repeats_required")
    require(not args.raw_only or (args.standard_run and args.four_slot_receipt), "standard_raw_archives_required")
    desktop_source = Path(Desktop.__dict__["infer"].__code__.co_filename)
    model_config = json.loads((args.model / "config.json").read_bytes())
    report = {
        "status": "failed",
        "started_utc": bench.now_utc(),
        "worker_sha256": helpers.sha256_file(args.worker),
        "artifact_sha256": ARTIFACT_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "declared_context_tokens": model_config["text_config"]["max_position_embeddings"],
        "runner_sha256": helpers.sha256_file(Path(__file__)),
        "desktop_sha256": helpers.sha256_file(desktop_source),
        "host_source_sha256": {
            name: helpers.sha256_file(desktop_source.with_name(name))
            for name in ("desktop.py", "chat.py", "local_api.py")
        },
        "context_tokens": None if args.auto_only else 2048 if args.raw_only else CONTEXT,
        "http_route": "/v1/completions (standard benchmark adapter)" if args.raw_only else "/v1/chat/completions",
    }
    began = time.time()
    quiet = QuietHost(args.idle_resident_worker)
    try:
        with shared_gpu_lock(args.lock), bench.caffeinated() as caffeinated, helpers.scrubbed_environment(True):
            report["caffeinated"] = caffeinated
            report["host_before"] = bench.host_snapshot() | quiet.observe() | hardware_activity()
            bench.require_timing_host(report["host_before"])
            quiet.validate(report["host_before"])
            if args.control:
                with desktop_session(args, CONTEXT, serial=True) as host:
                    client = ChatClient(host)
                    report["serial_readiness"] = readiness(client)
                    require(report["serial_readiness"]["worker_slots"] == 1, "forced_single_slot_control")
                    report["serial"] = serial_controls(client)
                with desktop_session(args, CONTEXT) as host:
                    report["incumbent_default_queue_limit"] = host.api_queue_limit
                    host.api_queue_limit = max(host.api_queue_limit, WIDTH)
                    client = ChatClient(host)
                    report["incumbent_readiness"] = readiness(client)
                    require(report["incumbent_readiness"]["worker_slots"] == 4, "incumbent_four_slots")
                    default = fixtures()[0]
                    report["incumbent_bursts"] = []
                    for index in range(args.repeats + 1):
                        trial = group(client, default)
                        report["incumbent_bursts"].append(trial | {"warmup": index == 0})
                        require(
                            all(
                                exact(left, right)
                                for left, right in zip(trial["requests"], report["serial"]["default"], strict=True)
                            ),
                            "incumbent_four_slot_serial_parity",
                        )
                        log(stage="incumbent_burst", index=index, aggregate_tok_s=trial["aggregate_tok_s"])
            elif args.raw_only:
                report["scoring_host"] = measurements = {}
                with desktop_session(args, 2048, measurements=measurements) as host:
                    standard_raw_burst(host, args, report)
            elif args.auto_only:
                report["scoring_host"] = measurements = {}
                with desktop_session(args, None, measurements=measurements) as host:
                    client = ChatClient(host)
                    report["production_readiness"] = readiness(client)
                    report["context_tokens"] = host.api_context
                    log(stage="production_automatic_ready", **report["production_readiness"])
                    report["automatic_context"] = automatic_context_candidate(client, args.model)
            else:
                control = json.loads(args.control_receipt.read_bytes())
                require(
                    control["status"] == "complete"
                    and control["artifact_sha256"] == ARTIFACT_SHA
                    and control["context_tokens"] == CONTEXT,
                    "matching_serial_control_receipt",
                )
                report["control_receipt_sha256"] = helpers.sha256_file(args.control_receipt)
                report["scoring_host"] = measurements = {}
                with desktop_session(args, CONTEXT, measurements=measurements) as host:
                    client = ChatClient(host)
                    report["production_readiness"] = readiness(client)
                    log(stage="production_chat_ready", **report["production_readiness"])
                    public_candidate(client, control["serial"], args.repeats, report)
            report["host_after"] = bench.host_snapshot() | quiet.observe() | hardware_activity()
            quiet.validate(report["host_after"])
            report["sleep"] = bench.sleep_events(began, time.time())
            require(report["sleep"]["sleep_events"] == 0, "host_sleep_check")
            if args.raw_only:
                require(report["raw_standard"]["measured_full_width"], "standard_raw_no_full_width_forwards")
            if args.control_receipt:
                require(report["public_measured_full_width"], "production_default_no_full_width_forwards")
            report["status"] = "complete"
    except Exception as error:
        report["failure"] = safe_failure(error)
    finally:
        report["ended_utc"] = bench.now_utc()
        with args.output.open("x") as output:
            json.dump(report, output, sort_keys=True, indent=2, allow_nan=False)
            output.write("\n")
    log(stage=report["status"], failure=report.get("failure"), receipt_sha256=helpers.sha256_file(args.output))
    return int(report["status"] != "complete")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        raise SystemExit(main())
    except Exception as error:
        log(stage="failed", failure=safe_failure(error))
        raise SystemExit(1) from None

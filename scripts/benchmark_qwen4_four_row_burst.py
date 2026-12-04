"""Run only the archived Qwen4 raw streaming HTTP burst at four or sixteen rows."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import queue
import re
import statistics
import subprocess
import threading
import time
from pathlib import Path

import benchmark_lily_fixed_corpus as helpers
import benchmark_standard as bench
from tokenizers import Tokenizer

FOUR_SLOT_SHA = "44d58d133540445b4bce7aa1e1fc72400283f1355d1619a77f2181b94d61c751"
FOUR_ROW_SHA = "157f24e8372eb27f13bec467c5e7fb5690b90e2465ad20d3df9faeeb76d59781"
BENCH_SHA = "d9ae95289204a8f1a65debdd56787e0a5005652554f769c3400af97d0f95cb3f"
TOKENIZER_SHA = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
ARTIFACT_SHA = "7b70b5c74947e9500a2cbb0327634ce26955a7d28ac7308409948c959cd917eb"
ARCHIVED_PAIRS_SHA = "38630b33706f9bf3e2982b2889e6957d5847aee250b7057918ce87844eca0c8b"
WIDTH = bench.BURST_WIDTH
CAP = bench.BURST_CAP
CONTEXT = 2048


def require(value, code):
    if not value:
        raise RuntimeError(code)


def log(**fields):
    print(json.dumps(fields, sort_keys=True), flush=True)


def safe_failure(error):
    if isinstance(error, (RuntimeError, bench.BenchError)):
        code = str(error)
        if re.fullmatch(r"[a-z][a-z0-9_]{0,79}", code):
            return code
    return type(error).__name__


def archive_inputs(model, standard_runs, four_slot_path):
    require(
        helpers.sha256_file(Path(bench.__file__)) == BENCH_SHA,
        "standard_client_identity",
    )
    require(
        helpers.sha256_file(four_slot_path) == FOUR_SLOT_SHA,
        "four_slot_archive_identity",
    )
    tokenizer_path = model / "tokenizer.json"
    require(helpers.sha256_file(tokenizer_path) == TOKENIZER_SHA, "tokenizer_identity")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    official_tokens = {}
    previous = {}
    for label in ("stark-oq4e-mtp", "mlxvlm-oq4e-mtp"):
        prior = []
        for run in standard_runs:
            folder = run / label
            prior.extend(
                row
                for row in bench.read_jsonl(folder / "burst.jsonl")
                if not row["warmup"]
            )
            if label != "stark-oq4e-mtp":
                continue
            for row in bench.read_jsonl(folder / "native.jsonl"):
                if row.get("event") == "native_generation" and row.get("cap") == CAP:
                    digest = row["input_ids_le_u32_sha256"]
                    value = (row["input_tokens"], row["output_ids_le_u32_sha256"])
                    require(
                        official_tokens.setdefault(digest, value) == value,
                        "archived_serial_output_consistency",
                    )
        require(
            len(prior) == 3
            and all(
                row["valid"] and row["total_generated_tokens"] == WIDTH * CAP
                for row in prior
            ),
            "archived_standard_trial_validity",
        )
        previous[label] = prior
    prompts = bench.burst_prompts()
    tokens = {}
    for slot, prompt in enumerate(prompts):
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        digest = bench.ids_digest(ids)
        count, output = official_tokens[digest]
        require(count == len(ids), "archived_serial_prompt_count")
        for prior in previous.values():
            require(
                all(
                    row["requests"][slot]["input_utf8_sha256"]
                    == bench.text_digest(prompt)
                    and row["requests"][slot]["prompt_tokens"] == len(ids)
                    for row in prior
                ),
                "archived_prompt_identity",
            )
        tokens[digest] = (slot, ids, output)
    require(len(tokens) == len(official_tokens) == WIDTH, "archived_prompt_count")
    pairs = sorted((sha, row[2]) for sha, row in tokens.items())
    pairs_sha = hashlib.sha256(
        json.dumps(pairs, separators=(",", ":")).encode()
    ).hexdigest()
    require(pairs_sha == ARCHIVED_PAIRS_SHA, "archived_prompt_output_pair_identity")
    four_slot = json.loads(four_slot_path.read_text())
    previous["stark-production-four-slots"] = [
        t for t in four_slot["trials"] if not t["warmup"]
    ]
    require(len(previous["stark-production-four-slots"]) == 3, "four_slot_trial_count")
    four_outputs = {}
    for trial in previous["stark-production-four-slots"]:
        require(
            trial["valid"] and trial["total_generated_tokens"] == WIDTH * CAP,
            "four_slot_trial_valid",
        )
        outputs = trial["native_slots"]["requests"]
        require(
            len(outputs) == WIDTH
            and len({row["input_ids_sha256"] for row in outputs}) == WIDTH,
            "four_slot_input_count",
        )
        for row in outputs:
            sha = row["input_ids_sha256"]
            assert_row = tokens[sha]
            require(
                row["request_slot"] == assert_row[0]
                and row["prompt_tokens"] == len(assert_row[1]),
                "four_slot_input_identity",
            )
            output = row["output_ids_sha256"]
            require(
                four_outputs.setdefault(sha, output) == output,
                "four_slot_output_consistency",
            )
            require(
                output == assert_row[2],
                "archived_serial_and_four_slot_output_consistency",
            )
    return tokenizer, prompts, tokens, four_outputs, previous


def archive_four_row(path, tokens):
    require(helpers.sha256_file(path) == FOUR_ROW_SHA, "four_row_archive_identity")
    report = json.loads(path.read_text())
    trials = [trial for trial in report["trials"] if not trial["warmup"]]
    require(report["status"] == "complete" and len(trials) == 3, "four_row_trial_count")
    outputs = {}
    for trial in trials:
        require(
            trial["valid"]
            and trial["all_exact"]
            and trial["total_generated_tokens"] == WIDTH * CAP
            and trial["native_forwards"]["forward_count_by_rows"]
            == [0, 0, 0, 0, WIDTH // 4 * (CAP - 1)],
            "four_row_trial_validity",
        )
        by_input = {
            row["input_ids_le_u32_sha256"]: row for row in trial["native_requests"]
        }
        require(
            len(trial["native_requests"]) == WIDTH and by_input.keys() == tokens.keys(),
            "four_row_input_count",
        )
        for digest, (slot, ids, expected) in tokens.items():
            row = by_input[digest]
            require(
                row["request_slot"] == slot
                and row["input_tokens"] == len(ids)
                and row["output_tokens"] == CAP
                and row["output_ids_le_u32_sha256"] == expected,
                "archived_serial_and_four_row_output_consistency",
            )
            outputs[digest] = row["output_ids_le_u32_sha256"]
    return outputs, trials


@contextlib.contextmanager
def shared_gpu_lock(path):
    # Hold the archived lock's inode without modifying the primary checkout.
    with path.open("r") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise bench.BenchError("benchmark_lock_held") from None
        yield
        current, locked = path.stat(), os.fstat(handle.fileno())
        require(
            (current.st_dev, current.st_ino) == (locked.st_dev, locked.st_ino),
            "benchmark_lock_replaced",
        )


def cpu_seconds(stamp):
    result = 0.0
    for part in stamp.split(":"):
        result = 60 * result + float(part)
    return result


class QuietHost:
    """Allow the already-installed worker only while its PID and CPU time stay idle."""

    def __init__(self, resident_worker_path):
        self.resident_worker_path = resident_worker_path
        self.previous = None

    def observe(self, own_worker=None):
        table = bench.run_text(
            ["/bin/ps", "-axo", "pid=,state=,time=,%cpu=,rss=,comm="]
        )
        require(table is not None, "process_activity_unavailable")
        competing = set()
        resident = []
        worker_rss = None
        for line in table.splitlines():
            fields = line.split(None, 5)
            if len(fields) != 6 or not fields[0].isdigit():
                continue
            pid, state, cpu_time, cpu_pct, rss, command = fields
            if int(pid) == own_worker:
                worker_rss = int(rss)
                continue
            if Path(command) == self.resident_worker_path:
                resident.append(
                    {
                        "pid": int(pid),
                        "state": state,
                        "cpu_s": cpu_seconds(cpu_time),
                        "cpu_pct": float(cpu_pct),
                        "rss_kib": int(rss),
                    }
                )
                continue
            if (name := Path(command).name) in bench.COMPETING_PROCESSES:
                competing.add(name)
        return {
            "competing_processes": sorted(competing),
            "installed_playground": resident,
            "benchmark_worker_rss_kib": worker_rss,
        }

    def validate(self, observation):
        require(not observation["competing_processes"], "competing_processes_running")
        resident = observation["installed_playground"]
        require(len(resident) <= 1, "multiple_installed_workers")
        for row in resident:
            require(
                row["cpu_pct"] <= 0.3 and row["state"][0] in "SI",
                "installed_playground_busy",
            )
        if self.previous is not None:
            require(
                [row["pid"] for row in self.previous]
                == [row["pid"] for row in resident],
                "installed_playground_changed",
            )
            for before, after in zip(self.previous, resident):
                require(
                    after["cpu_s"] - before["cpu_s"] <= 0.15,
                    "installed_playground_active",
                )
        self.previous = resident


def hardware_activity():
    pressure = bench.run_text(["/usr/bin/memory_pressure", "-Q"]) or ""
    gpu = (
        bench.run_text(["/usr/sbin/ioreg", "-r", "-d", "1", "-c", "AGXAccelerator"])
        or ""
    )
    vm = bench.run_text(["/usr/bin/vm_stat"]) or ""
    free = re.search(r"System-wide memory free percentage: ([0-9]+)%", pressure)
    utilization = re.search(r'"Device Utilization %"=([0-9]+)', gpu)
    page_counts = dict(
        re.findall(r"^(Pageouts|Swapouts|Swapins):\s+(\d+)\.", vm, re.MULTILINE)
    )
    return {
        "memory_pressure_free_percent": int(free[1]) if free else None,
        "gpu_utilization_percent": int(utilization[1]) if utilization else None,
        "vm_page_counts": {
            key.lower(): int(value) for key, value in page_counts.items()
        },
    }


class NativeWorker:
    def __init__(self, binary, model, rows):
        command = [str(binary), "--model-path", str(model), "--validation-qwen4-batch"]
        if rows == 16:
            command.extend(["--validation-qwen4-batch-rows", str(rows)])
        memory_in, memory_out = os.pipe()
        try:
            os.set_blocking(memory_out, False)
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=bench.client_env() | {"STARK_GPU_MEMORY_FD": str(memory_out)},
                pass_fds=(memory_out,),
            )
        except OSError:
            os.close(memory_in)
            raise
        finally:
            os.close(memory_out)
        self.memory_samples = []
        self.memory_reader = threading.Thread(
            target=self.read_memory,
            args=(memory_in,),
            name="native-memory",
            daemon=True,
        )
        self.memory_reader.start()
        self.events = queue.Queue()
        self.reader = threading.Thread(
            target=self.read_stdout, name="native-pipe", daemon=True
        )
        self.reader.start()

    def read_memory(self, descriptor):
        with os.fdopen(descriptor, "rb") as stream:
            for line in stream:
                try:
                    size = json.loads(line).get("gpu_memory_bytes")
                except (AttributeError, ValueError):
                    continue
                if type(size) is int and size > 0:
                    self.memory_samples.append(size)

    def read_stdout(self):
        try:
            for line in self.process.stdout:
                self.events.put(json.loads(line))
        except (OSError, UnicodeError, ValueError):
            self.events.put(RuntimeError("native_protocol_decode_error"))
        finally:
            self.events.put(RuntimeError("native_worker_closed"))

    def receive(self, timeout=240):
        try:
            event = self.events.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError("native_worker_timeout") from None
        if isinstance(event, RuntimeError):
            raise event
        require(isinstance(event, dict), "native_protocol_shape")
        if event.get("error"):
            code = event["error"]
            if isinstance(code, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,79}", code):
                raise RuntimeError(code)
            raise RuntimeError("native_worker_error")
        return event

    def send(self, request):
        self.process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
        self.process.stdin.flush()

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.reader.join(timeout=2)
        self.memory_reader.join(timeout=2)
        self.process.stdin.close()
        self.process.stdout.close()


class BurstDispatcher:
    prefix_cache = False

    def __init__(self, worker, tokenizer, tokens, archived_outputs, rows):
        self.worker = worker
        self.tokenizer = tokenizer
        self.tokens = tokens
        self.archived_outputs = archived_outputs
        self.rows = rows
        self.lock = threading.Lock()
        self.pending = {}
        self.finished_batches = queue.Queue()
        self.failures = set()

    def add_failure(self, error):
        with self.lock:
            self.failures.add(safe_failure(error))

    def request(self, request, on_delta=None):
        if request.get("operation") == "tokenize":
            ids = self.tokenizer.encode(request["text"], add_special_tokens=False).ids
            return {"token_ids": ids, "token_count": len(ids)}
        try:
            return self.generate(request, on_delta)
        except Exception as error:  # noqa: BLE001 - reduce boundary failures to fixed codes
            self.add_failure(error)
            return {"error": safe_failure(error)}

    def generate(self, request, on_delta):
        require(
            request.get("operation") == "generate"
            and request.get("stream") is True
            and on_delta is not None
            and request.get("context_tokens") == CONTEXT
            and request.get("max_new_tokens") == CAP
            and request.get("sampling") == {"mode": "greedy"}
            and request.get("mtp_drafts") == 0
            and request.get("seed") == 0
            and "cache_scope" not in request
            and "stop" not in request,
            "burst_policy",
        )
        ids = request["input_token_ids"]
        digest = bench.ids_digest(ids)
        slot, expected_ids, serial_output = self.tokens[digest]
        require(ids == expected_ids, "http_prompt_ids")
        events = queue.Queue()
        entry = {"id": slot, "tokens": ids, "max_tokens": CAP}
        with self.lock:
            require(slot not in self.pending, "duplicate_http_prompt")
            self.pending[slot] = (entry, events)
            if len(self.pending) == WIDTH:
                batch, self.pending = self.pending, {}
                threading.Thread(
                    target=self.submit, args=(batch,), name="burst-worker", daemon=True
                ).start()
        deltas = 0
        while True:
            try:
                event = events.get(timeout=240)
            except queue.Empty:
                raise RuntimeError("http_dispatch_timeout") from None
            if isinstance(event, Exception):
                raise event
            if "delta" in event:
                delta = event["delta"]
                require(isinstance(delta, str) and delta, "native_empty_stream_delta")
                on_delta(delta)
                deltas += 1
                continue
            output = event["token_sha256"]
            count = event["token_count"]
            finish = event["finish_reason"]
            require(
                isinstance(output, str)
                and re.fullmatch(r"[a-f0-9]{64}", output)
                and type(count) is int
                and 0 <= count <= CAP
                and finish in {"length", "stop"},
                "native_generation_accounting",
            )
            require(deltas > 0, "native_stream_has_no_text")
            output_matches = {"serial": output == serial_output}
            output_matches.update(
                (name, output == hashes[digest])
                for name, hashes in self.archived_outputs.items()
            )
            return {
                "request_slot": slot,
                "input_tokens": len(ids),
                "output_tokens": count,
                "sampled_tokens": count,
                "finish_reason": finish,
                "reused_input_tokens": 0,
                "mtp": {
                    "enabled": False,
                    "drafts": 0,
                    "stats": {"proposed": 0, "accepted": 0},
                },
                "output_ids_sha256": output,
                "output_hash_matches": output_matches,
                "native_delta_count": deltas,
                "native_stop_token_present": event.get("stop_token_id") is not None,
            }

    def submit(self, batch):
        try:
            self.worker.send({"requests": [entry for entry, _ in batch.values()]})
            finished = set()
            while True:
                event = self.worker.receive()
                if "id" not in event:
                    counts = event.get("batch_steps_by_rows")
                    require(
                        event.get("done") is True
                        and len(finished) == WIDTH
                        and isinstance(counts, list)
                        and len(counts) == self.rows + 1
                        and counts[0] == 0
                        and all(type(count) is int and count >= 0 for count in counts),
                        "native_batch_forward_accounting",
                    )
                    self.finished_batches.put(
                        {
                            "forward_count_by_rows": counts,
                            "full_width_forwards": counts[self.rows],
                            "forward_rows_total": sum(
                                i * n for i, n in enumerate(counts)
                            ),
                            "prefill_seconds": event.get("prefill_seconds"),
                            "decode_seconds": event.get("decode_seconds"),
                        }
                    )
                    return
                slot = event["id"]
                require(
                    type(slot) is int and slot in batch and slot not in finished,
                    "native_unexpected_stream_id",
                )
                if event.get("done") is True:
                    finished.add(slot)
                else:
                    require("delta" in event, "native_unexpected_stream_event")
                batch[slot][1].put(event)
        except Exception as error:  # noqa: BLE001 - unblock all waiting streams on failure
            self.add_failure(error)
            self.finished_batches.put(error)
            for _, events in batch.values():
                events.put(error)


class BurstGateway(bench.Gateway):
    def record_generation(
        self, surface, reply, ids, cap, requested, engine_mtp, context
    ):
        # The worker hashes token IDs itself. Preserve the standard HTTP events
        # and usage while keeping raw outputs and token vectors out of receipts.
        self.receipts.native_generation(
            {
                "request_slot": reply["request_slot"],
                "surface": surface,
                "input_tokens": len(ids),
                "input_ids_le_u32_sha256": bench.ids_digest(ids),
                "output_tokens": reply["output_tokens"],
                "output_ids_le_u32_sha256": reply["output_ids_sha256"],
                "cached_tokens": reply["reused_input_tokens"],
                "cap": cap,
                "drafts_requested": requested,
                "engine_mtp": engine_mtp,
                "context": context,
                "finish_reason": reply["finish_reason"],
                "native_delta_count": reply["native_delta_count"],
                "native_stop_token_present": reply["native_stop_token_present"],
                **{
                    f"archived_{name}_output_match": match
                    for name, match in reply["output_hash_matches"].items()
                },
            }
        )


class BurstReceipts(bench.Receipts):
    def __init__(self, directory, dispatcher, host):
        super().__init__(directory)
        self.dispatcher = dispatcher
        self.host = host
        self.rows = []
        self.trials = []
        self.memory_sample_cursor = len(dispatcher.worker.memory_samples)

    def native_generation(self, row):
        with self.lock:
            self.rows.append(row)
        super().write("native", row)

    def write(self, kind, row):
        if kind == "burst":
            with self.lock:
                rows, self.rows = self.rows, []
            require(
                len(rows) == WIDTH and len({r["request_slot"] for r in rows}) == WIDTH,
                "http_native_stream_count",
            )
            try:
                forwards = self.dispatcher.finished_batches.get(timeout=10)
            except queue.Empty:
                raise RuntimeError("native_batch_aggregate_timeout") from None
            if isinstance(forwards, Exception):
                raise forwards
            matches = {
                key: sum(r[f"archived_{key}_output_match"] for r in rows)
                for key in ("serial", *self.dispatcher.archived_outputs)
            }
            batch_rows = self.dispatcher.rows
            expected_steps = WIDTH // batch_rows * (CAP - 1)
            native = sorted(rows, key=lambda r: r["request_slot"])
            worker_pid = self.dispatcher.worker.process.pid
            observation = self.host.observe(own_worker=worker_pid) | hardware_activity()
            memory_samples = self.dispatcher.worker.memory_samples[
                self.memory_sample_cursor :
            ]
            self.memory_sample_cursor += len(memory_samples)
            observation["metal_allocation_bytes_sampled_peak"] = max(
                memory_samples, default=None
            )
            observation["metal_allocation_sample_count"] = len(memory_samples)
            row = {
                **row,
                "native_prefill_request_seconds_sum": None,
                "native_decode_request_seconds_sum": None,
                "native_forwards": forwards,
                "native_requests": native,
                "output_hash_matches": matches,
                "host_activity": observation,
                "all_exact": bool(
                    row["valid"]
                    and min(matches.values()) == WIDTH
                    and forwards["forward_count_by_rows"]
                    == [0] * batch_rows + [expected_steps]
                ),
            }
            self.trials.append(row)
            super().write(kind, row)
            log(
                stage="trial",
                warmup=row["warmup"],
                protocol_valid=row["valid"],
                all_exact=row["all_exact"],
                tok_s=row["aggregate_tok_s"],
                wall_s=row["wall_s"],
                full_width_forwards=forwards["full_width_forwards"],
                output_hash_matches=matches,
            )
            self.host.validate(observation)
            return
        super().write(kind, row)


def totals(rows):
    return {
        field: {
            "median": statistics.median(r[field] for r in rows),
            "min": min(r[field] for r in rows),
            "max": max(r[field] for r in rows),
            "n": len(rows),
        }
        for field in ("aggregate_tok_s", "wall_s")
    }


def verify_ready(worker, tokenizer, prompts, rows):
    ready = worker.receive()
    fields = {
        "ready": True,
        "batch_rows": rows,
        "context_tokens": CONTEXT,
        "vision_profile": "qwen4-retained-bf16-vision-v1",
        "image_artifact_sha256": ARTIFACT_SHA,
        "mtp_drafts": 0,
        "prefix_cache": False,
    }
    if rows == 16:
        fields["mtp_weights_resident"] = True
    require(
        all(ready.get(key) == value for key, value in fields.items()),
        "native_readiness_mismatch",
    )
    for prompt in prompts:
        worker.send({"operation": "tokenize", "text": prompt})
        tokenized = worker.receive()
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        require(
            tokenized.get("token_ids") == ids
            and tokenized.get("token_count") == len(ids),
            "native_input_ids_mismatch",
        )
    return fields | {"cpu_tokenizer_verified_prompts": len(prompts)}


def run(args):
    output = args.output.resolve()
    model = args.model.resolve(strict=True)
    tokenizer, prompts, tokens, four_outputs, previous = archive_inputs(
        model, args.standard_run, args.four_slot_receipt
    )
    archived_outputs = {"four_slot": four_outputs}
    require(args.rows != 16 or args.four_row_receipt, "four_row_receipt_required")
    if args.four_row_receipt:
        four_row_outputs, trials = archive_four_row(args.four_row_receipt, tokens)
        archived_outputs["four_row"] = four_row_outputs
        previous["stark-experimental-four-row"] = trials
    if args.check_inputs:
        log(
            stage="inputs_checked",
            prompt_count=len(tokens),
            archive_runs={key: len(value) for key, value in previous.items()},
        )
        return 0
    require(not output.exists(), "output_exists")
    binary = args.worker.resolve(strict=True)
    report = {
        "status": "failed",
        "worker_sha256": helpers.sha256_file(binary),
        "runner_sha256": helpers.sha256_file(Path(__file__)),
        "standard_client_sha256": BENCH_SHA,
        "artifact_sha256": ARTIFACT_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "archived_four_slot_receipt_sha256": FOUR_SLOT_SHA,
        "archived_four_row_receipt_sha256": FOUR_ROW_SHA
        if args.four_row_receipt
        else None,
        "archived_prompt_output_pair_sha256": ARCHIVED_PAIRS_SHA,
        "archived_standard_manifest_sha256": [
            helpers.sha256_file(root / "manifest.json") for root in args.standard_run
        ],
        "context_tokens": CONTEXT,
        "batch_rows": args.rows,
        "streams": WIDTH,
        "cap": CAP,
        "http_transport": "standard benchmark client, raw completions SSE, timed local CPU tokenization and HTTP streaming",
        "scheduler": "private validation gateway gathers 16 FIFO arrivals into one native worker submission",
        "started_utc": bench.now_utc(),
        "trials": [],
        "archives": {key: totals(value) for key, value in previous.items()},
    }
    quiet_host = QuietHost(args.idle_resident_worker)
    began = time.time()
    dispatcher = None
    try:
        with (
            shared_gpu_lock(args.lock),
            bench.caffeinated() as caffeinated,
            helpers.scrubbed_environment(True),
        ):
            report["caffeinated"] = caffeinated
            report["host_before"] = bench.host_snapshot()
            report["host_before"].update(quiet_host.observe())
            report["host_before"].update(hardware_activity())
            bench.require_timing_host(report["host_before"])
            quiet_host.validate(report["host_before"])
            require(
                report["host_before"]["process_thermal_state"] in (0, 1),
                "host_thermal_state",
            )
            require(
                report["host_before"]["gpu_utilization_percent"] is not None
                and report["host_before"]["gpu_utilization_percent"] <= 20,
                "host_gpu_busy",
            )
            worker = NativeWorker(binary, model, args.rows)
            try:
                report["runtime"] = verify_ready(worker, tokenizer, prompts, args.rows)
                report["host_ready"] = (
                    quiet_host.observe(own_worker=worker.process.pid)
                    | hardware_activity()
                )
                report["host_ready"]["metal_allocation_bytes_last_sample"] = next(
                    reversed(worker.memory_samples), None
                )
                quiet_host.validate(report["host_ready"])
                dispatcher = BurstDispatcher(
                    worker, tokenizer, tokens, archived_outputs, args.rows
                )
                receipts = BurstReceipts(output.with_suffix(""), dispatcher, quiet_host)
                report["trials"] = receipts.trials
                model_id = "qwen4-35b-a3b-oq4e-mtp"
                with BurstGateway(
                    dispatcher,
                    receipts=receipts,
                    burst_mode=True,
                    cache=False,
                    renderer=None,
                    stream_factory=None,
                    parse_reply=None,
                    model_id=model_id,
                    min_context=CONTEXT,
                    max_context=CONTEXT,
                    burst_context=CONTEXT,
                    vocab_size=bench.model_vocab(model, 248320),
                ) as gateway:
                    serving = threading.Thread(
                        target=gateway.serve_forever, name="benchmark-http", daemon=True
                    )
                    serving.start()
                    log(
                        stage="ready",
                        rows=args.rows,
                        context=CONTEXT,
                        resident_playground=bool(quiet_host.previous),
                    )
                    try:
                        bench.burst(
                            gateway.server_port,
                            model_id,
                            receipts,
                            warmups=1,
                            repeats=3,
                        )
                    finally:
                        gateway.shutdown()
                        serving.join(timeout=5)
            finally:
                worker.close()
                report["metal_allocation_bytes_sampled_peak"] = max(
                    worker.memory_samples, default=None
                )
            report["host_after"] = bench.host_snapshot()
            report["host_after"].update(quiet_host.observe())
            report["host_after"].update(hardware_activity())
            bench.require_timing_host(report["host_after"])
            quiet_host.validate(report["host_after"])
            require(
                report["host_after"]["process_thermal_state"] in (0, 1),
                "host_thermal_state",
            )
            report["sleep"] = bench.sleep_events(began, time.time())
            require(report["sleep"]["sleep_events"] == 0, "host_sleep_check")
            before = report["host_ready"]["vm_page_counts"]
            after = report["host_after"]["vm_page_counts"]
            require(
                set(before) == set(after) == {"pageouts", "swapins", "swapouts"},
                "host_paging_check",
            )
            report["scoring_vm_page_deltas"] = {
                key: after[key] - before[key] for key in before
            }
            require(
                report["scoring_vm_page_deltas"]["pageouts"] == 0
                and report["scoring_vm_page_deltas"]["swapouts"] == 0,
                "host_paging_during_scoring",
            )
            report["status"] = (
                "complete"
                if len(report["trials"]) == 4
                and all(r["all_exact"] for r in report["trials"])
                else "diagnostic"
            )
    except Exception as error:  # noqa: BLE001 - write a redacted receipt on failure
        report["status"] = "failed"
        report["failure_code"] = safe_failure(error)
    if dispatcher:
        report["native_failures"] = sorted(dispatcher.failures)
    measured = [r for r in report["trials"] if not r["warmup"]]
    report["measured"] = totals(measured) if measured else {}
    report["finished_utc"] = bench.now_utc()
    helpers.write_report(output, report)
    log(
        status=report["status"],
        failure=report.get("failure_code"),
        measured=report["measured"],
        sha256=helpers.sha256_file(output),
    )
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--standard-run", type=Path, action="append", required=True)
    parser.add_argument("--four-slot-receipt", type=Path, required=True)
    parser.add_argument("--four-row-receipt", type=Path)
    parser.add_argument("--rows", type=int, choices=(4, 16), default=4)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--idle-resident-worker", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-inputs", action="store_true")
    try:
        raise SystemExit(run(parser.parse_args()))
    except Exception as error:  # noqa: BLE001 - prevent exception context in CLI output
        log(status="preflight_failed", failure=safe_failure(error))
        raise SystemExit(2) from None

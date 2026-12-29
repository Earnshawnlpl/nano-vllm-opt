"""Two persistent inference workers connected by shared-memory or NCCL transfers."""

import atexit
from contextlib import ExitStack
from dataclasses import dataclass
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from tempfile import TemporaryDirectory
import threading
from time import perf_counter
import traceback

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.pd_transfer import CacheTransport
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


@dataclass
class _Request:
    index: int
    tokens: list[int]
    params: SamplingParams
    first: int | None = None
    first_at: float = 0.
    finished: bool = False


def _waves(requests, capacity, page_size, max_seqs, budget, max_len):
    """Keep enough decode capacity for the entire admitted batch, including growth."""
    batch = []
    pages = tokens = 0
    for req in requests:
        length = len(req.tokens)
        last_input = length + req.params.max_tokens - 1
        needed = (last_input + page_size - 1) // page_size
        if not length or req.params.max_tokens < 1 or last_input > max_len or needed > capacity:
            raise ValueError(f"Invalid prompt or insufficient PD capacity for request {req.index}")
        if batch and (pages + needed > capacity or len(batch) >= max_seqs or tokens + length > budget):
            yield batch
            batch = []
            pages = tokens = 0
        batch.append(req)
        pages += needed
        tokens += length
    if batch:
        yield batch


def _device_names(prefill_device, decode_device):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    names = []
    for index in (prefill_device, decode_device):
        if index < 0 or (visible is not None and index >= len(visible.split(","))):
            raise ValueError(f"Invalid PD device index {index}")
        device = str(index) if visible is None else visible.split(",")[index].strip()
        if not device or device == "-1":
            raise ValueError("PD requires visible CUDA devices")
        names.append(device)
    return names


def _prefill(engine, transport, slot, batch, conn):
    start = perf_counter()
    sched = engine.scheduler
    seqs = [Sequence(req.tokens, req.params) for req in batch]
    for seq in seqs:
        sched.add(seq)
    while sched.waiting:
        engine.step()
    ready = perf_counter()
    active = []
    for req, seq in zip(batch, seqs, strict=True):
        req.first = seq.last_token
        req.first_at = ready
        req.finished = seq.is_finished
        if not req.finished:
            active.append(seq)
    # NCCL needs a matching receive, so publish metadata before sending. Shared
    # memory uses the message as the release fence for the completed host copy.
    if transport.rendezvous:
        conn.send(("handoff", batch))
    size = transport.copy(slot, active, receive=False)
    if not transport.rendezvous:
        conn.send(("handoff", batch))
    for seq in active:
        sched.block_manager.deallocate(seq)
    sched.running.clear()
    return dict(prefill_ms=(ready - start) * 1000, export_ms=(perf_counter() - ready) * 1000,
                transfer_bytes=size, prefill_pid=os.getpid())


def _decode(engine, transport, slot, batch, verify):
    start = perf_counter()
    sched = engine.scheduler
    manager = sched.block_manager
    live = [req for req in batch if not req.finished]
    seqs = [Sequence(req.tokens, req.params) for req in live]
    # Block IDs are local to each worker. Only the logical token order crosses IPC.
    for seq in seqs:
        manager.allocate(seq, 0)
    size = transport.copy(slot, seqs, receive=True, verify=verify)
    imported = perf_counter()
    for req, seq in zip(live, seqs, strict=True):
        seq.num_scheduled_tokens = len(seq)
        manager.hash_blocks(seq)
        seq.num_cached_tokens = len(seq)
        seq.num_scheduled_tokens = 0
        seq.append_token(req.first)
        seq.status = SequenceStatus.RUNNING
        seq.is_prefill = False
        sched.running.append(seq)
    records = {seq.seq_id: (req, [req.first_at]) for req, seq in zip(live, seqs)}
    while sched.running:
        current = list(sched.running)
        engine.step()
        stamp = perf_counter()
        for seq in current:
            records[seq.seq_id][1].append(stamp)
    results = [(req.index, [req.first], [req.first_at]) for req in batch if req.finished]
    for seq in seqs:
        req, times = records[seq.seq_id]
        results.append((req.index, seq.completion_token_ids, times))
    return results, dict(import_ms=(imported - start) * 1000, decode_ms=(perf_counter() - imported) * 1000,
                         received_bytes=size, decode_pid=os.getpid())


def _worker(conn, role, device, model, config, verify, rendezvous, seed):
    # ModelRunner rank 0 sees only the device selected for this process.
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    engine = None
    transport = None
    try:
        if role == "prefill":
            config["enforce_eager"] = True
        engine = LLMEngine(model, **config)
        runner = engine.model_runner
        transport = CacheTransport(runner, rendezvous)
        if seed is not None:
            torch.manual_seed(seed + int(role == "decode"))
        conn.send(("ready", (runner.config.num_kvcache_blocks, runner.config.max_model_len,
                             runner.block_size, transport.bytes_per_token)))
        while True:
            task = conn.recv()
            if task is None:
                return
            slot, batch = task
            if role == "prefill":
                out = _prefill(engine, transport, slot, batch, conn)
            else:
                out = _decode(engine, transport, slot, batch, verify)
            if not engine.is_finished() or engine.scheduler.block_manager.used_block_ids:
                raise RuntimeError(f"{role} worker leaked a request or KV page")
            conn.send(("done", out))
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        if transport is not None:
            transport.close()
        if engine is not None:
            engine.exit()
        conn.close()


class DisaggregatedLLM:
    """Single-host 1P1D. Device indices are relative to CUDA_VISIBLE_DEVICES.

    Use a context manager and a guarded __main__ entry point (spawn). Each
    worker owns a full model replica. Batches overlap across the two stages.
    """

    def __init__(self, model, *, prefill_device=0, decode_device=0, transport="shm",
                 verify_transfer=False, seed=None, timeout=300., **kwargs):
        if transport not in ("shm", "nccl"):
            raise ValueError("PD transport must be 'shm' or 'nccl'")
        devices = _device_names(prefill_device, decode_device)
        if transport == "nccl" and devices[0] == devices[1]:
            raise ValueError("NCCL PD requires two distinct GPUs")
        if kwargs.get("tensor_parallel_size", 1) != 1 or kwargs.get("enable_mixed_batching", False):
            raise ValueError("PD requires one rank per stage and separate prefill/decode batches")
        self.config = dict(max_num_seqs=8, max_num_batched_tokens=512, num_kvcache_blocks=32,
                           gpu_memory_utilization=.9)
        self.config.update(kwargs)
        if min(self.config[k] for k in ("max_num_seqs", "max_num_batched_tokens",
                                       "num_kvcache_blocks")) < 1:
            raise ValueError("PD needs positive sequence, token and KV block limits")
        self.timeout = timeout
        self.last_metrics = {}
        self.tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
        self._lock = threading.RLock()
        self._workers = {}
        self._rendezvous_dir = TemporaryDirectory(prefix="nano-pd-") if transport == "nccl" else None
        rendezvous = os.path.join(self._rendezvous_dir.name, "store") if self._rendezvous_dir else None
        ctx = mp.get_context("spawn")
        capacities = []
        try:
            for role, device in zip(("prefill", "decode"), devices):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_worker, name=f"nanovllm-{role}",
                                   args=(child, role, device, model, self.config, verify_transfer, rendezvous, seed))
                proc.start()
                child.close()
                self._workers[role] = (proc, parent)
                capacities.append(self._receive(role, "ready"))
            if capacities[0][1:] != capacities[1][1:]:
                raise RuntimeError("Worker KV layouts disagree")
            self.capacity = min(info[0] for info in capacities)
            _, self.max_len, self.page_size, self.bytes_per_token = capacities[0]
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _receive(self, role, expected="done"):
        proc, conn = self._workers[role]
        if not conn.poll(self.timeout):
            raise TimeoutError(f"PD {role} did not respond within {self.timeout}s")
        try:
            kind, value = conn.recv()
        except EOFError as exc:
            raise RuntimeError(f"PD {role} exited with code {proc.exitcode}") from exc
        if kind == "error":
            raise RuntimeError(f"PD {role} failed:\n{value}")
        if kind != expected:
            raise RuntimeError(f"PD {role} sent {kind} when {expected} was expected")
        return value

    def generate(self, prompts, sampling_params, use_tqdm=False):
        with self._lock:
            if not self._workers:
                raise RuntimeError("PD workers are closed")
            self.last_metrics = {}
            if isinstance(sampling_params, SamplingParams):
                sampling_params = [sampling_params] * len(prompts)
            requests = [
                _Request(i, self.tokenizer.encode(p) if isinstance(p, str) else list(p), sp)
                for i, (p, sp) in enumerate(zip(prompts, sampling_params, strict=True))
            ]
            waves = list(_waves(requests, self.capacity, self.page_size, self.config["max_num_seqs"],
                                self.config["max_num_batched_tokens"], self.max_len))
            if not waves:
                return []
            live_tokens = max(sum(len(r.tokens) for r in batch if r.params.max_tokens > 1)
                              for batch in waves)
            slot_bytes = live_tokens * self.bytes_per_token
            with ExitStack() as stack:
                slots = []
                if self._rendezvous_dir or not slot_bytes:
                    slots = [None, None]
                else:
                    needed_slots = min(len(waves), 2)
                    if os.path.isdir("/dev/shm"):
                        stats = os.statvfs("/dev/shm")
                        if needed_slots * slot_bytes > stats.f_bavail * stats.f_frsize:
                            raise MemoryError("PD handoff exceeds free /dev/shm capacity")
                    for _ in range(needed_slots):
                        shm = SharedMemory(create=True, size=slot_bytes)
                        stack.callback(shm.unlink)
                        stack.callback(shm.close)
                        slots.append(shm.name)
                bar = stack.enter_context(tqdm(total=len(prompts), disable=not use_tqdm))
                try:
                    return self._pipeline(waves, slots, bar)
                except BaseException:
                    self.close()
                    raise

    def _pipeline(self, waves, slots, progress):
        p_conn = self._workers["prefill"][1]
        d_conn = self._workers["decode"][1]
        start = perf_counter()
        p_conn.send((slots[0], waves[0]))
        batches, results, timings = [], {}, {}
        for i, _ in enumerate(waves):
            handoff = self._receive("prefill", "handoff")
            d_conn.send((slots[i % 2], handoff))
            metrics = self._receive("prefill")
            if i + 1 < len(waves):
                # P can write the other slot while D consumes the current wave.
                p_conn.send((slots[(i + 1) % 2], waves[i + 1]))
            decoded, stats = self._receive("decode")
            if stats["received_bytes"] != metrics["transfer_bytes"]:
                raise RuntimeError("Incomplete PD transfer")
            batches.append({**metrics, **stats})
            for index, ids, times in decoded:
                results[index] = ids
                timings[index] = dict(
                    ttft_ms=(times[0] - start) * 1000, first_token_id=ids[0],
                    first_gap_ms=(times[1] - times[0]) * 1000 if len(ids) > 1 else None,
                    completion_ms=(times[-1] - start) * 1000,
                )
            progress.update(len(decoded))
        self.last_metrics = dict(
            elapsed_s=perf_counter() - start,
            batches=batches,
            requests=[timings[i] for i in range(len(results))],
            transfer_bytes=sum(m["transfer_bytes"] for m in batches),
        )
        return [{"text": self.tokenizer.decode(results[i]), "token_ids": results[i]} for i in range(len(results))]

    def close(self):
        with self._lock:
            atexit.unregister(self.close)
            for proc, conn in self._workers.values():
                try:
                    conn.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
                conn.close()
            for proc, _ in self._workers.values():
                proc.join(10)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(3)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
            self._workers.clear()
            if self._rendezvous_dir:
                self._rendezvous_dir.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

"""Serve local chat through the opt-in continuous batch scheduler."""

import argparse
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from queue import Empty, Full, Queue
from threading import BoundedSemaphore, Event, Thread
import time

import torch

from nanochat.common import autodetect_device_type, compute_init
from nanochat.continuous_batch import ContinuousBatch
from nanochat.engine import Engine
from nanochat.generation_config import unique_generation_fields
from nanochat.inference import add_inference_weight_arguments, load_inference_model, qsa_inference_overrides


@dataclass
class _Stream:
    tokens: list[int] | str
    max_tokens: int
    received_at: float
    settings: dict = field(default_factory=dict)
    events: Queue = field(default_factory=Queue)
    disconnected: Event = field(default_factory=Event)
    peak_vram_bytes: int | None = field(default=None, init=False)


class _Worker:
    def __init__(self, scheduler, batch_wait):
        self.scheduler = scheduler
        self.batch_wait = batch_wait
        self.stop = Event()
        self.incoming = Queue(scheduler.max_pending)
        self.slots = BoundedSemaphore(scheduler.max_pending)

    def run(self):
        streams = {}
        device = getattr(self.scheduler, "device", None)
        monitor_vram = device is not None and device.type == "cuda"
        while not self.stop.is_set():
            for request_id, stream in list(streams.items()):
                if stream.disconnected.is_set():
                    self.scheduler.cancel(request_id)
                    del streams[request_id]
            deadline = None
            for index in range(self.scheduler.max_pending - len(streams)):
                try:
                    if not streams:
                        stream = self.incoming.get(timeout=.05)
                        deadline = time.monotonic() + self.batch_wait
                    elif deadline is not None and index < self.scheduler.batch_size:
                        stream = self.incoming.get(timeout=max(0., deadline - time.monotonic()))
                    else:
                        stream = self.incoming.get_nowait()
                except Empty:
                    break
                if stream.disconnected.is_set():
                    continue
                try:
                    request_id = self.scheduler.submit(stream.tokens, stream.max_tokens,
                                                       submitted_at=stream.received_at, **stream.settings)
                except (ValueError, TypeError, OverflowError) as error:
                    stream.events.put({"error": str(error)})
                else:
                    streams[request_id] = stream
            if not streams:
                continue
            try:
                if monitor_vram:
                    torch.cuda.reset_peak_memory_stats(device)
                events = self.scheduler.tick()
                if monitor_vram:
                    peak = torch.cuda.max_memory_allocated(device)
                    for stream in streams.values():
                        stream.peak_vram_bytes = max(stream.peak_vram_bytes or 0, peak)
                for event in events:
                    streams[event.request_id].events.put(asdict(event))
                    if event.finish_reason:
                        del streams[event.request_id]
                for key, message in self.scheduler.take_errors().items():
                    streams.pop(key).events.put({"error": message})
            except Exception as error:
                self.stop.set()
                for request_id, stream in streams.items():
                    stream.events.put({"error": f"Generation failed: {error}"})
                for request_id in streams:
                    self.scheduler.cancel(request_id)
                streams.clear()
        for key, stream in streams.items():
            self.scheduler.cancel(key)
            stream.events.put({"error":"Worker stopped"})
        if hasattr(self.scheduler, "clear_pool"):
            self.scheduler.clear_pool()
        while not self.incoming.empty():
            self.incoming.get_nowait().events.put({"error":"Worker stopped"})


def _handler(worker, tokenizer, max_new_tokens):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            page = Path(__file__).with_name("chat_serve.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self):
            stream_text = self.path == "/generate?stream=text"
            if self.path != "/generate" and not stream_text:
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 64 * 1024:
                    raise ValueError("Expected a JSON body of at most 64 KiB")
                self.connection.settimeout(30)
                request = json.loads(self.rfile.read(size).decode("utf-8"), object_pairs_hook=unique_generation_fields)
                from nanochat.request_sampling import Sampling
                allowed = {k for k, f in Sampling.__dataclass_fields__.items() if f.init} | {"timeout"}
                if not isinstance(request, dict) or request.keys() - allowed - {"prompt", "max_new_tokens"}:
                    raise ValueError("Expected prompt and optional max_new_tokens")
                prompt = request.get("prompt")
                count = request.get("max_new_tokens", min(128, max_new_tokens))
                if not isinstance(prompt, str) or not prompt.strip() or type(count) is not int or not 0 < count <= max_new_tokens:
                    raise ValueError("Use a nonempty prompt and a supported max_new_tokens")
                stream = _Stream(tokenizer.render_next_turn(prompt), count, time.monotonic(),
                                 {k:v for k,v in request.items() if k in allowed})
                if worker.stop.is_set():
                    raise Full
                if not worker.slots.acquire(blocking=False):
                    raise Full
                try:
                    worker.incoming.put_nowait(stream)
                except Full:
                    worker.slots.release()
                    raise
            except Full:
                self.send_error(503, "Generation queue is full")
                return
            except (ValueError, OSError, RecursionError) as error:
                self.send_error(400, str(error))
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Connection", "close")
                self.end_headers()
                tokens = []
                last_token_seconds = None
                while True:
                    try:
                        event = stream.events.get(timeout=.1)
                    except Empty:
                        if not worker.stop.is_set():
                            continue
                        event = {"error": "Worker stopped"}
                    reason = event.get("finish_reason")
                    if "token_id" in event and reason not in ("eos", "bos"):
                        tokens.append(event["token_id"])
                        last_token_seconds = event["elapsed_seconds"]
                    if "result" in event:
                        event["text"] = event["result"]["content"]
                    elif reason or (stream_text and "token_id" in event):
                        event["text"] = tokenizer.decode(tokens)
                    if reason:
                        first = event["time_to_first_token"] if tokens else None
                        decode_seconds = last_token_seconds - first if len(tokens) > 1 else 0
                        total_seconds = last_token_seconds or 0
                        event["performance"] = {
                            "prompt_tokens": len(stream.tokens),
                            "generated_tokens": len(tokens),
                            "ttft_ms": first * 1000 if first is not None else None,
                            "decode_tpot_ms": decode_seconds * 1000 / (len(tokens) - 1) if decode_seconds > 0 else None,
                            "generation_tokens_per_second": len(tokens) / total_seconds if total_seconds > 0 else None,
                            "peak_vram_bytes": stream.peak_vram_bytes,
                        }
                    self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
                    self.wfile.flush()
                    if reason or "error" in event:
                        break
            except OSError:
                pass
            finally:
                stream.disconnected.set()
                worker.slots.release()

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="sft")
    parser.add_argument("--model-tag")
    parser.add_argument("--step", type=int)
    parser.add_argument("--device-type", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--continuous-batch-size", type=int, required=True)
    parser.add_argument("--prefill-chunk-size", type=int,
                        help="Maximum prompt tokens per request per scheduler tick (default: whole prompt)")
    parser.add_argument("--batch-wait-ms", type=float, default=0.,
                        help="Optional initial wait for additional requests when the scheduler is idle")
    parser.add_argument("--max-pending", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--pool-bytes", type=int, default=0)
    parser.add_argument("--cache-budget", type=int, help="Legacy KV-only budget in bytes")
    parser.add_argument("--total-cache-budget", type=int,
                        help="Limit resident request cache storage along scheduler boundaries in bytes")
    parser.add_argument("--token-budget", type=int)
    parser.add_argument("--port", type=int, default=8080)
    add_inference_weight_arguments(parser)
    args = parser.parse_args()
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < 1:
        parser.error("--prefill-chunk-size must be a positive integer")
    if args.max_new_tokens < 1 or not 0 <= args.batch_wait_ms < math.inf:
        parser.error("Token limit must be positive and initial batch wait must be finite and nonnegative")
    _, _, _, _, device = compute_init(args.device_type or autodetect_device_type())
    model, tokenizer, _ = load_inference_model(
        args.source, device, resident_weights=args.resident_weights, model_tag=args.model_tag,
        diagnostic_checkpoint=args.diagnostic_checkpoint, checkpoint_id=args.checkpoint_id,
        step=args.step, inference_context_len=args.inference_context_len,
        inference_dtype=args.inference_dtype, context_validation_report=args.context_validation_report,
        moe_skip_empty=args.moe_skip_empty,
        prepack_qkv=args.prepack_qkv,
        qsa_overrides=qsa_inference_overrides(args) or None,
    )
    scheduler = ContinuousBatch(Engine(model, tokenizer), args.continuous_batch_size,
                                max_pending=args.max_pending, prefill_chunk_size=args.prefill_chunk_size,
                                pool_bytes=args.pool_bytes, cache_budget=args.cache_budget,
                                total_cache_budget=args.total_cache_budget, token_budget=args.token_budget)
    worker = _Worker(scheduler, args.batch_wait_ms / 1000)
    thread = Thread(target=worker.run, daemon=True)
    with ThreadingHTTPServer(("127.0.0.1", args.port),
                             _handler(worker, tokenizer, args.max_new_tokens)) as server:
        print(f"Inference page: http://localhost:{server.server_port}", flush=True)
        thread.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            worker.stop.set()
            thread.join()


if __name__ == "__main__":
    main()

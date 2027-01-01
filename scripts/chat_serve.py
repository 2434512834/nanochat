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
from uuid import uuid4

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


class _Worker:
    def __init__(self, scheduler, batch_wait):
        self.scheduler = scheduler
        self.batch_wait = batch_wait
        self.stop = Event()
        self.incoming = Queue(scheduler.max_pending)
        self.slots = BoundedSemaphore(scheduler.max_pending)
        self.active_requests = 0

    def run(self):
        streams = {}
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
                    stream.events.put({"error": str(error), "status": 503 if isinstance(error, OverflowError) else 400})
                else:
                    streams[request_id] = stream
            if not streams:
                self.active_requests = 0
                continue
            try:
                self.active_requests = len(streams)
                events = self.scheduler.tick()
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
            self.active_requests = len(streams)
        for key, stream in streams.items():
            self.scheduler.cancel(key)
            stream.events.put({"error":"Worker stopped"})
        if hasattr(self.scheduler, "clear_pool"):
            self.scheduler.clear_pool()
        while not self.incoming.empty():
            self.incoming.get_nowait().events.put({"error":"Worker stopped"})


def _handler(worker, tokenizer, max_new_tokens, model_id, *, inference_weights=None):
    model = {"id": model_id, "object": "model", "created": int(time.time()), "owned_by": "local"}

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body, content_type="application/json"):
            if isinstance(body, dict):
                body = json.dumps(body, ensure_ascii=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def error(self, status, message):
            kind = "invalid_request_error" if status < 500 else "server_error"
            self.respond(status, {"error": {"message": message, "type": kind}})

        def do_GET(self):
            if self.path == "/":
                self.respond(200, Path(__file__).with_name("chat_serve.html").read_bytes(),
                             "text/html; charset=utf-8")
            elif self.path == "/health":
                ready = not worker.stop.is_set()
                self.respond(200 if ready else 503, {"status": "ok" if ready else "unavailable"})
            elif self.path == "/v1/models":
                self.respond(200, {"object": "list", "data": [model]})
            elif self.path == "/metrics":
                import torch

                device = worker.scheduler.device
                cuda_memory = None
                if device.type == "cuda":
                    cuda_memory = dict(scope="cuda_process_allocator", device=str(device),
                                       allocated_bytes=torch.cuda.memory_allocated(device),
                                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                       reserved_bytes=torch.cuda.memory_reserved(device))
                self.respond(200, dict(active_requests=worker.active_requests,
                                       queued_requests=worker.incoming.qsize(),
                                       max_batch_size=worker.scheduler.batch_size,
                                       cuda_memory=cuda_memory, inference_weights=inference_weights))
            else:
                self.error(404, "Unknown endpoint")

        def do_POST(self):
            chat = self.path == "/v1/chat/completions"
            if not chat and self.path != "/v1/completions":
                self.error(404, "Unknown endpoint")
                return
            try:
                request, stream = self.read_request(chat)
            except (ValueError, TypeError, OSError, RecursionError) as error:
                self.error(400, str(error))
                return
            if worker.stop.is_set() or not worker.slots.acquire(blocking=False):
                self.error(503, "Generation worker unavailable or queue full")
                return
            try:
                worker.incoming.put_nowait(stream)
                self.complete(chat, request.get("stream", False), stream)
            except Full:
                self.error(503, "Generation queue full")
            except OSError:
                pass
            finally:
                stream.disconnected.set()
                worker.slots.release()

        def read_request(self, chat):
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Expected Content-Type application/json")
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 64 * 1024:
                raise ValueError("Expected a JSON body of at most 64 KiB")
            self.connection.settimeout(30)
            request = json.loads(self.rfile.read(size).decode("utf-8"),
                                 object_pairs_hook=unique_generation_fields)
            input_field = "messages" if chat else "prompt"
            limit_field = "max_completion_tokens" if chat else "max_tokens"
            sampling = {"temperature", "top_p", "seed", "frequency_penalty", "presence_penalty"}
            allowed = sampling | {input_field, limit_field, "model", "stream"}
            if not isinstance(request, dict):
                raise ValueError("Expected a JSON object")
            if unknown := request.keys() - allowed:
                raise ValueError(f"Unsupported fields: {', '.join(sorted(unknown))}")
            if request.get("model") != model_id:
                raise ValueError(f"Use model {model_id}")
            if type(request.get("stream", False)) is not bool:
                raise ValueError("stream must be a boolean")
            count = request.get(limit_field, min(128, max_new_tokens))
            if type(count) is not int or not 0 < count <= max_new_tokens:
                raise ValueError(f"{limit_field} must be an integer from 1 to {max_new_tokens}")
            value = request.get(input_field)
            if chat:
                if not isinstance(value, list) or not value or any(
                    not isinstance(message, dict) or message.keys() != {"role", "content"}
                    or message["role"] not in ("system", "user", "assistant")
                    or not isinstance(message["content"], str)
                    for message in value
                ):
                    raise ValueError("Expected text messages with system, user or assistant roles")
                tokens = tokenizer.render_for_completion({
                    "messages": [*value, {"role": "assistant", "content": ""}],
                })
            else:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Expected a nonempty text prompt")
                tokens = tokenizer.encode(value, prepend=tokenizer.get_bos_token_id())
            return request, _Stream(tokens, count, time.monotonic(),
                                    {key: request[key] for key in sampling & request.keys()})

        def next_event(self, stream):
            while True:
                try:
                    return stream.events.get(timeout=.1)
                except Empty:
                    if worker.stop.is_set():
                        return {"error": "Worker stopped", "status": 503}

        def send_event(self, body):
            line = json.dumps(body) if isinstance(body, dict) else body
            self.wfile.write(f"data: {line}\n\n".encode("utf-8"))
            self.wfile.flush()

        def complete(self, chat, streaming, stream):
            event = self.next_event(stream)
            if "error" in event:
                self.error(event.get("status", 500), event["error"])
                return
            response = {
                "id": ("chatcmpl-" if chat else "cmpl-") + uuid4().hex,
                "created": int(time.time()),
                "model": model_id,
                "object": ("chat.completion.chunk" if streaming else "chat.completion")
                if chat else "text_completion",
            }

            def choice(content="", reason=None):
                item = {"index": 0, "finish_reason": reason, "logprobs": None}
                if chat:
                    item["delta" if streaming else "message"] = content
                else:
                    item["text"] = content
                return {**response, "choices": [item]}

            if streaming:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                if chat:
                    self.send_event(choice({"role": "assistant"}))

            def generated():
                nonlocal event, completion_tokens
                while "error" not in event:
                    completion_tokens += 1
                    reason = event["finish_reason"]
                    if reason not in ("bos", "eos"):
                        yield event["token_id"]
                    if reason:
                        return
                    event = self.next_event(stream)

            completion_tokens = 0
            parts = tokenizer.decode_stream(generated())
            if streaming:
                for part in parts:
                    self.send_event(choice({"content": part} if chat else part))
            else:
                content = "".join(parts)
            if "error" in event:
                if streaming:
                    self.send_event({"error": {"message": event["error"], "type": "server_error"}})
                else:
                    self.error(event.get("status", 500), event["error"])
                return
            reason = "length" if event["finish_reason"] == "length" else "stop"
            elapsed = event["elapsed_seconds"]
            ttft = event["time_to_first_token"]
            metrics = dict(ttft_seconds=ttft, elapsed_seconds=elapsed, queue_seconds=event["queue_seconds"],
                           tpot_seconds=max(0., elapsed - ttft) / (completion_tokens - 1)
                           if completion_tokens > 1 else None,
                           tokens_per_second=completion_tokens / elapsed if elapsed > 0 else None)
            if streaming:
                body = choice({} if chat else "", reason)
                body["nanochat_metrics"] = metrics
                self.send_event(body)
                self.send_event("[DONE]")
            else:
                body = choice({"role": "assistant", "content": content} if chat else content, reason)
                body["usage"] = {
                    "prompt_tokens": len(stream.tokens),
                    "completion_tokens": completion_tokens,
                    "total_tokens": len(stream.tokens) + completion_tokens,
                }
                body["nanochat_metrics"] = metrics
                self.respond(200, body)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
    parser.add_argument("--source", default="sft")
    parser.add_argument("--model-tag")
    parser.add_argument("--model-id", help="Model ID exposed by the HTTP API")
    parser.add_argument("--step", type=int)
    parser.add_argument("--device-type", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--continuous-batch-size", type=int, default=4)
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
    model, tokenizer, meta = load_inference_model(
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
                             _handler(worker, tokenizer, args.max_new_tokens, args.model_id or args.model_tag or "nanochat",
                                      inference_weights=meta["inference_weights"])) as server:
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

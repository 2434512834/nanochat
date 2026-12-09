"""
Minimal HTTP deployment endpoint for nanochat.

Run from the repo root after training an SFT/RL checkpoint:

    python -m chat.serve_http --source=sft --host=127.0.0.1 --port=8000

Endpoints:
- GET  /health
- POST /chat   {"prompt": "...", "session_id": "optional"}
- POST /clear  {"session_id": "optional"}
- POST /v1/chat/completions
  OpenAI-compatible JSON, including stream=true SSE chunks.

Treat returned session_id values as opaque strings; anonymous /chat ids use a
reserved ``anon-`` prefix and expire after the configured idle TTL.
"""

import argparse
import hmac
import ipaddress
import json
import logging
import math
import os
import sys
import threading
import time
import uuid
from functools import wraps
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast
from urllib.parse import urlparse

from chat.chat import (
    DEFAULT_SUMMARY_COMPRESSION_TOKENS,
    ChatSession,
    load_chat_session,
)
from chat.continuous_batching import ContinuousBatchingCapacityError
from chat.sampling_audit import build_sampling_identity
from chat.self_consistency import (
    DEFAULT_MIN_AGREEMENT,
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    MAX_SAMPLES,
    MIN_SAMPLES,
    validate_self_consistency,
)
from chat.structured_output import (
    InvalidStructuredCompletion,
    prepare_response_format,
    validate_structured_completion,
)
from nanochat.common import COMPUTE_DTYPE
from nanochat.fingerprints import is_sha256_fingerprint, strict_json_loads
from nanochat.model.flash_attention import can_use_fa3_for
from nanochat.runtime.checkpoint_manager import (
    CHECKPOINT_SHA256_KEY,
    RESOLVED_CHECKPOINT_KEY,
    TOKENIZER_FINGERPRINT_KEY,
    normalize_parent_checkpoint,
    parse_checkpoint_step,
)

MAX_SESSION_ID_CHARS = 128
LOGGER = logging.getLogger(__name__)


def serving_identity_from_meta(meta):
    """Return the exact loaded checkpoint identity, never the requested alias."""
    if not isinstance(meta, dict):
        raise TypeError("loaded checkpoint metadata must be an object")
    resolved = normalize_parent_checkpoint(
        meta.get(RESOLVED_CHECKPOINT_KEY),
        source=f"checkpoint metadata.{RESOLVED_CHECKPOINT_KEY}",
    )
    if resolved is None:
        raise ValueError("loaded checkpoint metadata has no resolved checkpoint identity")
    checkpoint_sha256 = meta.get(CHECKPOINT_SHA256_KEY)
    if not is_sha256_fingerprint(checkpoint_sha256):
        raise ValueError("loaded checkpoint metadata has no valid checkpoint_sha256")
    if resolved.get(CHECKPOINT_SHA256_KEY) != checkpoint_sha256:
        raise ValueError("loaded checkpoint digest differs from its resolved identity")
    tokenizer_fingerprint = meta.get(TOKENIZER_FINGERPRINT_KEY)
    if not is_sha256_fingerprint(tokenizer_fingerprint):
        raise ValueError("loaded checkpoint metadata has no valid tokenizer_fingerprint")
    identity = {
        **resolved,
        TOKENIZER_FINGERPRINT_KEY: tokenizer_fingerprint,
    }
    if "deployment_artifact_sha256" in meta:
        digest = meta["deployment_artifact_sha256"]
        if not is_sha256_fingerprint(digest):
            raise ValueError("loaded package has no valid deployment artifact digest")
        identity["deployment_artifact_sha256"] = digest
    return identity


def load_serving_session(args):
    if args.model_package is None:
        return load_chat_session(
            source=args.source or "sft", model_tag=args.model_tag,
            step=args.step, device_type=args.device_type,
        )
    from chat.engine import Engine
    from quantization.deployment import load_quantized_deployment

    model, tokenizer, package_meta = load_quantized_deployment(args.model_package, "cuda")
    digest = package_meta["deployment_artifact_sha256"]
    resolved = {
        "source": "int8",
        "model_tag": "int8-" + digest.removeprefix("sha256:"),
        "step": package_meta["resolved_step"],
        CHECKPOINT_SHA256_KEY: package_meta[CHECKPOINT_SHA256_KEY],
    }
    meta = {**package_meta, RESOLVED_CHECKPOINT_KEY: resolved}
    return ChatSession(Engine(model, tokenizer), tokenizer), meta


def package_identity(digest):
    return {"deployment_artifact_sha256": digest} if digest is not None else {}


class ClientDisconnected(ConnectionError):
    """Raised internally when an HTTP/SSE peer closes the connection."""


class SessionCapacityError(RuntimeError):
    """Raised when the bounded persistent-session registry is full."""


def _session_lease_scope(method):
    """Release every persistent session leased by one handler invocation."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        previous = getattr(self, "_request_session_leases", None)
        self._request_session_leases = []
        try:
            return method(self, *args, **kwargs)
        finally:
            leases = self._request_session_leases
            if previous is None:
                del self._request_session_leases
            else:
                self._request_session_leases = previous
            for session_id, session in reversed(leases):
                self._release_session_lease(session_id, session)

    return wrapped


class NanoChatHTTPServer(ThreadingHTTPServer):
    """Thread-per-request server with bounded listen backlog and fast shutdown."""

    daemon_threads = True
    engine: Any
    tokenizer: Any
    source: str
    model_tag: str
    step: int
    checkpoint_sha256: str
    tokenizer_fingerprint: str
    max_tokens: int
    max_client_max_tokens: int
    max_body_bytes: int
    max_prompt_chars: int
    max_sessions: int
    session_ttl_seconds: float
    max_session_messages: int
    max_session_chars: int
    max_context_tokens: int
    summary_compression_tokens: int
    temperature: float
    top_k: int
    top_p: float
    logits_softcap: float | None
    repetition_penalty: float
    presence_penalty: float
    frequency_penalty: float
    seed: int
    openai_model: str
    stateless: bool
    continuous_batching: bool
    max_openai_n: int
    cors_origin: str
    api_key: str | None
    quiet: bool

    def __init__(
        self,
        server_address,
        handler_class,
        *,
        request_queue_size=128,
        max_worker_threads=64,
        socket_timeout_seconds=30.0,
        bind_and_activate=True,
    ):
        if isinstance(request_queue_size, bool) or not isinstance(request_queue_size, int):
            raise TypeError("request_queue_size must be a positive integer")
        if request_queue_size < 1:
            raise ValueError("request_queue_size must be a positive integer")
        if (
            isinstance(max_worker_threads, bool)
            or not isinstance(max_worker_threads, int)
            or max_worker_threads < 1
        ):
            raise ValueError("max_worker_threads must be a positive integer")
        if not math.isfinite(socket_timeout_seconds) or socket_timeout_seconds <= 0:
            raise ValueError("socket_timeout_seconds must be positive and finite")
        # TCPServer.server_activate() reads this attribute while __init__ binds.
        self.request_queue_size = request_queue_size
        self.sessions = {}
        self.session_locks = {}
        self.generated_sessions = {}
        self.session_leases = {}
        self.sessions_lock = threading.Lock()
        self._request_slots = threading.BoundedSemaphore(max_worker_threads)
        self.socket_timeout_seconds = float(socket_timeout_seconds)
        # Legacy Engine forwards may lazily grow shared RoPE buffers. Keep all
        # non-continuous model work on one lock; the continuous engine already
        # serializes forwards in its dedicated worker.
        self.engine_lock = threading.Lock()
        super().__init__(server_address, handler_class, bind_and_activate=bind_and_activate)

    def get_request(self):
        request, client_address = super().get_request()
        request.settimeout(self.socket_timeout_seconds)
        return request, client_address

    def process_request(self, request, client_address):
        self._request_slots.acquire()
        try:
            return super().process_request(request, client_address)
        except BaseException:
            self._request_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            return super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()


def _json_bytes(payload):
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _render_direct_prompt_fit(
    session,
    messages,
    *,
    max_context_tokens,
    max_new_tokens,
    summary_compression_tokens,
):
    return session.render_messages_for_completion_with_budget(
        messages,
        max_context_tokens=max_context_tokens,
        max_new_tokens=max_new_tokens,
        summary_compression_tokens=summary_compression_tokens,
    )


def _bounded_int(payload, key, default, *, minimum=None, maximum=None):
    raw = payload.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"field {key!r} must be an integer")
    value = raw
    if minimum is not None and value < minimum:
        raise ValueError(f"field {key!r} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"field {key!r} must be <= {maximum}")
    return value


def _bounded_float(payload, key, default, *, minimum=None, maximum=None):
    raw = payload.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"field {key!r} must be a number")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"field {key!r} must be finite")
    if minimum is not None and value < minimum:
        raise ValueError(f"field {key!r} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"field {key!r} must be <= {maximum}")
    return value


_SELF_CONSISTENCY_FIELDS = {
    "self_consistency", "self_consistency_samples", "self_consistency_min_agreement",
}


def _parse_self_consistency(payload):
    enabled = payload.get("self_consistency", False)
    if not isinstance(enabled, bool):
        raise ValueError("field 'self_consistency' must be a boolean")
    if not enabled:
        return None
    if payload.get("stream", False) is not False:
        raise ValueError("self_consistency requires stream=false")
    if "response_format" in payload:
        raise ValueError("self_consistency cannot be combined with response_format")
    return {
        "num_samples": _bounded_int(
            payload, "self_consistency_samples", DEFAULT_SAMPLES, minimum=MIN_SAMPLES, maximum=MAX_SAMPLES,
        ),
        "min_agreement": _bounded_float(
            payload, "self_consistency_min_agreement", DEFAULT_MIN_AGREEMENT, minimum=0.0, maximum=1.0,
        ),
    }


def _self_consistency_payload(response):
    return {"answer": response.self_consistency.answer, "self_consistency": response.self_consistency.metadata()}


def _parse_openai_stop(payload, tokenizer):
    if "stop" not in payload:
        return None
    raw = payload["stop"]
    if isinstance(raw, str):
        raw_stops = [raw]
    elif isinstance(raw, (list, tuple)):
        raw_stops = list(raw)
    else:
        raise ValueError("field 'stop' must be a string or list of strings")
    if len(raw_stops) > 4:
        raise ValueError("field 'stop' must contain at most 4 values")
    if len(raw_stops) == 0:
        return None

    encode = getattr(tokenizer, "encode", None)
    vocab_size = getattr(tokenizer, "get_vocab_size", None)
    if not callable(encode) or not callable(vocab_size):
        raise RuntimeError("tokenizer does not support stop tokenization")
    encode = tokenizer.encode
    vocab_size = vocab_size()

    stop_token_ids = []
    for index, raw_stop in enumerate(raw_stops):
        if not isinstance(raw_stop, str):
            raise ValueError(f"stop[{index}] must be a string")
        if not raw_stop:
            raise ValueError(f"stop[{index}] must be non-empty")
        encoded = list(encode(raw_stop))
        if not encoded:
            raise ValueError(f"stop[{index}] must not encode to an empty token sequence")
        if len(encoded) != 1:
            raise ValueError(
                f"stop[{index}] must be single-token in this server build; "
                "set multi-token stopping with an inference engine that supports sequence stop masks"
            )
        token_id = encoded[0]
        if token_id < 0 or token_id >= vocab_size:
            raise ValueError(f"stop[{index}] token id is outside vocabulary")
        stop_token_ids.append(int(token_id))

    return list(dict.fromkeys(stop_token_ids))


def _openai_completion_accounting(token_count_with_turn_end, max_tokens):
    """Return billed completion tokens and the OpenAI finish reason.

    ChatSession normalizes a model stop to the assistant turn terminator and
    appends the same terminator when generation instead exhausts ``max_tokens``.
    The latter is therefore the only case with ``max_tokens + 1`` returned token
    ids. Do not bill that synthetic protocol token, and expose the truncation as
    ``finish_reason=length``.
    """
    if (
        isinstance(token_count_with_turn_end, bool)
        or not isinstance(token_count_with_turn_end, int)
        or token_count_with_turn_end < 0
    ):
        raise ValueError("completion token count must be a non-negative integer")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if token_count_with_turn_end > max_tokens:
        return max_tokens, "length"
    return token_count_with_turn_end, "stop"


def add_openai_cli_arguments(parser):
    parser.add_argument(
        "--max-openai-n", type=int, default=8, help="largest non-streaming OpenAI n accepted"
    )


def validate_openai_cli_arguments(args, parser):
    if not 1 <= args.max_openai_n <= 64:
        parser.error("--max-openai-n must be in [1, 64]")


def add_batching_cli_arguments(parser):
    parser.add_argument(
        "--serving-preset",
        choices=("off", "balanced", "high_qps"),
        default="off",
        help="apply opt-in serving throughput defaults without overriding explicitly provided CLI flags",
    )
    parser.add_argument(
        "--continuous-batching",
        action="store_true",
        help="enable continuous request batching and paged KV cache",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=8,
        help="maximum active requests in one continuous decode batch",
    )
    parser.add_argument(
        "--max-pending-requests",
        type=int,
        default=256,
        help="maximum queued continuous-generation requests",
    )
    parser.add_argument("--kv-page-size", type=int, default=256, help="tokens per paged-KV block")
    parser.add_argument(
        "--kv-cache-pages",
        type=int,
        default=64,
        help="total paged-KV blocks available to continuous batching",
    )
    parser.add_argument(
        "--local-kv-pages",
        type=int,
        help="separate rolling page capacity for pure sliding-window layers in mixed attention",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        choices=("compute",),
        default="compute",
        help="paged KV storage mode",
    )
    parser.add_argument(
        "--prefill-chunk-size",
        type=int,
        default=256,
        help="prompt tokens processed per prefill chunk; 0 disables chunking",
    )
    parser.add_argument(
        "--hybrid-batching",
        action="store_true",
        help="opt in to one ragged paged forward for ready Decode rows and a Prefill chunk",
    )
    parser.add_argument(
        "--batch-token-budget",
        type=int,
        help=(
            "maximum decode and prefill input tokens per scheduler tick; "
            "defaults to prefill chunk size plus max batch size"
        ),
    )
    parser.add_argument(
        "--prefix-cache-entries",
        type=int,
        default=0,
        help=(
            "maximum shared reusable prompt prefixes; 0 disables the cross-request cache "
            "(recommended unless every caller belongs to one trusted tenant)"
        ),
    )


def validate_batching_cli_arguments(args, parser):
    if args.max_batch_size < 1:
        parser.error("--max-batch-size must be >= 1")
    if args.max_pending_requests < 1:
        parser.error("--max-pending-requests must be >= 1")
    if args.kv_page_size < 1:
        parser.error("--kv-page-size must be >= 1")
    if args.kv_cache_pages < 1:
        parser.error("--kv-cache-pages must be >= 1")
    local_kv_pages = getattr(args, "local_kv_pages", None)
    if local_kv_pages is not None and (local_kv_pages < 1 or not args.continuous_batching):
        parser.error("--local-kv-pages must be >= 1 and requires continuous batching")
    if args.prefill_chunk_size < 0:
        parser.error("--prefill-chunk-size must be >= 0")
    if args.prefix_cache_entries < 0:
        parser.error("--prefix-cache-entries must be >= 0")
    if args.continuous_batching and args.prefill_chunk_size < 1:
        parser.error("--prefill-chunk-size must be >= 1 with continuous batching")
    if getattr(args, "hybrid_batching", False) and not args.continuous_batching:
        parser.error("--hybrid-batching requires continuous batching")
    budget = getattr(args, "batch_token_budget", None)
    if budget is not None and budget < args.max_batch_size:
        parser.error("--batch-token-budget must be >= --max-batch-size")
    # Zero intentionally disables cross-request prefix reuse. Continuous
    # batching itself does not depend on a shared prefix cache, and keeping the
    # cache opt-in avoids cross-request prompt-membership side channels.

def apply_serving_preset(args, cli_flags):
    def not_provided(*names):
        return not any(name in cli_flags for name in names)

    if args.serving_preset == "off":
        return
    if not_provided("--continuous-batching"):
        args.continuous_batching = True
    if not_provided("--max-worker-threads"):
        args.max_worker_threads = 64
    if not_provided("--request-queue-size"):
        args.request_queue_size = 1024
    if not_provided("--max-pending-requests"):
        args.max_pending_requests = 512
    if not_provided("--max-batch-size"):
        args.max_batch_size = 16
    if not_provided("--kv-cache-pages"):
        args.kv_cache_pages = 256
    if not_provided("--prefill-chunk-size"):
        args.prefill_chunk_size = 128
    if not_provided("--max-openai-n"):
        args.max_openai_n = 4
    if args.serving_preset == "high_qps":
        if not_provided("--max-batch-size"):
            args.max_batch_size = 32
        if not_provided("--max-pending-requests"):
            args.max_pending_requests = 1024
        if not_provided("--kv-cache-pages"):
            args.kv_cache_pages = 320
        if not_provided("--prefill-chunk-size"):
            args.prefill_chunk_size = 192
        if not_provided("--max-openai-n"):
            args.max_openai_n = 8
    # Presets deliberately leave the shared prefix cache at its CLI default of
    # zero. The current namespace is checkpoint-scoped, not tenant-scoped, so
    # only an explicit --prefix-cache-entries value may opt a trusted
    # single-tenant deployment into cross-request prompt reuse.


def validate_loaded_batching_runtime(bootstrap_session, args, parser):
    """Validate backend-specific constraints against the model actually loaded."""
    if not args.continuous_batching:
        return
    model = bootstrap_session.engine.model
    config = model.config
    uses_fa3_paged_kv = can_use_fa3_for(
        device=model.get_device(),
        dtype=getattr(model, "compute_dtype", COMPUTE_DTYPE),
        head_dim=config.n_embd // config.n_head,
    )
    if uses_fa3_paged_kv and args.kv_page_size % 256 != 0:
        parser.error(
            "--kv-page-size must be a multiple of 256 when the loaded model uses FlashAttention 3"
        )


def build_serving_engine(bootstrap_session, args, *, continuous_engine_cls=None):
    base_engine = bootstrap_session.engine
    if not args.continuous_batching:
        base_engine.prefill_chunk_size = args.prefill_chunk_size
        return base_engine

    if continuous_engine_cls is None:
        from chat.continuous_batching import ContinuousBatchingEngine

        continuous_engine_cls = ContinuousBatchingEngine
    local_kv_pages = getattr(args, "local_kv_pages", None)
    local_options = {} if local_kv_pages is None else {"local_kv_pages": local_kv_pages}
    return continuous_engine_cls(
        base_engine.model,
        bootstrap_session.tokenizer,
        max_batch_size=args.max_batch_size,
        max_pending_requests=args.max_pending_requests,
        page_size=args.kv_page_size,
        num_pages=args.kv_cache_pages,
        prefill_chunk_size=args.prefill_chunk_size,
        batch_token_budget=getattr(args, "batch_token_budget", None),
        hybrid_batching=getattr(args, "hybrid_batching", False),
        prefix_cache_entries=args.prefix_cache_entries,
        kv_cache_dtype=getattr(args, "kv_cache_dtype", "compute"),
        prefix_cache_namespace=getattr(args, "prefix_cache_namespace", None),
        **local_options,
    )


def batching_health(engine, enabled):
    health: dict[str, object] = {"enabled": bool(enabled)}
    if enabled:
        stats = engine.stats()
        exact_hits = int(stats.get("prefix_exact_hits", 0))
        longest_hits = int(stats.get("prefix_longest_hits", 0))
        prefill_calls = int(stats.get("prefill_calls", 0))
        prefix_hits = exact_hits + longest_hits
        prefix_lookups = prefix_hits + prefill_calls
        health["stats"] = dict(stats)
        health["prefix_cache"] = {
            "entries": int(stats.get("prefix_entries", 0)),
            "exact_hits": exact_hits,
            "longest_hits": longest_hits,
            "hits": prefix_hits,
            "estimated_lookups": prefix_lookups,
            "hit_rate": (prefix_hits / prefix_lookups) if prefix_lookups else 0.0,
        }
    return health


def close_serving_engine(engine):
    close = getattr(engine, "close", None)
    if callable(close):
        close()


def resolve_serving_context(bootstrap_session, args, parser):
    """Bind the HTTP context budget to the loaded model configuration.

    Zero means "use the checkpoint context". A non-zero override is an
    explicit runtime architecture migration and must go through the model API
    so the configured context and RoPE cache stay synchronized.
    """
    model_context = bootstrap_session.get_model_context_tokens()
    requested = int(args.max_context_tokens)
    if model_context is None:
        parser.error("loaded model must define its sequence_len")
    effective = model_context if requested == 0 else requested
    if effective < args.max_client_max_tokens + 4:
        parser.error(
            f"effective model context {effective} must be at least "
            f"--max-client-max-tokens + 4 ({args.max_client_max_tokens + 4})"
        )
    # Validate resource contracts before mutating the loaded model or allocating
    # a much larger RoPE cache for an impossible serving configuration.
    validate_serving_context_capacity(effective, args, parser)

    if requested != 0:
        if effective != model_context:
            model = getattr(bootstrap_session.engine, "model", None)
            setter = getattr(model, "set_context_length", None)
            if not callable(setter):
                parser.error(
                    "loaded model does not support explicit set_context_length() migration"
                )
            assert callable(setter)
            try:
                setter(effective)
            except (TypeError, ValueError) as exc:
                parser.error(f"invalid context-length migration: {exc}")
            migrated_context = bootstrap_session.get_model_context_tokens()
            if migrated_context != effective:
                parser.error(
                    f"context migration did not take effect: requested={effective}, model={migrated_context}"
                )
    return effective


def validate_serving_context_capacity(effective_context, args, parser):
    """Fail before serving when paged KV cannot honor the advertised batch."""
    if not getattr(args, "continuous_batching", False):
        return
    page_size = int(args.kv_page_size)
    available_pages = int(args.kv_cache_pages)
    max_batch_size = int(args.max_batch_size)
    pages_per_request = math.ceil(effective_context / page_size)
    required_pages = pages_per_request * max_batch_size
    if required_pages > available_pages:
        parser.error(
            f"effective context {effective_context} requires {pages_per_request} KV pages per "
            f"request and at least {required_pages} pages for --max-batch-size={max_batch_size}, "
            f"but --kv-cache-pages={available_pages}; increase --kv-cache-pages, increase "
            "--kv-page-size, lower --max-batch-size, or lower --max-context-tokens"
        )


class NanoChatHandler(BaseHTTPRequestHandler):
    server_version = "NanoChatHTTP/0.1"

    @property
    def nanochat_server(self) -> NanoChatHTTPServer:
        return cast(NanoChatHTTPServer, self.server)

    def _send_json(self, status, payload):
        body = _json_bytes(payload)
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if self.nanochat_server.cors_origin:
                self.send_header("Access-Control-Allow-Origin", self.nanochat_server.cors_origin)
            self.send_header("Access-Control-Allow-Headers", "content-type, authorization")
            self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except (
            BrokenPipeError,
            ConnectionResetError,
            ConnectionAbortedError,
            TimeoutError,
        ) as exc:
            self.close_connection = True
            raise ClientDisconnected("JSON client disconnected") from exc

    def _send_sse_headers(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        if self.nanochat_server.cors_origin:
            self.send_header("Access-Control-Allow-Origin", self.nanochat_server.cors_origin)
        self.send_header("Access-Control-Allow-Headers", "content-type, authorization")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()
        self._sse_started = True

    def _write_sse(self, payload):
        if isinstance(payload, str):
            chunk = f"data: {payload}\n\n".encode()
        else:
            chunk = b"data: " + _json_bytes(payload) + b"\n\n"
        try:
            self.wfile.write(chunk)
            self.wfile.flush()
        except (
            BrokenPipeError,
            ConnectionResetError,
            ConnectionAbortedError,
            TimeoutError,
        ) as exc:
            self.close_connection = True
            raise ClientDisconnected("SSE client disconnected") from exc

    def _send_post_error(self, status, payload):
        """Never emit a second HTTP response after SSE headers were committed."""
        if not getattr(self, "_sse_started", False):
            self._send_json(status, payload)
            return
        message = payload.get("detail") or payload.get("error") or "generation failed"
        try:
            self._write_sse(
                {
                    "error": {
                        "message": str(message),
                        "type": "server_error",
                        "code": "generation_error",
                    }
                }
            )
            self._write_sse("[DONE]")
        except ClientDisconnected as exc:
            LOGGER.debug("client disconnected while sending SSE error: %s", exc)
        finally:
            # An exceptional SSE response is terminal even though the original
            # headers advertised keep-alive.
            self.close_connection = True

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Content-Length must be an integer") from exc
        if length < 0:
            raise ValueError("Content-Length must be non-negative")
        if length > self.nanochat_server.max_body_bytes:
            raise OverflowError(
                f"request body too large: {length} > {self.nanochat_server.max_body_bytes} bytes"
            )
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError(f"incomplete request body: expected {length} bytes, received {len(raw)}")
        try:
            payload = strict_json_loads(raw)
        except (ValueError, RecursionError) as exc:
            raise ValueError("request body must be valid UTF-8 JSON with unique keys and finite numbers") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON request body must be an object")
        return payload

    def _require_auth(self):
        expected = getattr(self.nanochat_server, "api_key", None)
        if expected is None:
            return True
        supplied = self.headers.get("Authorization", "")
        prefix = "Bearer "
        if not supplied.startswith(prefix) or not hmac.compare_digest(
            supplied[len(prefix) :], expected
        ):
            self._send_json(401, {"error": "missing or invalid bearer token"})
            return False
        return True

    def log_message(self, format, *args):
        if not self.nanochat_server.quiet:
            super().log_message(format, *args)

    def do_OPTIONS(self):
        self._send_json(200, {"ok": True})

    def do_GET(self):
        if not self._require_auth():
            return
        path = urlparse(self.path).path
        if path != "/health":
            self._send_json(404, {"error": "not found"})
            return
        with self.nanochat_server.sessions_lock:
            self._purge_expired_generated_sessions()
            session_count = len(self.nanochat_server.sessions)
        self._send_json(
            200,
            {
                "ok": True,
                "source": self.nanochat_server.source,
                "model_tag": self.nanochat_server.model_tag,
                "step": self.nanochat_server.step,
                CHECKPOINT_SHA256_KEY: self.nanochat_server.checkpoint_sha256,
                TOKENIZER_FINGERPRINT_KEY: self.nanochat_server.tokenizer_fingerprint,
                **package_identity(getattr(self.nanochat_server, "deployment_artifact_sha256", None)),
                "sessions": session_count,
                "max_context_tokens": self.nanochat_server.max_context_tokens,
                "continuous_batching": batching_health(
                    self.nanochat_server.engine,
                    self.nanochat_server.continuous_batching,
                ),
            },
        )

    def do_POST(self):
        self._sse_started = False
        if not self._require_auth():
            return
        path = urlparse(self.path).path
        try:
            payload = self._read_json()
            if path == "/chat":
                self._handle_chat(payload)
            elif path == "/v1/chat/completions":
                self._handle_openai_chat_completions(payload)
            elif path == "/clear":
                self._handle_clear(payload)
            else:
                self._send_json(404, {"error": "not found"})
        except InvalidStructuredCompletion as exc:
            self._send_post_error(422, {"error": str(exc)})
        except ValueError as exc:
            self._send_post_error(400, {"error": str(exc)})
        except OverflowError as exc:
            self._send_post_error(413, {"error": str(exc)})
        except ClientDisconnected:
            # Headers may already be committed. More importantly, unwinding
            # closes the generation iterator below so continuous batching can
            # release the request's KV pages immediately.
            self.close_connection = True
        except SessionCapacityError as exc:
            self._send_post_error(503, {"error": str(exc)})
        except ContinuousBatchingCapacityError as exc:
            self._send_post_error(503, {"error": str(exc)})
        except Exception as exc:  # keep deployment errors visible to API callers
            self._send_post_error(500, {"error": type(exc).__name__, "detail": str(exc)})

    def _normalize_session_id(self, session_id, *, default):
        if session_id is not None and not isinstance(session_id, str):
            raise ValueError("field 'session_id' must be a string when provided")
        if isinstance(session_id, str) and len(session_id) > MAX_SESSION_ID_CHARS:
            raise ValueError(f"field 'session_id' must be <= {MAX_SESSION_ID_CHARS} characters")
        return session_id or default

    def _new_session_lock(self):
        if not getattr(self.nanochat_server, "continuous_batching", False):
            return self.nanochat_server.engine_lock
        return threading.Lock()

    @staticmethod
    def _looks_like_generated_session_id(session_id):
        """Recognize IDs reserved for anonymous legacy /chat sessions."""
        prefix = "anon-"
        if not isinstance(session_id, str) or not session_id.startswith(prefix):
            return False
        try:
            parsed = uuid.UUID(hex=session_id.removeprefix(prefix))
        except (AttributeError, ValueError):
            return False
        return parsed.version == 4 and parsed.hex == session_id.removeprefix(prefix).lower()

    def _lease_session_locked(self, session_id, session):
        """Lease a registered session while ``sessions_lock`` is held."""
        request_leases = getattr(self, "_request_session_leases", None)
        if request_leases is None:
            raise RuntimeError("persistent session lease requested outside a handler scope")
        leases = getattr(self.nanochat_server, "session_leases", None)
        if leases is None:
            leases = {}
            self.nanochat_server.session_leases = leases
        leases[session_id] = leases.get(session_id, 0) + 1
        request_leases.append((session_id, session))

    def _release_session_lease(self, session_id, session):
        """Refresh generated-session TTL and release one request reference."""
        with self.nanochat_server.sessions_lock:
            leases = getattr(self.nanochat_server, "session_leases", {})
            active = leases.get(session_id, 0)
            if active <= 0:
                raise RuntimeError(f"session lease underflow: {session_id}")
            if self.nanochat_server.sessions.get(session_id) is session:
                generated = getattr(self.nanochat_server, "generated_sessions", {})
                if session_id in generated:
                    generated[session_id] = time.monotonic()
            if active == 1:
                leases.pop(session_id, None)
            else:
                leases[session_id] = active - 1

    def _purge_expired_generated_sessions(self, now=None):
        """Drop expired server-generated sessions while the registry is locked."""
        now = time.monotonic() if now is None else now
        generated = getattr(self.nanochat_server, "generated_sessions", None)
        if generated is None:
            generated = {}
            self.nanochat_server.generated_sessions = generated
        ttl = float(getattr(self.nanochat_server, "session_ttl_seconds", 3600))
        leases = getattr(self.nanochat_server, "session_leases", {})
        for generated_id, last_access in list(generated.items()):
            if now - last_access < ttl:
                continue
            if leases.get(generated_id, 0) > 0:
                continue
            generated.pop(generated_id, None)
            self.nanochat_server.sessions.pop(generated_id, None)
            self.nanochat_server.session_locks.pop(generated_id, None)
            leases.pop(generated_id, None)

    def _get_session_entry(self, session_id, *, persist_anonymous=False, lease=False):
        # Legacy /chat returns a resumable generated id. OpenAI requests carry
        # complete messages and stay transient unless explicitly named.
        session_id = self._normalize_session_id(session_id, default=None)
        generated_id = session_id is None and persist_anonymous
        # Every persistent session, including a client-named one, is TTL/LRU
        # managed. Named ids must not become immortal capacity reservations.
        ttl_managed = True
        if session_id is None and not generated_id:
            return (
                str(uuid.uuid4()),
                ChatSession(self.nanochat_server.engine, self.nanochat_server.tokenizer),
                self._new_session_lock(),
            )
        if generated_id:
            session_id = f"anon-{uuid.uuid4().hex}"
        if self.nanochat_server.stateless:
            return (
                session_id,
                ChatSession(self.nanochat_server.engine, self.nanochat_server.tokenizer),
                self._new_session_lock(),
            )

        # The registry lock only protects the dictionaries and session creation.
        # Continuous batching uses one lock per session and serializes model
        # forwards in its worker. Legacy serving deliberately shares the
        # process-wide engine lock because RoPE growth mutates model buffers.
        with self.nanochat_server.sessions_lock:
            now = time.monotonic()
            self._purge_expired_generated_sessions(now)
            session = self.nanochat_server.sessions.get(session_id)
            if session is None:
                max_sessions = getattr(self.nanochat_server, "max_sessions", 1024)
                if len(self.nanochat_server.sessions) >= max_sessions:
                    raise SessionCapacityError(
                        f"persistent session capacity reached ({max_sessions}); "
                        "reuse an existing session_id, use the OpenAI messages endpoint without a session_id, "
                        "or restart with a larger --max-sessions"
                    )
                session = ChatSession(self.nanochat_server.engine, self.nanochat_server.tokenizer)
                self.nanochat_server.sessions[session_id] = session
                if ttl_managed:
                    self.nanochat_server.generated_sessions[session_id] = now
            elif (
                session_id in getattr(self.nanochat_server, "generated_sessions", {}) or ttl_managed
            ):
                self.nanochat_server.generated_sessions[session_id] = now
            session_lock = self.nanochat_server.session_locks.get(session_id)
            if session_lock is None:
                session_lock = self._new_session_lock()
                self.nanochat_server.session_locks[session_id] = session_lock
            if lease:
                self._lease_session_locked(session_id, session)
        return session_id, session, session_lock

    def _get_openai_session_entry(self, session_id, *, lease=False):
        """Return a transient OpenAI session unless the client names one.

        OpenAI-compatible requests conventionally carry their complete message
        history. A generated request UUID is therefore an observability id, not
        an instruction to retain a server-side conversation forever. Explicit
        session ids continue to use the persistent registry and per-session
        serialization implemented by ``_get_session_entry``.
        """
        if session_id is None:
            transient_id = str(uuid.uuid4())
            return (
                transient_id,
                ChatSession(self.nanochat_server.engine, self.nanochat_server.tokenizer),
                self._new_session_lock(),
            )
        return self._get_session_entry(session_id, lease=lease)

    @_session_lease_scope
    def _handle_chat(self, payload):
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("field 'prompt' must be a non-empty string")
        if len(prompt) > self.nanochat_server.max_prompt_chars:
            raise ValueError(
                f"field 'prompt' must be <= {self.nanochat_server.max_prompt_chars} characters"
            )

        vote_options = _parse_self_consistency(payload)
        max_tokens = _bounded_int(
            payload,
            "max_tokens",
            self.nanochat_server.max_tokens,
            minimum=1,
            maximum=self.nanochat_server.max_client_max_tokens,
        )
        temperature = _bounded_float(
            payload, "temperature", DEFAULT_TEMPERATURE if vote_options else self.nanochat_server.temperature,
            minimum=0.0, maximum=5.0,
        )
        top_k = _bounded_int(payload, "top_k", self.nanochat_server.top_k, minimum=0, maximum=10000)
        top_p = _bounded_float(
            payload, "top_p", self.nanochat_server.top_p, minimum=0.000001, maximum=1.0
        )
        logits_softcap = _bounded_float(
            payload,
            "logits_softcap",
            self.nanochat_server.logits_softcap,
            minimum=0.0,
            maximum=1000.0,
        )
        repetition_penalty = _bounded_float(
            payload,
            "repetition_penalty",
            self.nanochat_server.repetition_penalty,
            minimum=0.01,
            maximum=10.0,
        )
        presence_penalty = _bounded_float(
            payload,
            "presence_penalty",
            self.nanochat_server.presence_penalty,
            minimum=-2.0,
            maximum=2.0,
        )
        frequency_penalty = _bounded_float(
            payload,
            "frequency_penalty",
            self.nanochat_server.frequency_penalty,
            minimum=-2.0,
            maximum=2.0,
        )
        seed = _bounded_int(
            payload, "seed", DEFAULT_SEED if vote_options else self.nanochat_server.seed, minimum=0, maximum=2**63 - 1,
        )
        if vote_options:
            validate_self_consistency(**vote_options, temperature=temperature)
        unsupported = sorted(field for field in ("reasoning",) if field in payload)
        if unsupported:
            raise ValueError("unsupported request field(s): " + ", ".join(unsupported))

        requested_session_id = payload.get("session_id")
        session_id, session, session_lock = self._get_session_entry(
            requested_session_id,
            persist_anonymous=True,
            lease=True,
        )
        with session_lock:
            session_tokens = getattr(session, "conversation_tokens", None)
            session_messages = getattr(session, "conversation_messages", None)
            rollback_tokens = None if session_tokens is None else list(session_tokens)
            rollback_messages = (
                [] if session_messages is None else [dict(message) for message in session_messages]
            )
            if vote_options:
                rollback_stats = (
                    session.last_prompt_tokens, session.last_truncated_tokens,
                    session.last_compressed_tokens, session.last_summary_tokens,
                )
            common = {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "logits_softcap": logits_softcap,
                "repetition_penalty": repetition_penalty,
                "presence_penalty": presence_penalty,
                "frequency_penalty": frequency_penalty,
                "seed": seed,
                "max_context_tokens": self.nanochat_server.max_context_tokens,
                "summary_compression_tokens": self.nanochat_server.summary_compression_tokens,
            }
            try:
                if vote_options:
                    response = session.generate_self_consistent_reply(**common, **vote_options)
                    has_reply = response.self_consistency.selected_index is not None
                else:
                    response = session.generate_reply(**common)
                    has_reply = True
                compact_history = getattr(session, "compact_history", None)
                if has_reply and callable(compact_history):
                    compact_history(
                        max_messages=getattr(self.nanochat_server, "max_session_messages", 64),
                        max_chars=getattr(self.nanochat_server, "max_session_chars", 100_000),
                    )
                response_tokens = len(response.token_ids)
                response_payload = {
                    "response": response.text if has_reply else None,
                    "session_id": session_id,
                    "session_persistent": not self.nanochat_server.stateless,
                    "tokens": response_tokens,
                    "prompt_tokens": response.prompt_tokens,
                    "truncated_tokens": response.truncated_tokens,
                    "compressed_tokens": response.compressed_tokens,
                    "summary_tokens": response.summary_tokens,
                }
                if vote_options:
                    response_payload.update(_self_consistency_payload(response), completion_tokens=response.completion_tokens)
                # Keep the per-session lock through delivery. Otherwise a
                # disconnect can commit an unseen turn, and a later request
                # may race past any attempted rollback.
                self._send_json(200, response_payload)
            except Exception as exc:
                if not vote_options and not isinstance(exc, ClientDisconnected):
                    raise
                if rollback_tokens is not None:
                    session.conversation_tokens = rollback_tokens
                if session_messages is not None:
                    session.conversation_messages = rollback_messages
                if vote_options:
                    (
                        session.last_prompt_tokens, session.last_truncated_tokens,
                        session.last_compressed_tokens, session.last_summary_tokens,
                    ) = rollback_stats
                raise

    def _openai_content_to_text(self, content, message_index):
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part_index, part in enumerate(content):
                if not isinstance(part, dict):
                    raise ValueError(
                        f"messages[{message_index}].content[{part_index}] must be an object"
                    )
                part_type = part.get("type")
                if part_type != "text":
                    raise ValueError(
                        f"messages[{message_index}].content[{part_index}].type must be 'text'; "
                        f"got {part_type!r}"
                    )
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValueError(
                        f"messages[{message_index}].content[{part_index}].text must be a string"
                    )
                parts.append(text)
            return "".join(parts)
        raise ValueError(f"messages[{message_index}].content must be a string or text-part array")

    def _openai_messages_from_payload(self, messages):
        if not isinstance(messages, list) or not messages:
            raise ValueError("field 'messages' must be a non-empty array")
        normalized = []
        instruction_parts = []
        for i, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ValueError(f"messages[{i}] must be an object")
            role = message.get("role")
            content = message.get("content")
            if role not in {"system", "developer", "user", "assistant"}:
                raise ValueError(
                    f"messages[{i}].role must be system, developer, user, or assistant"
                )
            text = self._openai_content_to_text(content, i)
            if role in {"system", "developer"}:
                instruction_parts.append(text)
            else:
                normalized.append({"role": role, "content": text})
        # project has one leading system slot and no developer role. Fold all
        # higher-priority instruction messages into that slot before handing
        # the conversation to the tokenizer instead of accepting developer
        # above and failing later with an unrelated 400.
        if instruction_parts:
            normalized.insert(
                0,
                {
                    "role": "system",
                    "content": "\n\n".join(part for part in instruction_parts if part),
                },
            )
        text_chars = sum(len(message["content"]) for message in normalized)
        if text_chars == 0:
            raise ValueError("messages must contain non-empty text content")
        if text_chars > self.nanochat_server.max_prompt_chars:
            raise ValueError(
                f"messages text must be <= {self.nanochat_server.max_prompt_chars} characters"
            )
        return normalized

    def _openai_usage(self, prompt_tokens, completion_tokens, *, reasoning_tokens=None):
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        if reasoning_tokens is not None:
            usage["completion_tokens_details"] = {
                "reasoning_tokens": reasoning_tokens,
            }
        return usage

    def _openai_chunk(
        self, request_id, model, delta, finish_reason=None, *, index=0, nanochat=None
    ):
        payload = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": index,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }
        if nanochat is not None:
            payload["nanochat"] = nanochat
        return payload

    @_session_lease_scope
    def _handle_openai_chat_completions(self, payload):
        model_name = payload.get("model", self.nanochat_server.openai_model)
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("field 'model' must be a non-empty string when provided")
        if model_name != self.nanochat_server.openai_model:
            raise ValueError(
                f"field 'model' must equal the deployed model {self.nanochat_server.openai_model!r}"
            )
        allowed_fields = {
            "model", "messages", "max_completion_tokens", "max_tokens", "temperature",
            "top_k", "top_p", "logits_softcap", "repetition_penalty", "presence_penalty",
            "frequency_penalty", "seed", "stop", "stream", "n", "session_id", "response_format",
        } | _SELF_CONSISTENCY_FIELDS
        unsupported = sorted(payload.keys() - allowed_fields)
        if unsupported:
            raise ValueError("unsupported OpenAI request field(s): " + ", ".join(unsupported))
        if "max_completion_tokens" in payload and "max_tokens" in payload:
            raise ValueError("provide only one of max_tokens and max_completion_tokens")
        if "max_completion_tokens" in payload:
            payload = {**payload, "max_tokens": payload["max_completion_tokens"]}
        messages = self._openai_messages_from_payload(payload.get("messages"))
        vote_options = _parse_self_consistency(payload)
        max_tokens = _bounded_int(
            payload,
            "max_tokens",
            self.nanochat_server.max_tokens,
            minimum=1,
            maximum=self.nanochat_server.max_client_max_tokens,
        )
        temperature = _bounded_float(
            payload, "temperature", DEFAULT_TEMPERATURE if vote_options else self.nanochat_server.temperature,
            minimum=0.0, maximum=5.0,
        )
        top_k = _bounded_int(payload, "top_k", self.nanochat_server.top_k, minimum=0, maximum=10000)
        top_p = _bounded_float(
            payload, "top_p", self.nanochat_server.top_p, minimum=0.000001, maximum=1.0
        )
        logits_softcap = _bounded_float(
            payload,
            "logits_softcap",
            self.nanochat_server.logits_softcap,
            minimum=0.0,
            maximum=1000.0,
        )
        repetition_penalty = _bounded_float(
            payload,
            "repetition_penalty",
            self.nanochat_server.repetition_penalty,
            minimum=0.01,
            maximum=10.0,
        )
        presence_penalty = _bounded_float(
            payload,
            "presence_penalty",
            self.nanochat_server.presence_penalty,
            minimum=-2.0,
            maximum=2.0,
        )
        frequency_penalty = _bounded_float(
            payload,
            "frequency_penalty",
            self.nanochat_server.frequency_penalty,
            minimum=-2.0,
            maximum=2.0,
        )
        seed = _bounded_int(
            payload, "seed", DEFAULT_SEED if vote_options else self.nanochat_server.seed, minimum=0, maximum=2**63 - 1,
        )
        stop_token_ids = _parse_openai_stop(payload, self.nanochat_server.tokenizer)
        stream = payload.get("stream", False)
        if not isinstance(stream, bool):
            raise ValueError("field 'stream' must be a boolean")
        n = _bounded_int(
            payload,
            "n",
            1,
            minimum=1,
            maximum=getattr(self.nanochat_server, "max_openai_n", 8),
        )
        if vote_options:
            if n != 1:
                raise ValueError("self_consistency requires n=1")
            validate_self_consistency(**vote_options, temperature=temperature)
        if stream and n != 1:
            raise ValueError("stream=true currently requires n=1")
        structured = prepare_response_format(payload["response_format"]) if "response_format" in payload else None
        if structured is not None and stream:
            raise ValueError("structured response_format currently requires stream=false")
        problem = messages[-1].get("content") if messages[-1].get("role") == "user" else None
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError("messages must end with a non-empty user message")
        if structured is not None:
            instruction, _ = structured
            if sum(len(message["content"]) for message in messages) + len(instruction) > self.nanochat_server.max_prompt_chars:
                raise ValueError("messages and response_format exceed the prompt character limit")
            messages[-1]["content"] += instruction
        _session_id, session, session_lock = self._get_openai_session_entry(
            payload.get("session_id"),
            lease=True,
        )
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        generation_kwargs = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "logits_softcap": logits_softcap,
            "repetition_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "seed": seed,
            "max_context_tokens": self.nanochat_server.max_context_tokens,
            "summary_compression_tokens": self.nanochat_server.summary_compression_tokens,
            "stop_token_ids": stop_token_ids,
        }
        if stream:
            with session_lock:
                prompt_fit = _render_direct_prompt_fit(
                    session,
                    messages,
                    max_context_tokens=self.nanochat_server.max_context_tokens,
                    max_new_tokens=max_tokens,
                    summary_compression_tokens=self.nanochat_server.summary_compression_tokens,
                )
            self._send_sse_headers()
            self._write_sse(self._openai_chunk(request_id, model_name, {"role": "assistant"}))
            streamed_token_count = 0
            with session_lock:
                token_stream = session.stream_messages(
                    messages=messages,
                    prompt_fit=prompt_fit,
                    **generation_kwargs,
                )
                try:
                    for _token, token_text in token_stream:
                        streamed_token_count += 1
                        if token_text:
                            self._write_sse(
                                self._openai_chunk(request_id, model_name, {"content": token_text})
                            )
                finally:
                    close_stream = getattr(token_stream, "close", None)
                    if callable(close_stream):
                        close_stream()
            _completion_tokens, finish_reason = _openai_completion_accounting(
                streamed_token_count,
                max_tokens,
            )
            self._write_sse(
                self._openai_chunk(
                    request_id,
                    model_name,
                    {},
                    finish_reason=finish_reason,
                )
            )
            self._write_sse("[DONE]")
            return

        actual_seed = seed
        with session_lock:
            prompt_fit = _render_direct_prompt_fit(
                session,
                messages,
                max_context_tokens=self.nanochat_server.max_context_tokens,
                max_new_tokens=max_tokens,
                summary_compression_tokens=self.nanochat_server.summary_compression_tokens,
            )
            if structured is not None and (prompt_fit.truncated_tokens or prompt_fit.compressed_tokens):
                raise ValueError("structured request exceeds the model context budget")
            if vote_options:
                selected = session.generate_messages_self_consistent_reply(
                    messages, prompt_fit=prompt_fit, **generation_kwargs, **vote_options,
                )
                responses = [selected] if selected.self_consistency.selected_index is not None else []
            elif n == 1:
                responses = [
                    session.generate_messages_reply(
                        messages=messages,
                        prompt_fit=prompt_fit,
                        **generation_kwargs,
                    )
                ]
            else:
                responses = session.generate_messages_replies(
                    messages=messages,
                    prompt_fit=prompt_fit,
                    num_samples=n,
                    **generation_kwargs,
                )
        choices = []
        completion_tokens = 0
        for index, item in enumerate(responses):
            if structured is not None:
                validate_structured_completion(item.text, structured[1])
            token_count_with_turn_end = len(item.token_ids)
            item_tokens, finish_reason = _openai_completion_accounting(
                token_count_with_turn_end,
                max_tokens,
            )
            completion_tokens += item_tokens
            choices.append(
                {
                    "index": index,
                    "message": {"role": "assistant", "content": item.text},
                    "finish_reason": finish_reason,
                }
            )
        if vote_options:
            completion_tokens = selected.completion_tokens
        else:
            selected = responses[0]
        prompt_tokens = selected.prompt_tokens
        truncated_tokens = selected.truncated_tokens
        compressed_tokens = selected.compressed_tokens
        summary_tokens = selected.summary_tokens
        identity_sampling = {
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "logits_softcap": logits_softcap,
            "repetition_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "seed": actual_seed,
            "stop_token_ids": stop_token_ids,
        }
        if vote_options:
            identity_sampling.update(self_consistency=True, **vote_options)
        nanochat_payload = {
            "prompt_truncated_tokens": truncated_tokens,
            "prompt_compressed_tokens": compressed_tokens,
            "summary_tokens": summary_tokens,
            "max_context_tokens": self.nanochat_server.max_context_tokens,
            "summary_compression_tokens": self.nanochat_server.summary_compression_tokens,
            "sampling": {
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "logits_softcap": logits_softcap,
                "repetition_penalty": repetition_penalty,
                "presence_penalty": presence_penalty,
                "frequency_penalty": frequency_penalty,
                "seed": actual_seed,
            },
            "sampling_identity": build_sampling_identity(
                checkpoint_sha256=self.nanochat_server.checkpoint_sha256,
                tokenizer_fingerprint=self.nanochat_server.tokenizer_fingerprint,
                prompt_tokens=prompt_fit.tokens,
                sampling=identity_sampling,
                max_tokens=max_tokens,
                max_context_tokens=self.nanochat_server.max_context_tokens,
                device_type=getattr(
                    getattr(self.nanochat_server.engine, "device", None), "type", ""
                ),
                attention_backend=None,
                kv_cache=(
                    "continuous_prefix"
                    if getattr(self.nanochat_server, "continuous_batching", False)
                    else "legacy"
                ),
                adapter=package_identity(getattr(self.nanochat_server, "deployment_artifact_sha256", None)) or None,
                policy_version=None,
                request_id=request_id,
            ),
        }
        self._send_json(
            200,
            {
                "id": request_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": choices,
                "usage": self._openai_usage(prompt_tokens, completion_tokens),
                "nanochat": nanochat_payload,
                **(_self_consistency_payload(selected) if vote_options else {}),
            },
        )

    @_session_lease_scope
    def _handle_clear(self, payload):
        session_id = self._normalize_session_id(payload.get("session_id"), default="default")
        with self.nanochat_server.sessions_lock:
            self._purge_expired_generated_sessions()
            session = self.nanochat_server.sessions.get(session_id)
            session_lock = self.nanochat_server.session_locks.get(session_id)
            if session is not None and session_lock is None:
                session_lock = self._new_session_lock()
                self.nanochat_server.session_locks[session_id] = session_lock
            if session is not None:
                self._lease_session_locked(session_id, session)
        if session is not None:
            assert session_lock is not None
            with session_lock:
                session.clear()
        self._send_json(200, {"ok": True, "session_id": session_id})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serve nanochat over a small JSON HTTP API")
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument(
        "--source",
        type=str,
        choices=["base", "mid", "sft", "dpo", "rl"],
        help="checkpoint family to load (default: sft)",
    )
    model_source.add_argument("--model-package", help="authenticated TorchAO INT8 package directory")
    parser.add_argument("--model-tag", type=str, default=None, help="checkpoint model tag")
    parser.add_argument(
        "--step", type=parse_checkpoint_step, default=None, help="checkpoint step (or 'best')"
    )
    parser.add_argument(
        "--device-type",
        type=str,
        default="",
        choices=["", "cuda", "cpu", "mps"],
        help="device type; empty = autodetect",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="HTTP bind host")
    parser.add_argument("--port", type=int, default=8000, help="HTTP bind port")
    parser.add_argument(
        "--request-queue-size",
        type=int,
        default=128,
        help="TCP listen backlog for concurrent requests",
    )
    parser.add_argument(
        "--max-worker-threads", type=int, default=64, help="maximum concurrent HTTP handler threads"
    )
    parser.add_argument(
        "--socket-timeout-seconds",
        type=float,
        default=30.0,
        help="per-connection read/write timeout",
    )
    add_batching_cli_arguments(parser)
    add_openai_cli_arguments(parser)
    parser.add_argument("--max-tokens", type=int, default=256, help="default generation cap")
    parser.add_argument(
        "--max-client-max-tokens",
        type=int,
        default=1024,
        help="largest max_tokens value accepted from clients",
    )
    parser.add_argument(
        "--max-body-bytes", type=int, default=1_000_000, help="largest JSON request body accepted"
    )
    parser.add_argument(
        "--max-prompt-chars", type=int, default=20_000, help="largest prompt string accepted"
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=1024,
        help="maximum persistent /chat and named OpenAI sessions retained in memory",
    )
    parser.add_argument(
        "--session-ttl-seconds",
        type=int,
        default=3600,
        help="idle lifetime of server-generated /chat sessions",
    )
    parser.add_argument(
        "--max-session-messages",
        type=int,
        default=64,
        help="maximum retained messages per persistent session",
    )
    parser.add_argument(
        "--max-session-chars",
        type=int,
        default=100_000,
        help="maximum retained message characters per persistent session",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=0,
        help="largest prompt+completion context window; 0 = use checkpoint sequence_len, non-zero calls set_context_length()",
    )
    parser.add_argument(
        "--summary-compression-tokens",
        type=int,
        default=DEFAULT_SUMMARY_COMPRESSION_TOKENS,
        help=(
            "summary tokens generated for older context when a prompt exceeds the "
            "context window; 0 disables summary compression"
        ),
    )
    parser.add_argument(
        "--temperature", type=float, default=0.6, help="default sampling temperature"
    )
    parser.add_argument("--top-k", type=int, default=50, help="default top-k sampling")
    parser.add_argument(
        "--top-p", type=float, default=1.0, help="default nucleus sampling probability"
    )
    parser.add_argument(
        "--logits-softcap",
        type=float,
        default=0.0,
        help="default decode-only logits soft cap in [0, 1000]; 0 disables it",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="default repetition penalty; 1.0 disables it",
    )
    parser.add_argument(
        "--presence-penalty", type=float, default=0.0, help="default OpenAI-style presence penalty"
    )
    parser.add_argument(
        "--frequency-penalty",
        type=float,
        default=0.0,
        help="default OpenAI-style frequency penalty",
    )
    parser.add_argument("--seed", type=int, default=42, help="default sampling seed")
    parser.add_argument(
        "--openai-model",
        type=str,
        default="nanochat-local",
        help="model name reported by /v1/chat/completions",
    )
    parser.add_argument(
        "--stateless", action="store_true", help="do not keep conversation history between requests"
    )
    parser.add_argument(
        "--cors-origin",
        type=str,
        default="",
        help="explicit Access-Control-Allow-Origin value; empty disables CORS",
    )
    parser.add_argument(
        "--api-key-env",
        type=str,
        default="NANOCHAT_API_KEY",
        help="environment variable containing the bearer token; required for non-loopback hosts",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress per-request access logs")
    args = parser.parse_args(argv)
    if args.model_package is not None:
        if args.model_tag is not None or args.step is not None:
            parser.error("--model-package cannot be combined with --model-tag or --step")
        if args.device_type not in {"", "cuda"}:
            parser.error("--model-package requires CUDA")
    cli_flags = {
        token.split("=", 1)[0]
        for token in (sys.argv[1:] if argv is None else argv)
        if token.startswith("--")
    }
    apply_serving_preset(args, cli_flags)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if args.request_queue_size < 1:
        parser.error("--request-queue-size must be >= 1")
    if args.max_worker_threads < 1:
        parser.error("--max-worker-threads must be >= 1")
    if not math.isfinite(args.socket_timeout_seconds) or args.socket_timeout_seconds <= 0:
        parser.error("--socket-timeout-seconds must be positive and finite")
    validate_batching_cli_arguments(args, parser)
    validate_openai_cli_arguments(args, parser)
    if args.max_client_max_tokens < args.max_tokens:
        parser.error("--max-client-max-tokens must be >= --max-tokens")
    if args.max_body_bytes < 1:
        parser.error("--max-body-bytes must be >= 1")
    if args.max_prompt_chars < 1:
        parser.error("--max-prompt-chars must be >= 1")
    if not (0.0 <= args.temperature <= 5.0):
        parser.error("--temperature must be between 0 and 5")
    if not (0.0 < args.top_p <= 1.0):
        parser.error("--top-p must be in (0, 1]")
    if args.top_k < 0:
        parser.error("--top-k must be >= 0")
    if not (0.0 <= args.logits_softcap <= 1000.0):
        parser.error("--logits-softcap must be between 0 and 1000")
    if not (0.01 <= args.repetition_penalty <= 10.0):
        parser.error("--repetition-penalty must be between 0.01 and 10")
    if not (-2.0 <= args.presence_penalty <= 2.0):
        parser.error("--presence-penalty must be between -2 and 2")
    if not (-2.0 <= args.frequency_penalty <= 2.0):
        parser.error("--frequency-penalty must be between -2 and 2")
    if args.max_context_tokens < 0:
        parser.error("--max-context-tokens must be >= 0")
    if args.summary_compression_tokens < 0:
        parser.error("--summary-compression-tokens must be >= 0")
    if args.max_sessions < 1:
        parser.error("--max-sessions must be >= 1")
    if args.session_ttl_seconds < 1:
        parser.error("--session-ttl-seconds must be >= 1")
    if args.max_session_messages < 2:
        parser.error("--max-session-messages must be >= 2")
    if args.max_session_chars < 256:
        parser.error("--max-session-chars must be >= 256")
    if args.max_context_tokens and args.max_context_tokens < args.max_client_max_tokens + 4:
        parser.error("--max-context-tokens must be at least --max-client-max-tokens + 4")
    if not args.api_key_env or not args.api_key_env.isidentifier():
        parser.error("--api-key-env must be a valid environment variable name")
    if not isinstance(args.openai_model, str) or not args.openai_model.strip():
        parser.error("--openai-model must be a non-empty string")
    api_key = os.environ.get(args.api_key_env)
    try:
        loopback_host = args.host == "localhost" or ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback_host = False
    if not loopback_host and not api_key:
        parser.error(
            f"non-loopback --host requires a bearer token in environment variable {args.api_key_env}"
        )

    bootstrap_session, meta = load_serving_session(args)
    try:
        serving_identity = serving_identity_from_meta(meta)
    except (TypeError, ValueError) as exc:
        parser.error(f"invalid loaded checkpoint identity: {exc}")
    effective_max_context_tokens = resolve_serving_context(bootstrap_session, args, parser)
    if (
        args.summary_compression_tokens
        and args.summary_compression_tokens >= effective_max_context_tokens
    ):
        parser.error("--summary-compression-tokens must be smaller than the effective context")
    validate_loaded_batching_runtime(bootstrap_session, args, parser)
    args.prefix_cache_namespace = {
        "checkpoint_sha256": serving_identity[CHECKPOINT_SHA256_KEY],
        "tokenizer_fingerprint": serving_identity[TOKENIZER_FINGERPRINT_KEY],
        "max_context_tokens": effective_max_context_tokens,
        "kv_cache_dtype": getattr(args, "kv_cache_dtype", "compute"),
        "policy_version": "serve_http.v1",
        **package_identity(serving_identity.get("deployment_artifact_sha256")),
    }
    serving_engine = build_serving_engine(bootstrap_session, args)
    server = None
    try:
        server = NanoChatHTTPServer(
            (args.host, args.port),
            NanoChatHandler,
            request_queue_size=args.request_queue_size,
            max_worker_threads=args.max_worker_threads,
            socket_timeout_seconds=args.socket_timeout_seconds,
        )
        server.engine = serving_engine
        server.tokenizer = bootstrap_session.tokenizer
        server.source = serving_identity["source"]
        server.model_tag = serving_identity["model_tag"]
        server.step = serving_identity["step"]
        server.checkpoint_sha256 = serving_identity[CHECKPOINT_SHA256_KEY]
        server.tokenizer_fingerprint = serving_identity[TOKENIZER_FINGERPRINT_KEY]
        server.deployment_artifact_sha256 = serving_identity.get("deployment_artifact_sha256")
        server.max_tokens = args.max_tokens
        server.max_client_max_tokens = args.max_client_max_tokens
        server.max_body_bytes = args.max_body_bytes
        server.max_prompt_chars = args.max_prompt_chars
        server.max_sessions = args.max_sessions
        server.session_ttl_seconds = args.session_ttl_seconds
        server.max_session_messages = args.max_session_messages
        server.max_session_chars = args.max_session_chars
        server.max_context_tokens = effective_max_context_tokens
        server.summary_compression_tokens = args.summary_compression_tokens
        server.temperature = args.temperature
        server.top_k = args.top_k
        server.top_p = args.top_p
        server.logits_softcap = args.logits_softcap
        server.repetition_penalty = args.repetition_penalty
        server.presence_penalty = args.presence_penalty
        server.frequency_penalty = args.frequency_penalty
        server.seed = args.seed
        server.openai_model = args.openai_model
        server.stateless = args.stateless
        server.continuous_batching = args.continuous_batching
        server.max_openai_n = args.max_openai_n
        server.cors_origin = args.cors_origin
        server.api_key = api_key
        server.quiet = args.quiet

        if args.continuous_batching:
            batching_mode = "continuous"
        else:
            batching_mode = "threaded legacy"
        print(
            f"Serving nanochat on http://{args.host}:{args.port} "
            f"({batching_mode}, request_queue_size={args.request_queue_size})"
        )
        print('POST /chat with JSON: {"prompt": "hello"}')
        print("POST /v1/chat/completions with OpenAI-compatible JSON")
        server.serve_forever()
    finally:
        if server is not None:
            server.server_close()
        close_serving_engine(serving_engine)


if __name__ == "__main__":
    main()

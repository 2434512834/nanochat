"""Closed-loop HTTP benchmark for a streaming chat-completions endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from eval.infer_bench import percentile


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def native_metrics(lines, start, clock=perf_counter):
    times = []
    reason = None
    identity = None
    for line in lines:
        event = json.loads(line)
        if reason or "error" in event or type(event.get("token_id")) is not int or event["token_id"] < 0:
            raise ValueError("Invalid native token stream")
        if times and identity != event.get("request_id"):
            raise ValueError("Interleaved request IDs")
        identity = event.get("request_id")
        times.append(clock() - start)
        reason = event["finish_reason"]
    if reason not in ("length", "stop", "bos", "eos"):
        raise ValueError("Missing native terminal event")
    return dict(first_content_sec=times[0], last_content_sec=times[-1], request_sec=clock()-start,
                finish_reason=reason, content_events=len(times), completion_tokens=len(times),
                event_gaps_sec=[b-a for a,b in zip(times,times[1:])],
                estimated_tpot_sec=(times[-1]-times[0])/(len(times)-1) if len(times)>1 else None)


def stream_metrics(lines, start, clock=perf_counter):
    """Count nonempty content events separately from server-reported tokens."""
    times = []
    tokens = reason = None
    for line in lines:
        line = line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError("server error event")
        usage = event.get("usage") or {}
        if "completion_tokens" in usage:
            tokens = usage["completion_tokens"]
            if type(tokens) is not int or tokens < 0:
                raise ValueError("invalid completion token count")
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("expected one candidate per request")
            if (choice.get("delta") or {}).get("content"):
                times.append(clock() - start)
            reason = choice.get("finish_reason") or reason
    else:
        raise ValueError("stream ended before [DONE]")
    if not times:
        raise ValueError("stream has no text")
    return {
        "first_content_sec": times[0], "last_content_sec": times[-1],
        "request_sec": clock() - start, "finish_reason": reason,
        "content_events": len(times), "completion_tokens": tokens,
        "event_gaps_sec": [b - a for a, b in zip(times, times[1:])],
        "estimated_tpot_sec": ((times[-1] - times[0]) / (tokens - 1)
                               if tokens and tokens > 1 and len(times) > 1 else None),
    }


def run_batch(send, count, concurrency):
    def one(index):
        started = perf_counter()
        try:
            result = send(index, started)
        except (OSError, ValueError, TypeError, AttributeError) as error:
            result = {"error": type(error).__name__, "elapsed_sec": perf_counter() - started}
        return {"id": index, "start_sec": started - start, **result}

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(one, range(count)))
    duration = perf_counter() - start
    ok = [r for r in rows if "error" not in r]
    samples = {k: [r[k] for r in ok if r[k] is not None]
               for k in ("first_content_sec", "request_sec", "estimated_tpot_sec")}
    samples["content_event_gap_sec"] = [gap for r in ok for gap in r["event_gaps_sec"]]
    return {
        "wall_sec": duration, "successes": len(ok), "failures": count - len(ok),
        "successful_requests_per_sec": len(ok) / duration,
        "completion_tokens_per_sec": (sum(r["completion_tokens"] for r in ok) / duration
                                      if ok and all(r["completion_tokens"] is not None for r in ok) else None),
        "latency": {k: {"count": len(v), "p50": percentile(v, .5), "p95": percentile(v, .95)}
                    for k, v in samples.items()},
        "requests": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Full HTTP(S) chat completions URL")
    parser.add_argument("--model")
    parser.add_argument("--protocol", choices=("native","openai"), default="openai")
    parser.add_argument("--prompts", type=Path, required=True, help="UTF-8, one prompt per line")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument(
        "--api-key-env", help="Explicit environment variable containing a bearer token"
    )
    parser.add_argument("--no-usage", action="store_true")
    args = parser.parse_args()
    if args.protocol == "openai" and not args.model:
        parser.error("OpenAI protocol requires --model")
    if args.protocol == "native" and urlsplit(args.url).path in ("", "/"):
        args.url = args.url.rstrip("/") + "/generate"
    url = urlsplit(args.url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
    ):
        parser.error("expected HTTP(S) endpoint without embedded credentials")
    if (
        not 1 <= args.concurrency <= args.requests
        or args.warmup < 0
        or args.max_new_tokens < 1
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error("invalid concurrency, request count, warmup, token limit or timeout")
    raw = args.prompts.read_bytes()
    prompts = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not prompts:
        parser.error("no prompts")
    headers = {"Content-Type": "application/json", "Accept": "application/x-ndjson" if args.protocol=="native" else "text/event-stream"}
    if args.api_key_env:
        if url.scheme != "https" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
            parser.error("Use HTTPS for remote bearer authentication")
        headers["Authorization"] = "Bearer " + os.environ[args.api_key_env]

    def send(i, start):
        body = dict(model=args.model, stream=True, temperature=0, max_tokens=args.max_new_tokens,
                    messages=[dict(role="user", content=prompts[i % len(prompts)])])
        if args.protocol=="native":
            body=dict(prompt=prompts[i % len(prompts)],max_new_tokens=args.max_new_tokens)
        elif not args.no_usage:
            body["stream_options"] = {"include_usage": True}
        request = Request(args.url, json.dumps(body).encode(), headers=headers)
        with build_opener(NoRedirect).open(request, timeout=args.timeout) as response:
            return (native_metrics if args.protocol=="native" else stream_metrics)(response, start)

    for i in range(args.warmup):
        send(i, perf_counter())
    report = run_batch(send, args.requests, args.concurrency)
    report.update(protocol=args.protocol, model=args.model, concurrency=args.concurrency, warmup=args.warmup,
                  max_new_tokens=args.max_new_tokens, prompts_sha256=hashlib.sha256(raw).hexdigest(),
                  note="Sampled token IDs including terminal IDs." if args.protocol=="native" else "Client wall times. Content events can contain multiple tokens. TPOT uses server usage.")
    print(json.dumps(report, allow_nan=False))
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())

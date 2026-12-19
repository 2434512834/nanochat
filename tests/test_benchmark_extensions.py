import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from threading import Barrier, Thread

import pytest

from scripts import online_bench, eval_matrix, infer_bench


def test_stream_missing_usage_and_partial_stream():
    lines = [b'data: {"choices":[{"delta":{"content":"a"}}]}'] * 2
    result = online_bench.stream_metrics([*lines, b"data: [DONE]"], 1, iter([2, 4, 5]).__next__)
    assert result["estimated_tpot_sec"] is None
    assert result["event_gaps_sec"] == [2]
    with pytest.raises(ValueError, match="before"):
        online_bench.stream_metrics(lines, 0)


def test_online_concurrent_requests(tmp_path, monkeypatch, capsys):
    barrier = Barrier(2, timeout=5)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert data["stream"] and data["stream_options"]["include_usage"]
            barrier.wait()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                             b'data: {"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}]}\n\n'
                             b'data: {"choices":[],"usage":{"completion_tokens":3}}\n\ndata: [DONE]\n\n')

    prompts = tmp_path / "examples"
    prompts.write_text("你好\n测试", encoding="utf-8")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setattr(sys, "argv", ["bench", "--url", f"http://127.0.0.1:{server.server_port}/chat",
                                "--model", "tiny", "--concurrency", "2", "--requests", "4",
                                "--prompts", str(prompts), "--warmup", "0"])
            assert online_bench.main() == 0
        finally:
            server.shutdown()
            thread.join()
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["successes"] == 4
    for row in report["requests"]:
        assert row["estimated_tpot_sec"] == row["event_gaps_sec"][0] / 2


def test_matched_benchmark_comparison():
    row = dict(mode="natural", batch_size=1, ttft_sec=2, decode_step_p50_sec=None,
               request_tpot_p50_sec=None, request_tpot_p95_sec=None,
               valid_output_tok_per_sec=10, peak_vram_allocated_bytes=100)
    old = dict(sweep=[row], timing_version=2, prompt_sha256="abc", temperature=0, decode_tokens=1, seed=42)
    new = dict(old, sweep=[dict(row, ttft_sec=1)])
    result = infer_bench.compare_sweeps(old, new)[0]["change_percent"]
    assert result["ttft_sec"] == -50 and result["request_tpot_p50_sec"] is None
    with pytest.raises(ValueError, match="prompt"):
        infer_bench.compare_sweeps(old, dict(new, prompt_sha256="changed"))


def test_eval_matrix_real_checkpoint(tmp_path, monkeypatch):
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.fixed_eval import sha256_file
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import RustBPETokenizer

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    tokenizer = RustBPETokenizer.train_from_iterator(iter(["Hi A\n"] * 4), vocab_size=265)
    config = GPTConfig(sequence_len=512, vocab_size=tokenizer.get_vocab_size(), n_layer=1,
                       n_head=1, n_kv_head=1, n_embd=32, window_pattern="L", compute_dtype="float32")
    model = GPT(config)
    model.init_weights()
    ckpt = tmp_path / "ckpt"
    save_checkpoint(ckpt, 1, model.state_dict(), None, {"model_config": asdict(config)}, tokenizer=tokenizer)
    suite = Path(__file__).resolve().parents[1] / "eval/zh_multiturn_dev_v1.jsonl"
    out = tmp_path / "reports"
    eval_matrix.main(["--checkpoint-dir", str(ckpt), "--step", "1", "--output-dir", str(out),
                      "--suite", str(suite), "--suite-sha256", sha256_file(suite), "--device-type", "cpu",
                      "--attention-backend", "sdpa", "--max-new-tokens", "2"])
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["runs"]) == len(summary["contrasts"]) == 4
    assert len({run["protocol_sha256"] for run in summary["runs"].values()}) == 4
    assert summary["runs"]["self_off"]["tool_tokens"] == 0
    assert summary["contrasts"]["calculator_minus_off_gold"]["changed_prompts"] == []

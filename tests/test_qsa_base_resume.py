"""Run the opt-in CPU QSA selector through real BASE checkpoints and SIGTERM."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import torch

import test_base_four_step_resume as replay
import test_base_signal_resume as base


_OPTIONS = dict(qsa_budget=8, qsa_kv_heads=2, qsa_attention_backend="compact",
                qsa_index_backend="tiled", qsa_index_tile=3, qsa_streaming_topk=True,
                qsa_selected_backward=True, qsa_compact_indices=True, qsa_index_reuse=True)

_TRACE_QSA = """
from nanochat.attention.qsa import QwenSparseAttention
from nanochat.attention.qsa_index import _SelectedScores
attend = QwenSparseAttention._attend_selected
def observed_attention(self, query, keys, values, ids, bias, *args, **kwargs):
    assert self.index_backend == "tiled" and self.streaming_topk and self.index_reuse
    assert self.index_tile == 3 and ids.dtype == torch.int32
    print("QSA_COMPACT")
    return attend(self, query, keys, values, ids, bias, *args, **kwargs)
QwenSparseAttention._attend_selected = observed_attention
selected_backward = _SelectedScores.backward
def observed_backward(ctx, grad):
    result = selected_backward(ctx, grad)
    assert all(torch.isfinite(t).all() for t in result[:2])
    print("QSA_SELECTED_BACKWARD")
    return result
_SelectedScores.backward = staticmethod(observed_backward)
"""


def _packed_shard(path, *, offset):
    path.parent.mkdir(parents=True)
    # Two complete documents per sequence, each longer than the QSA budget.
    texts = [f"q{offset+i:03}abcde01234" for i in range(16)]
    pq.write_table(pa.table({"text": texts}), path, row_group_size=4)


def test_qsa_base_four_updates_match_two_plus_two(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOCHAT_STRICT_REPLAY", "1")
    monkeypatch.setattr(base, "_write_shard", _packed_shard)
    full, part, args = replay._prepare(tmp_path, monkeypatch, replay._OBSERVE + _TRACE_QSA)
    replacements = dict(depth=4, aspect_ratio=16, head_dim=16, attention="gdn+qsa",
                        max_seq_len=32, total_batch_size=64, eval_tokens=64)
    args.remove("--attention-dropout=.2")
    for name, value in replacements.items():
        flag = "--" + name.replace("_", "-") + "="
        i = next(i for i, arg in enumerate(args) if arg.startswith(flag))
        args[i] = flag + str(value)
    args.append("--reset-document-positions")
    switches = ["--" + name.replace("_", "-") + ("" if value is True else f"={value}")
                for name, value in _OPTIONS.items()]

    def run(root, resume=False):
        # On resume the checkpoint must restore the selector without any QSA flags.
        flags = ["--resume-from-step=2"] if resume else switches
        result = base._run_training([*args, *flags], base_dir=root, send_signal=False,
                                    offline=True, profile=False)
        assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-2000:]
        assert "QSA_COMPACT" in result.stdout and "QSA_SELECTED_BACKWARD" in result.stdout

    run(full)
    with monkeypatch.context() as env:
        env.setenv("EXIT_AT_TWO", "1")
        run(part)
    directory = part / "base_checkpoints" / "trajectory"
    assert replay.checkpoints.find_last_step(directory, purpose="resume") == 2
    boundary = json.loads((directory / "meta_000002.json").read_bytes())
    assert boundary["optimization_run"]["status"] == "signal_stopped"
    run(part, resume=True)

    previous = None
    for step in range(1, 5):
        observed = [json.loads((r / f"observed-{step}.json").read_bytes()) for r in (full, part)]
        replay._exact(*observed)
        event = observed[0]
        assert event["step"] == step and len(event["consumed"]) == 2
        assert 0 < event["valid_targets"] < 64
        gradients = [torch.load(r / f"observed-{step}.pt", weights_only=True) for r in (full, part)]
        replay._exact(*gradients)
        flat = torch.cat([g.flatten() for group in gradients[0] for g in group if g is not None])
        assert torch.isfinite(flat.norm()) and flat.count_nonzero()
        left, right = [replay.checkpoints.load_checkpoint_with_tokenizer(
            r / "base_checkpoints" / "trajectory", step, torch.device("cpu"), load_optimizer=True)
            for r in (full, part)]
        replay._exact(left[:2], right[:2])
        base._assert_trajectory_state(left[2], right[2])
        for key in ("model_config", "model_config_sha256", "training_schedule", "precision_policy"):
            replay._exact(left[2][key], right[2][key])
        assert _OPTIONS.items() <= right[2]["model_config"].items()
        observed = right[2]["training_policy"]["attention_preflight"]["qsa_observed"]
        assert observed["attention"] == {"3": "compact"}
        assert observed["index"] == {"3": "tiled"}
        assert observed["gdn"] == dict.fromkeys(("0", "1", "2"), "scan")
        assert right[2]["checkpoint_file_integrity"] == "sha256_model_and_optimizer"
        assert right[1]["state"] and right[2]["loop_state"]["total_overflows"] == 0
        weights = [right[0][f"transformer.h.3.attn.{name}.weight"]
                   for name in ("index_q", "index_k", "c_proj")]
        assert all(w.isfinite().all() for w in weights)
        if previous is not None:
            assert all(not torch.equal(a, b) for a, b in zip(weights, previous, strict=True))
        previous = weights
        print("QSA update", step, "loss", event["loss_nats_sum"] / event["valid_targets"],
              "valid", event["valid_targets"], "gradient norm", flat.norm().item())
    assert right[2]["optimization_run"]["final_evaluation_complete"]
    replay._exact(left[2]["val_bpb"], right[2]["val_bpb"])

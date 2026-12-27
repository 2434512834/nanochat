"""Coverage, schedules and budget invariants for the named model comparison."""
import json

import pytest
import torch

from scripts.bench_model_attention import (
    PROFILE, batches, catalog, policy, preview_model, resolve_models, schedule,
)


def test_profiles_cover_supplied_mechanisms_and_do_not_guess_unavailable_models():
    profiles = json.loads(PROFILE.read_bytes())
    jobs = catalog()
    assert len(jobs) == 47
    assert len([row for row in profiles["models"] if row["case"] is None]) == 8
    assert resolve_models(jobs, ["Qwen4", "Kimi Linear", "OpenAI GPT-OSS 20B", "OpenAI GPT-OSS 120B"]) == [
        "gdn-qsa", "kda-mla", "gpt-oss"]
    assert resolve_models(jobs, ["Falcon 7B", "Google Gemini 1.0"]) == ["mqa"]
    assert resolve_models(jobs, ["GLM-5.3", "DeepSeek V3.2"]) == ["glm53", "dsa-mla"]
    with pytest.raises(ValueError, match="No configured attention"):
        resolve_models(jobs, ["OpenAI GPT-4"])
    for key, (_, args) in jobs.items():
        assert args.independent_documents and args.reset_document_positions
        assert (args.max_seq_len, args.device_batch_size, args.model_seed, args.data_shuffle_seed) == (2048, 2, 42, 42)
        assert args.text_profile == "native"
        assert args.ffn_activation == "relu2"
        if key == "gpt-oss":
            assert policy(key, args) == "sink"


def test_profiles_preserve_layers_and_window_geometry():
    jobs = catalog()
    def build(key):
        return preview_model(jobs[key][1], 32768, "bfloat16")
    assert build("glm53").config.dsa_index_pattern == "FSSSFSSS"
    assert build("dsa-mla").config.dsa_index_pattern is None
    assert build("gpt3").config.n_kv_head == 8
    assert build("gpt3").window_sizes == [(512, 0), (2048, 0)] * 4
    assert build("gpt-oss").config.n_kv_head == 1
    assert build("gpt-oss").window_sizes == [(127, 0), (2048, 0)] * 4
    assert build("gemma3").window_sizes == [(1023, 0)] * 5 + [(2048, 0), (1023, 0), (2048, 0)]
    jobs = catalog(supplement=True)
    assert set(jobs) == {"baseline", "kda-dsa", "gdn-qsa"}
    assert build("gdn-qsa").config.qsa_multiscale and build("gdn-qsa").config.qsa_adaptive
    assert build("gdn-qsa").transformer.h[0].attn.grouped_values
    assert build("kda-dsa").transformer.h[-1].attn.latent_projection


def test_paired_schedule_does_not_tag_unimplemented_acceleration():
    jobs = catalog()
    pairs = list(schedule(jobs, ["gpt-oss", "baseline", "gdn-swa", "gla", "csa2"], "paired"))
    assert pairs == [("gpt-oss", "sink"), ("baseline", "standard"), ("baseline", "fa2"),
                     ("gdn-swa", "standard"), ("gdn-swa", "fla"), ("gla", "standard"),
                     ("csa2", "standard"), ("csa2", "torch")]
    full = list(schedule(jobs, None, "accelerated"))
    assert full[0] == full[-1] == ("baseline", "fa2")
    assert {key for key, _ in full} == set(jobs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU-resident benchmark inputs")
def test_batches_skip_only_document_transitions_and_share_one_seed():
    x, y, docs = batches(42, 3)
    assert x.shape == y.shape == (3, 2, 2048)
    assert torch.equal(x, batches(42, 3)[0])
    assert torch.equal((y[:, :, :-1] == -1), (docs[:, :-1] != docs[:, 1:]).expand(3, -1, -1))
    assert torch.all(y[:, :, -1] >= 0)
    assert (y != -1).sum() == 4094 * 3
    selected = y[:, :, :-1] != -1
    assert torch.equal(y[:, :, :-1][selected], x[:, :, 1:][selected])

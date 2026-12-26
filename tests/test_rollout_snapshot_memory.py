"""EP sampler lifetime, ordering and canonical queue snapshots."""
from datetime import timedelta
import json
import random
from types import SimpleNamespace
import weakref

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.gpt import GPT
from nanochat.rollout import InvalidReward
from nanochat.rollout.service import Worker, send, snapshot
from nanochat.training_routes import parallel, policy
from test_checkpoint_manager import make_tokenizer, small_config


def _model():
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.compute_dtype = "float32"
    cfg.n_layer, cfg.first_dense_layers = 2, 1
    cfg.experts, cfg.expert_top_k, cfg.router_bias_rate = 4, 2, .02
    net = GPT(cfg)
    net.init_weights()
    net.configure_attention_backend("cpu", "sdpa")
    return net, tok


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("invalid", [False, True])
def test_one_local_sampler_for_retries_released_before_scoring(monkeypatch, prefetch, invalid):
    class Sampler:
        pass

    models, seeds = [], []
    actor, tok = _model()
    actor.expert_parallel = True
    first = ([1, 2, 3], [2, 3, 4])
    second = ([1, 2, 5], [2, 5, 6])
    args = SimpleNamespace(**(policy.DEFAULTS | dict(group_size=2, advantage="grpo", prefetch_groups=prefetch,
                                                    dynamic_retries=1)))

    def materialize(source):
        assert source is actor
        instance = Sampler()
        models.append(weakref.ref(instance))
        return instance

    def sample(instance, tokenizer, example, rng, *other):
        assert instance is models[0]()
        seeds.append([rng.randrange(2**31) for _ in range(args.group_size)])
        if invalid:
            raise InvalidReward("controlled invalid score")
        # A flat first group must produce exactly one retry on the same weights.
        return [(first, float(len(seeds) > 1)), (second, 0.)]

    def totals(values):
        # This reduction precedes any old/reference scoring or policy gradient.
        assert len(models) == 1 and models[0]() is None
        return values

    monkeypatch.setattr(parallel, "rollout_model", materialize)
    monkeypatch.setattr(policy, "sample_group", sample)
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **kw: None)
    group = SimpleNamespace(size=1, totals=totals)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=.001)
    rng = random.Random(14)

    def update():
        return policy.policy_update(actor, tok, [(first,)], rng, 8, args, None,
                                    {(1,): ("exact",)}, group, torch.device("cpu"), None, 0., optimizer)

    if invalid:
        with pytest.raises(ValueError, match="invalid verifier"):
            update()
        assert all(p.grad is None for p in actor.parameters())
    else:
        _, stats = update()
        assert stats["sampled_groups"] == 2 and stats["active_groups"] == 1
        assert actor.lm_head.weight.grad.norm() > 0
    expected = random.Random(14)
    assert seeds == [[expected.randrange(2**31) for _ in range(args.group_size)]
                     for _ in range(1 if invalid else 2)]
    assert rng.getstate() == expected.getstate()


def _queue_rank(rank, rendezvous, queue):
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(53)
        net, tok = _model()
        expected = {k: v.clone() for k, v in net.state_dict().items()}
        shard = net.state_dict()
        parallel.partition_experts(net, shard, SimpleNamespace(rank=rank, size=2))
        net.load_state_dict(shard)
        before = {k: v.clone() for k, v in shard.items()}
        local = parallel.rollout_model(net)
        torch.testing.assert_close(local.state_dict(), expected, atol=0, rtol=0)
        args = SimpleNamespace(rollout_queue=f"{queue}-{rank}", rollout_timeout=30.)
        with snapshot(net, tok, args, 4) as remote:
            root = remote.root
            torch.testing.assert_close(net.state_dict(), before, atol=0, rtol=0)
            # Change the actor after publication. The queue must still decode
            # from the version published for this update.
            with torch.no_grad():
                net.lm_head.weight.zero_()
            worker = Worker(root.parent, "cpu")
            with pytest.raises(ValueError, match="version mismatch"):
                worker.load(root / "weights.pt", "other-version")
            options = dict(temperature=.7, seed=201)
            send(root / "sample.job", dict(version=remote.version, key="sample", prefix=[2, 3],
                                           budget=4, **options))
            assert worker.poll()
            reply = json.loads((root / "sample.result").read_bytes())
            assert reply["version"] == remote.version and reply["key"] == "sample"
            assert "error" not in reply
            torch.testing.assert_close(worker.model.state_dict(), expected, atol=0, rtol=0)
            want = []
            for token in local.generate([2, 3], 4, **options):
                want.append(token)
                if token in worker.special:
                    break
            assert reply["tokens"] == want
        assert not root.exists()
        assert not net.lm_head.weight.count_nonzero()
    finally:
        dist.destroy_process_group()


def test_two_rank_snapshot_and_seeded_worker(tmp_path):
    # Queue directories are independent across ranks and require no shared
    # path assumptions. Each worker should receive every expert exactly once.
    mp.start_processes(_queue_rank, args=(str(tmp_path / "rdzv"), str(tmp_path / "queue")),
                       nprocs=2, start_method="spawn")

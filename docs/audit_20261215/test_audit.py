"""Run explicitly from repo root with python -m pytest docs/audit_20261215/test_audit.py."""
import math
import pytest
from nanochat.training_routes.lr_schedule import get_lr_multiplier


@pytest.mark.parametrize("ratio", [0, 0.1, 1e-8, 1e-10, 1e-320])
def test_warmup_respects_peak(ratio):
    steps = 1000
    multiplier = get_lr_multiplier(0, steps, round(ratio * steps), 0.5, 0.0)
    assert math.isfinite(multiplier) and 0 <= multiplier <= 1, multiplier


def test_warmup_monotonic_near_boundary():
    steps, warmup_steps = 100, 10
    assert get_lr_multiplier(warmup_steps - 2, steps, warmup_steps, 0.5, 0) <= \
           get_lr_multiplier(warmup_steps - 1, steps, warmup_steps, 0.5, 0)
    assert get_lr_multiplier(warmup_steps - 1, steps, warmup_steps, 0.5, 0) <= \
           get_lr_multiplier(warmup_steps, steps, warmup_steps, 0.5, 0)


def test_admitted_epoch_and_reuse(tmp_path):
    from scripts.chat_sft_core import ConversationPacker
    from scripts.sft_admission import prepare_examples, combine_admission_plans
    data = [([1,2,3],[0,0,1])]*4 + [None]*6
    packer = ConversationPacker(data, lambda x:x, 1, 3, 1, vocab_size=4)
    for reuse in (False,True):
        store = prepare_examples(packer,tmp_path,{"source":"audit"})
        try:
            assert store.reused is reuse
            plan = combine_admission_plans([dict(plan=store.plan,fingerprint=store.fingerprint)],10)
            count = plan["accepted_examples"]
            assert count == 4
            assert [get_lr_multiplier(i, count, 0, .5, 0) for i in range(count)] == [1,1,1,.5]
            assert sum(store.get(i)[0] is not None for i in range(10))==count
        finally:
            store.close()

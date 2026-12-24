import json
from types import SimpleNamespace

import pytest
import torch

from experiments.text_skills.control.text_control import Control, answer, fit
from test_checkpoint_manager import make_tokenizer
from experiments.text_skills.induction.score import score
from nanochat.gpt import GPT, GPTConfig
from nanochat.reasoning.planning import Plan
from nanochat.reasoning.scaling import Policy, search
from scripts.text_skills import ROOT, collect, question_id, read_public
from data.plan_repairs import examples


def test_plan_repairs_isolate_prompts_and_only_supervise_valid_plans():
    prompts = set()
    for split in ("train", "validation"):
        for row, pref in examples(split):
            request, response = row["messages"]
            prompt = pref["prompt"]
            assert request["content"] == prompt and prompt not in prompts
            prompts.add(prompt)
            assert response["content"] == pref["chosen"]
            public = json.loads(prompt.splitlines()[1])
            plan = Plan(tuple(public["任务"]), tuple(map(tuple, public["先后约束"])))
            assert plan.check(pref["chosen"]) is None
            issue = plan.check(pref["rejected"])
            assert issue
            if "草稿：" in prompt:
                assert issue in prompt and pref["rejected"] in prompt


def test_plan_multiple_valid_orders_and_invalid_graph():
    plan = Plan(("写作", "调查", "访谈"), (("调查", "写作"), ("访谈", "写作")))
    for first, second in [("调查", "访谈"), ("访谈", "调查")]:
        assert plan.check(json.dumps({"顺序": [first, second, "写作"]})) is None
    for invalid in ['{"顺序":[],"顺序":["调查","访谈","写作"]}', '{"顺序":["访谈","访谈","写作"]}',
                    '{"顺序":[null]}', '{"顺序":[]}', '{"顺序":["写作","访谈","调查"]}']:
        assert plan.check(invalid)
    with pytest.raises(ValueError):
        Plan(("甲", "乙"), (("甲", "乙"), ("乙", "甲")))


def test_invalid_consensus_cannot_win_and_feedback_is_bounded():
    plan = Plan(("写", "发"), (("写", "发"),))
    bad, good = '{"顺序":["发","写"]}', '{"顺序":["写","发"]}'
    calls = []
    def draw(prompt, cap, *args):
        calls.append(prompt)
        return (good if len(calls) == 3 else bad), 3
    policy = Policy(verification="off", routing="fixed", budget=9,
                    candidates=2, refinements=1, consensus=2)
    r = search(plan.prompt(), draw, policy, check=plan.check)
    assert r["answer"] == good and r["first"] == bad and r["tokens"] == 9
    assert plan.check(bad) in calls[2] and good not in calls[2]
    assert search(plan.prompt(), draw, policy, check=plan.check)["answer"] is None
    with pytest.raises(ValueError):
        search("x", draw, policy, check=lambda _: True)


@pytest.mark.parametrize("chosen,follow", [("甲", True), ("乙", False)])
def test_no_teacher_forced_probe(chosen, follow):
    initial = [{"role": "user", "content": "选择甲或乙"}]
    continuation = initial + [{"role": "assistant", "content": "甲"}, {"role": "user", "content": "反馈"}]
    seen = []
    def greedy(messages):
        seen.append(messages)
        return chosen+" "
    greedy.turns = [dict(stop="assistant_end")]
    rows = collect({question_id(continuation): continuation, question_id(initial): initial}, greedy)
    assert len(seen) == 1+int(follow)
    if follow:
        assert seen[-1][1]["content"] == chosen+" "
    else:
        assert rows[-1]["stop"] == "probe_failed" and rows[-1]["answer"] == ""


def test_public_contract_and_truncated_answer(tmp_path):
    directory = ROOT/"induction/sample"
    questions, _ = read_public(directory/"test_prompts.jsonl", True)
    assert len(questions) == 21
    gold = directory/"test_gold.jsonl"
    prediction = tmp_path/"answers.jsonl"
    with pytest.raises(ValueError):
        read_public(gold, True)
    row = json.loads(gold.read_text(encoding="utf8").splitlines()[0])
    prediction.write_text(json.dumps(dict(row, stop="length")), encoding="utf8")
    assert score(gold, prediction)["overall"]["correct"] == 0
    prediction.write_text('{"id":"a","answer":0,"answer":1}', encoding="utf8")
    with pytest.raises(ValueError):
        score(gold, prediction)


def test_control_cache_bound_and_exact_update(tmp_path):
    tok = make_tokenizer()
    cfg = GPTConfig(n_embd=32, n_head=4, n_kv_head=2, n_layer=2, sequence_len=512,
                    vocab_size=tok.get_vocab_size(), compute_dtype="float32")
    net = GPT(cfg)
    net.init_weights()
    net.configure_attention_backend("cpu", "sdpa")
    args = SimpleNamespace(train=ROOT/"control/control.jsonl", device="cpu", steps=24,
                           seed=11, aux=.1, lr=.001, rank=8, feature_cache_mib=1,
                           adapter=tmp_path/"cached.pt")
    with pytest.raises(ValueError, match="frozen"):
        fit(args, net, tok, {}, 512)
    net.eval().requires_grad_(False)
    cached = fit(args, net, tok, {}, 512)
    assert cached["cache_hits"] == 12 and 0 < cached["cache_bytes"] <= 1024**2
    changed = torch.load(args.adapter, weights_only=True)["weights"]
    args.adapter = tmp_path/"reference.pt"
    args.feature_cache_mib = 0
    baseline = fit(args, net, tok, {}, 512)
    assert baseline["cache_bytes"] == baseline["cache_hits"] == 0
    assert baseline["mean_ce_move_state"] == cached["mean_ce_move_state"]
    torch.testing.assert_close(changed, torch.load(args.adapter, weights_only=True)["weights"],
                               rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_control_full_decode_never_reuses_history(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(12)
    cfg = GPTConfig(n_embd=32, n_head=4, n_kv_head=2, n_layer=2, sequence_len=16,
                    vocab_size=64, compute_dtype="float32")
    net = GPT(cfg).to(device)
    net.init_weights()
    net.configure_attention_backend(device, "sdpa")
    net.eval().requires_grad_(False)
    head = Control(32, 8).to(device)
    torch.nn.init.normal_(head.up.weight, std=.02)
    tok = SimpleNamespace(render_for_completion=lambda _: [1, 2, 3, 4],
                          get_special_tokens=lambda: [], encode_special=lambda _: 100,
                          decode=lambda ids: str(ids))
    lengths = []
    handle = net.register_forward_pre_hook(lambda m, args: lengths.append(args[0].shape[1]))
    for level in [1, 3]:
        args = SimpleNamespace(prompt="输入", level=level, tone="正式", max_new=12)
        ref = answer(args, net, tok, head, 16)
        lengths.clear()
        assert answer(args, net, tok, head, 16) == ref
        assert lengths == list(range(4, 16))
    handle.remove()
    args.max_new += 1
    with pytest.raises(ValueError):
        answer(args, net, tok, head, 16)

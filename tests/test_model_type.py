from argparse import ArgumentParser

import pytest

from nanochat.model_config import GPTConfig
from nanochat.training_routes.architecture import architecture_options, resolve_model_type
from nanochat.training_routes.experts import SparseExperts, build_ffn
from nanochat.gpt import MLP


def resolve(options, checkpoint=None):
    parser = ArgumentParser()
    architecture_options(parser)
    args = parser.parse_args(options)
    resolve_model_type(parser, args, experts_supplied="--experts" in options, checkpoint=checkpoint)
    return args


@pytest.mark.parametrize("options,count", [
    ([], 0), (["--model-type", "dense"], 0),
    (["--model-type", "moe"], 8), (["--experts", "3"], 3),
    (["--model-type", "moe", "--experts", "4", "--expert-top-k", "2", "--shared-expert"], 4),
])
def test_ffn_choice(options, count):
    args = resolve(options)
    assert args.experts == count
    assert args.model_type == ("moe" if count else "dense")
    config = GPTConfig(n_embd=64, experts=count, expert_top_k=args.expert_top_k,
                       shared_expert=args.shared_expert)
    module = build_ffn(config, MLP)
    assert isinstance(module, SparseExperts if count else MLP)


@pytest.mark.parametrize("options", [
    ["--model-type", "dense", "--experts", "4"],
    ["--model-type", "moe", "--experts", "0"],
    ["--model-type", "moe", "--expert-top-k", "8"],
    ["--shared-expert"],
])
def test_conflicting_options(options):
    with pytest.raises(SystemExit):
        resolve(options)


def test_resume_type():
    saved = GPTConfig(experts=3)
    assert resolve([], saved).model_type == "moe"
    assert resolve(["--model-type", "moe"], saved).experts == 3
    with pytest.raises(SystemExit):
        resolve(["--model-type", "dense"], saved)
    with pytest.raises(SystemExit):
        resolve(["--model-type", "moe"], GPTConfig())

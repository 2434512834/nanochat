"""Versioned identities for the nine production stages and their native executors."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Stage:
    stage_id: str
    stage_type: str
    objective_type: str
    input_checkpoint_family: tuple[str, ...]
    output_checkpoint_family: str
    required_predecessors: tuple[str, ...]
    dataset_contract: str
    evaluation_contract: str
    stage_version: int = 1
    tokenizer_contract: str = "verified_checkpoint_and_frozen_tokenizer"
    resume_contract: str = "same_plan_parent_tokenizer_data_and_route"
    promotion_contract: str = "complete_checkpoint_and_evaluation_committed"

    def identity(self):
        record = asdict(self)
        for key in ("input_checkpoint_family", "required_predecessors"):
            record[key] = list(record[key])
        return record


REGISTRY = {
    stage.stage_id: stage for stage in (
        Stage("base", "pretraining", "causal_lm", (), "base", (),
              "pretraining_splits", "terminal_bpb"),
        Stage("cpt", "pretraining", "continued_causal_lm", ("base", "cpt"), "cpt", ("base", "indexer", "cpt"),
              "domain_and_replay_splits", "domain_loss_and_retention"),
        Stage("context", "pretraining", "extended_context_causal_lm", ("base", "cpt"), "cpt", ("cpt", "context"),
              "long_context_splits", "context_loss_and_retention"),
        Stage("sft", "instruction", "assistant_token_ce", ("base", "cpt", "sft", "distill", "rlvr", "dpo"), "sft",
              ("base", "indexer", "cpt", "context", "mid", "sft", "cold_start", "distill", "rlvr", "joint", "dpo", "agent"),
              "dialogue_splits", "terminal_assistant_evaluation"),
        Stage("cold_start", "post_training", "reasoning_demonstration_ce", ("sft",), "distill", ("sft",),
              "reasoning_demonstration_splits", "demonstration_quality_and_development"),
        Stage("distill", "post_training", "teacher_response_or_kd", ("sft", "distill", "rlvr", "dpo"), "distill",
              ("sft", "cold_start", "distill", "rlvr", "joint", "dpo", "agent"), "teacher_splits", "distilled_objective_and_development"),
        Stage("rlvr", "post_training", "verifiable_policy_gradient", ("sft", "distill", "rlvr", "dpo"), "rlvr",
              ("sft", "cold_start", "distill", "rlvr", "joint", "dpo", "agent"), "verifier_splits", "verified_accuracy_and_development"),
        Stage("joint", "post_training", "joint_control_policy_gradient", ("rlvr",), "rlvr", ("rlvr", "agent", "joint"),
              "multi_domain_verifier_splits", "verified_accuracy_domains_and_development"),
        Stage("dpo", "post_training", "direct_preference_optimization", ("sft", "distill", "rlvr", "dpo"), "dpo",
              ("sft", "cold_start", "distill", "rlvr", "joint", "dpo", "agent"), "preference_splits", "preference_and_development"),
    )
}

ALIASES = {"align": "joint"}
FORMAL_ORDER = tuple(REGISTRY)
NATIVE = {key: REGISTRY[key].output_checkpoint_family for key in FORMAL_ORDER if key not in ("base", "sft")}
NATIVE["agent"] = "rlvr"


def canonical(mode):
    return ALIASES.get(mode, mode)


def option_values(args, option):
    values = []
    for index, arg in enumerate(args):
        name, sep, value = arg.partition("=")
        if name == option:
            values.append(value if sep else next(iter(args[index + 1:index + 2]), None))
    return values


def validate_native_identity(mode, args, *, production=False):
    flags = {arg.partition("=")[0] for arg in args}
    if mode == "context" and len(option_values(args, "--extend-context-to")) != 1:
        raise ValueError("Context stage requires exactly one --extend-context-to target")
    if mode == "cpt" and production and "--extend-context-to" in flags:
        raise ValueError("CPT context growth requires the Context Extension stage")
    if mode == "cold_start" and flags & {"--teacher-dir", "--teacher-step", "--extra-teacher", "--teacher-route",
                                         "--self-distill", "--on-policy-fraction", "--cross-tokenizer"}:
        raise ValueError("Cold Start uses demonstration response CE")
    if mode == "joint" and ("--task" not in flags or "--joint-policy" not in args):
        raise ValueError("Joint training requires extra --task datasets and explicit --joint-policy")
    if mode == "joint" and any(v != "mixed" for v in option_values(args, "--verifier")):
        raise ValueError("Joint training requires the mixed verifier")
    if mode in ("rlvr", "agent") and production and "--joint-policy" in flags:
        raise ValueError("JointControl requires the Joint Training stage")
    if mode == "dpo" and production and any(v != "dpo" for v in option_values(args, "--preference")):
        raise ValueError("The DPO stage requires the DPO objective")


def require_parent(mode, parent):
    stage = REGISTRY[mode]
    if not stage.required_predecessors:
        return
    if (parent is None or parent.get("family") not in stage.input_checkpoint_family
            or parent.get("mode") not in stage.required_predecessors):
        predecessors = ", ".join(stage.required_predecessors)
        raise ValueError(f"{mode} requires a promoted parent from {predecessors}")


def verify_native_identity(mode, training, *, complete):
    settings = training.get("settings", {})
    expected = {"cpt": {"cpt"}, "context": {"cpt"}, "cold_start": {"response_ce"},
                "distill": {"response_ce", "logits_kd"}, "rlvr": {"rlvr"}, "joint": {"rlvr"}, "dpo": {"dpo"}}
    if (training.get("objective") not in expected[mode] or settings.get("stage_kind") != mode
            or training.get("stage_identity") != REGISTRY[mode].identity()):
        raise ValueError(f"Checkpoint lacks its {mode} stage identity")
    if mode == "joint":
        state = training.get("joint_control") or {}
        if settings.get("joint_policy") is not True or not state or (
                complete and not any(task.get("count", 0) > 0 for task in state.values())):
            raise ValueError("Joint Training checkpoint did not run JointControl")

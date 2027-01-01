"""Run MiniMind training against prepared data or execute the verified workflow."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from scripts import minimind_workflow as workflow
from scripts.run_training import ROOT, command

BASE_ARGS = [
    "--depth=8", "--aspect-ratio=96", "--head-dim=96", "--attention=gqa-4",
    "--window-pattern=L", "--text-profile=plain", "--ffn-activation=swiglu",
    "--ffn-hidden-dim=2432", "--tie-word-embeddings", "--embedding-precision=C",
    '--position={"base":1000000,"max_position_embeddings":768}', "--max-seq-len=340",
    "--matrix-optimizer=adamw", "--embedding-lr=0.00245", "--adamw-matrix-lr=0.00245",
    "--adamw-matrix-weight-decay=0.01", "--max-grad-norm=1", "--device-batch-size=16",
    "--total-batch-size=21760", "--finalize-at-epoch-cap", "--eval-final-only",
    "--eval-tokens=43520", "--save-every-seconds=3600", "--core-metric-every=-1",
    "--sample-every=-1",
]
SFT_ARGS = [
    "--load-optimizer=0", "--num-iterations=-1", "--embedding-lr=0.00001",
    "--matrix-lr=0.001", "--max-grad-norm=1", "--max-seq-len=768",
    "--device-batch-size=8", "--eval-tokens=1572864", "--eval-every=2000",
    "--min-val-task-examples=1", "--chatcore-every=-1",
]


def recipe_identity(env, profile):
    architecture = env.get("MINIMIND_ARCHITECTURE", "plain")
    if architecture not in ("plain", "minimind3"):
        raise ValueError(f"Unknown MiniMind architecture: {architecture}")
    suffix = "" if architecture == "plain" else "-minimind3"
    return architecture, env.get("MINIMIND_TAG", f"minimind-{profile}-64m{suffix}")


def stage_command(phase, work, env, flags):
    profile = env.get("MINIMIND_PROFILE") or ("full" if env.get("MINIMIND_TAG") == "minimind-full-64m" else "zero")
    profile = "zero" if profile == "mini" else profile
    if profile not in ("zero", "full"):
        raise ValueError(f"Unknown MiniMind profile: {profile}")
    architecture, tag = recipe_identity(env, profile)
    env.setdefault("NANOCHAT_BASE_DIR", str(work / "checkpoints"))
    env["NANOCHAT_OFFLINE"] = "1"
    resume = "--resume" in flags
    resume_tag = None
    explicit_sft_path = False
    for index, flag in enumerate(flags):
        key, equals, value = flag.partition("=")
        if not equals and index + 1 < len(flags):
            value = flags[index + 1]
        if key in ("--resume-step", "--resume-from-step"):
            resume |= value.isdecimal()
        elif key == "--model-tag":
            resume_tag = value
        elif key == "--sft-dataset-path":
            explicit_sft_path = True
    if phase == "base":
        budget = "minimind_zero_64m.json" if profile == "zero" else "minimind_64m.json"
        if not env.get("NANOCHAT_TRAINING_OPS"):
            env["NANOCHAT_TRAINING_OPS"] = str(ROOT / "configs/training" / budget)
        env["NANOCHAT_TRIAL_VOCAB"] = "6400"
        options = [f"--dataset-path={work / 'base'}", f"--model-tag={tag}"]
        if not resume:
            train_args = BASE_ARGS
            if architecture == "minimind3":
                train_args = [option for option in BASE_ARGS
                              if not option.startswith(("--text-profile=", "--position="))]
                train_args.append("--text-profile=minimind3")
            options += [f"--tokenizer-dir={work / 'tokenizer'}", *train_args]
        elif architecture == "minimind3":
            options.append("--text-profile=minimind3")
        return [*command("scripts.base_train"), *options, *flags]
    if phase == "sft-second" and profile != "full":
        raise ValueError("The Zero profile has only one SFT pass")
    second = phase == "sft-second"
    target = f"{tag}-sft-2" if second else f"{tag}-sft"
    data = env.get("MINIMIND_SFT_DATA")
    if data is None and not explicit_sft_path:
        isolated = work / "sft-isolated"
        directory = Path(env["NANOCHAT_BASE_DIR"]) / "chatsft_checkpoints" / (resume_tag or target)
        if resume and any(directory.glob("meta_*.json")):
            data = work / workflow.sft_dataset_name(work, directory)
        elif (isolated / "coverage.json").is_file() and (work / "sft-isolated-data.sha256").is_file():
            data = isolated
    if data is None:
        data = work / "sft"
    options = [f"--sft-dataset-path={data}", f"--model-tag={target}", "--save-every-seconds=3600"]
    if not resume:
        source, parent = ("sft", f"{tag}-sft") if second else ("base", tag)
        options += [f"--init-source={source}", f"--init-model-tag={parent}", *SFT_ARGS]
    return [*command("scripts.chat_sft"), *options, *flags]


def run_all(args, env):
    import fcntl

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".workflow.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"MiniMind workflow is already active in {work}") from error
        run_locked(args, work, env)


def run_locked(args, work, env):
    from scripts.minimind_isolation import isolate_sft
    from scripts.prepare_downloads import verify_prepared_rlaif

    profile = "zero" if args.profile == "mini" else args.profile
    corpus_profile = "minimind-mini" if profile == "zero" else "minimind-full"
    sources = workflow.resolve_minimind_training_sources(args.raw.resolve(), corpus_profile,
                                                         include_rlaif=args.prepare_rlaif)
    tokenizer = work / "tokenizer"
    checkpoints = Path(env.get("NANOCHAT_BASE_DIR", work / "checkpoints")).resolve()
    architecture, tag = recipe_identity(env, profile)
    env.update(MINIMIND_PROFILE=profile, MINIMIND_TAG=tag, NANOCHAT_BASE_DIR=str(checkpoints))
    env.setdefault("HF_HOME", str(work / "huggingface"))
    official = Path(env.get("MINIMIND_OFFICIAL_DIR", ROOT.parent / "official")).resolve()
    device = env.get("MINIMIND_DEVICE_TYPE", "cuda")
    backend = env.get("MINIMIND_ATTENTION_BACKEND", "sdpa")
    workflow.bind_workflow(work, profile, tag, checkpoints, resume=args.resume, architecture=architecture)

    def call(module, *flags, log=None, cwd=ROOT, child_env=env):
        argv = [*command(module), *map(str, flags)]
        if log is None:
            subprocess.run(argv, cwd=cwd, env=child_env, check=True)
        else:
            with (work / log).open("a", encoding="utf-8") as output:
                subprocess.run(argv, cwd=cwd, env=child_env, stdout=output,
                               stderr=subprocess.STDOUT, check=True)

    base = work / "base"
    base_binding = work / "base-data.sha256"
    base_checkpoints = checkpoints / "base_checkpoints" / tag
    if not base.exists():
        call("scripts.prepare_minimind", sources["base"], "--output", base)
    labels = base_checkpoints / "labels.json"
    workflow.verified_prepared(base, sources["base"].name, binding=base_binding,
                              require_existing_binding=any(base_checkpoints.glob("meta_*.json"))
                              or labels.exists() or labels.is_symlink())
    tokenizer_data = env.get("MINIMIND_TOKENIZER_TRAIN_DATA")
    tokenizer_args = ["--dataset-path", base, "--max-chars", 128000000]
    if tokenizer_data:
        quotas = env.get("MINIMIND_TOKENIZER_QUOTAS")
        if not quotas:
            raise ValueError("Missing MINIMIND_TOKENIZER_QUOTAS")
        tokenizer_args = ["--dataset-path", tokenizer_data, "--max-chars",
                          env.get("MINIMIND_TOKENIZER_CHARS", "64000000"),
                          "--quota-field", "domain", "--quotas-json", quotas]
    call("scripts.tok_train", *tokenizer_args, "--vocab-size", 6400, "--output-dir", tokenizer,
         log="tokenizer.log")
    if (official / "tokenizer.json").is_file() and not (work / "tokenizer-audit.json").exists():
        call("scripts.minimind_tokenizer_audit", "--tokenizer-dir", tokenizer,
             "--validation-data", base, "--official-tokenizer", official / "tokenizer.json",
             "--output", work / "tokenizer-audit.json")

    sft = work / "sft"
    if not sft.exists():
        call("scripts.prepare_minimind", sources["sft"], "--output", sft, "--tokenizer-dir",
             tokenizer, "--context", 768, log="sft-data.log")
    coverage = workflow.verified_prepared(sft, sources["sft"].name, tokenizer,
                                          binding=work / "sft-data.sha256")["coverage"]["train"]
    sft_checkpoints = checkpoints / "chatsft_checkpoints" / f"{tag}-sft"
    name = (workflow.sft_dataset_name(work, sft_checkpoints)
            if any(sft_checkpoints.glob("meta_*.json")) else "sft-isolated")
    sft = work / name
    if name == "sft-isolated":
        isolation = isolate_sft(work)
        coverage = isolation["coverage"]["train"]
        print("Cross-stage SFT exclusions:", {key: len(ids) for key, ids in isolation["removed_sample_ids"].items()})
    requirements = (("rows", ("single_turn", "multi_turn")),
                    ("rows", ("reasoning", "reasoning_tools")),
                    ("complete_tool_episodes", ("tools", "reasoning_tools")))
    if not all(any(coverage.get(kind, {}).get(metric, 0) > 0 for kind in kinds)
               for metric, kinds in requirements):
        raise ValueError(f"SFT lacks ordinary reply, reasoning, or complete executable tool coverage: {coverage}")
    print("VERIFIED SFT coverage:", coverage)
    if args.prepare_rlaif:
        protection = ["--protect-sft-val", sft]
        questions = args.rlaif_protected_questions
        if questions:
            protection += ["--protect-questions", questions.resolve(strict=True)]
        if not (work / "rlaif").exists():
            call("scripts.prepare_downloads", sources["rlaif"], "--output", work / "rlaif",
                 "--rollout-only", *protection, log="rlaif-data.log")
        verify_prepared_rlaif(work / "rlaif", workflow.PINS["rlaif.jsonl"],
                             protect_sft_val=sft, protect_questions=questions)
    if args.prepare_only:
        print(f"Verified MiniMind {profile} training inputs in {work}")
        return

    parent = None
    stages = [("base", "base", tag, base, base_binding),
              ("sft", "sft", f"{tag}-sft", sft, work / f"{name}-data.sha256")]
    if profile == "full":
        stages.append(("sft-second", "sft", f"{tag}-sft-2", sft, work / f"{name}-data.sha256"))
    for phase, family, model, data, binding in stages:
        identity = dict(parent_id=parent, data_dir=data, binding=binding)
        checkpoint = workflow.final_checkpoint(checkpoints, family, model, tokenizer, **identity)
        if checkpoint is not None:
            print(f"{phase} already has a verified final checkpoint")
        else:
            folder = "base_checkpoints" if family == "base" else "chatsft_checkpoints"
            interrupted = any((checkpoints / folder / model).glob("meta_*.json"))
            if interrupted and not args.resume:
                raise ValueError(f"Found an interrupted {phase} stage, use --resume")
            flags = [f"--device-type={device}", f"--attention-backend={backend}"]
            if interrupted:
                flags.append("--resume")
            elif parent:
                flags += ["--init-checkpoint-id", parent]
            child_env = dict(env, MINIMIND_SFT_DATA=str(sft))
            argv = stage_command(phase, work, child_env, flags)
            with (work / f"{phase}.log").open("a", encoding="utf-8") as log:
                subprocess.run(argv, cwd=ROOT, env=child_env, stdout=log, stderr=subprocess.STDOUT, check=True)
            checkpoint = workflow.final_checkpoint(checkpoints, family, model, tokenizer, **identity)
        if checkpoint is None:
            raise ValueError(f"{phase} has no verified final checkpoint")
        parent = checkpoint.checkpoint_id
    print(f"Final MiniMind {profile} checkpoint at step {checkpoint.step} ({parent})\n{checkpoint.directory}")
    if not args.evaluate:
        return
    baseline = ["--baseline", profile]
    if official.is_dir():
        baseline += ["--baseline-dir", official]
    if profile == "zero":
        weights = Path(env.get("MINIMIND_ZERO_WEIGHTS", official / "full_sft_zero_768.pth")).resolve()
        if not weights.is_file():
            raise ValueError(f"Zero evaluation requires pinned local MiniMind Zero weights: {weights}")
        baseline += ["--baseline-weights", weights]
    eval_data = Path(env.get("MINIMIND_EVAL_DATA_DIR", ROOT.parent / "benchmark-data")).resolve()
    for label in ("dialogue", "benchmark"):
        dialogue = ROOT / "eval/fixtures/minimind_dialogue.jsonl" if label == "dialogue" else None
        target = work / f"{label}.json"
        if not target.exists() and not target.is_symlink():
            cwd, child_env, flags = ROOT, env, []
            if dialogue:
                flags = ["--dialogue", dialogue]
            elif (eval_data / "READY").is_file():
                cwd = eval_data
                child_env = dict(env, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                                 PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH")))))
            call("scripts.minimind_eval", checkpoint.directory, "--step", checkpoint.step,
                 "--device", device, "--output", target, *baseline, *flags,
                 cwd=cwd, child_env=child_env, log=f"{label}.log")
        call("scripts.minimind_workflow", "verify-evaluation", target, profile, parent,
             checkpoint.step, "--tokenizer-dir", tokenizer, *(["--dialogue", dialogue] if dialogue else []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    entries = parser.add_subparsers(dest="phase", required=True)
    run = entries.add_parser("all")
    run.add_argument("raw", type=Path)
    run.add_argument("work", type=Path)
    run.add_argument("profile", choices=("zero", "full", "mini"))
    run.add_argument("--resume", action="store_true")
    actions = run.add_mutually_exclusive_group()
    actions.add_argument("--prepare-only", action="store_true")
    actions.add_argument("--evaluate", action="store_true")
    run.add_argument("--prepare-rlaif", action="store_true")
    run.add_argument("--rlaif-protected-questions", type=Path)
    for phase in ("base", "sft", "sft-second"):
        entries.add_parser(phase).add_argument("work", type=Path)
    args, flags = parser.parse_known_args()
    env = os.environ.copy()
    try:
        if args.phase == "all":
            if flags or (args.rlaif_protected_questions and not args.prepare_rlaif):
                parser.error("Invalid workflow options")
            run_all(args, env)
        else:
            argv = stage_command(args.phase, args.work.resolve(), env, flags)
            os.chdir(ROOT)
            os.execve(sys.executable, argv, env)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError as error:
        print(error, file=sys.stderr)
        return error.returncode


if __name__ == "__main__":
    raise SystemExit(main())

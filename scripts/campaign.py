"""Inspect and advance a durable local Base/SFT campaign."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from filelock import Timeout

from nanochat.campaign import Campaign, CampaignError, choose_resumable


class _ChargedSignal(Exception):
    def __init__(self, signum):
        self.signum = signum


def _forward_stop(child, signum, deadline_ns):
    """Let a training child checkpoint at its next safe update boundary."""
    if child is None or child.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(child.pid, signum)
        else:
            child.send_signal(signum)
    except ProcessLookupError:
        return
    grace_seconds = 300.0
    if deadline_ns is not None:
        grace_seconds = min(grace_seconds, max(0.0, (deadline_ns - time.monotonic_ns()) / 1e9))
    try:
        child.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        pass


def _start_charged_attempt(campaign, args, command):
    with campaign.locked():
        campaign.load()
        if args.stage == "base":
            attempt_id, time_limit, spent_hours = campaign.start_base_training(
                args.gpus, worker_pid=os.getpid(),
                minimum_gpu_seconds=(args.reserve_seconds + args.expected_step_seconds) * args.gpus,
            )
            if spent_hours is not None:
                command.append(f"--budget-spent-gpu-hours={spent_hours!r}")
        elif args.stage == "sft":
            attempt_id, time_limit, spent_hours = campaign.start_sft_training(
                args.gpus, worker_pid=os.getpid(),
            )
            if spent_hours is not None:
                command.append(f"--budget-spent-gpu-hours={spent_hours!r}")
        else:
            attempt_id, time_limit = campaign.start_external_evaluation(
                args.stage, args.gpus, worker_pid=os.getpid(),
            )
        attempts = (campaign.manifest["base_training_attempts"] if args.stage == "base" else
                    campaign.manifest["sft_training_attempts"] if args.stage == "sft" else
                    campaign.manifest["external_evaluations"])
        deadline_ns = (attempts[-1]["started_monotonic_ns"] + int(time_limit * 1e9)
                       if time_limit is not None else None)
        return attempt_id, deadline_ns


def _run_charged(args):
    command = args.program[1:] if args.program[:1] == ["--"] else list(args.program)
    if not command:
        raise CampaignError("charge needs a command after --")
    if args.stage in ("base", "sft") and any(
            token.startswith("--budget-spent-gpu-hours") for token in command):
        raise CampaignError("training charge wrapper supplies --budget-spent-gpu-hours")
    campaign = Campaign(args.run_dir)
    attempt_id = None
    deadline_ns = None
    child = None
    exit_code = 1
    stop_signals = (signal.SIGTERM, signal.SIGINT)
    if hasattr(signal, "SIGHUP"):
        stop_signals += (signal.SIGHUP,)
    previous_handlers = {number: signal.getsignal(number) for number in stop_signals}
    pending_signal = None

    def interrupted(signum, _frame):
        nonlocal pending_signal
        pending_signal = signum
        # Popen can receive a signal after spawning but before returning the
        # child handle. Defer the exception until that handle is assigned.
        if child is not None:
            raise _ChargedSignal(signum)

    for number in stop_signals:
        signal.signal(number, interrupted)
    try:
        attempt_id, deadline_ns = _start_charged_attempt(campaign, args, command)
        if pending_signal is not None:
            raise _ChargedSignal(pending_signal)
        if deadline_ns is not None and time.monotonic_ns() >= deadline_ns:
            print(f"campaign: {args.stage} exceeded its remaining GPU budget", file=sys.stderr)
            exit_code = 124
        else:
            child = subprocess.Popen(command, start_new_session=True)
            if pending_signal is not None:
                raise _ChargedSignal(pending_signal)
            if child.poll() is None:
                with campaign.locked():
                    campaign.load()
                    campaign.set_attempt_child_pid(attempt_id, child.pid)
            remaining = (max(0.0, (deadline_ns - time.monotonic_ns()) / 1e9)
                         if deadline_ns is not None else None)
            exit_code = child.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        print(f"campaign: {args.stage} exceeded its remaining GPU budget", file=sys.stderr)
        exit_code = 124
    except _ChargedSignal as error:
        exit_code = 128 + error.signum
        # A detached child may not handle hangup. TERM is the training
        # entry points' cooperative checkpoint-and-stop signal.
        forwarded = signal.SIGINT if error.signum == signal.SIGINT else signal.SIGTERM
        _forward_stop(child, forwarded, deadline_ns)
    except KeyboardInterrupt:
        exit_code = 130
        _forward_stop(child, signal.SIGINT, deadline_ns)
    finally:
        # A second Ctrl-C/TERM must not interrupt child cleanup or leave an
        # independent-session training process without its budget watchdog.
        def record_cleanup_signal(signum, _frame):
            nonlocal pending_signal
            pending_signal = signum

        for number in stop_signals:
            signal.signal(number, record_cleanup_signal)
        try:
            if child is not None and child.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    child.kill()
                child.wait()
            if attempt_id is not None:
                with campaign.locked():
                    campaign.load()
                    campaign.finish_external_evaluation(attempt_id, succeeded=exit_code == 0)
        finally:
            for number, handler in previous_handlers.items():
                signal.signal(number, handler)
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    initialize = commands.add_parser("init")
    initialize.add_argument("--run-dir", type=Path, required=True)
    initialize.add_argument("--mode", choices=("fresh", "resume", "auto"), default="auto")
    initialize.add_argument("--model-tag", required=True)
    initialize.add_argument("--base-steps", type=int, required=True)
    initialize.add_argument("--sft-steps", type=int, required=True)
    initialize.add_argument("--settings-sha256", required=True)
    initialize.add_argument("--dataset-sha256", required=True)
    initialize.add_argument("--tokenizer-sha256", required=True)
    initialize.add_argument("--source-sha256", help="freeze the allowlisted source snapshot for resume")
    initialize.add_argument("--gpu-budget-hours", type=float,
                            help="freeze the campaign GPU-hour cap for process watchdogs")
    initialize.add_argument("--quality-policy", type=Path,
                            help="predeclared sealed-test threshold JSON; omit for diagnostic runs")
    for name in ("next", "find-base-report", "record-eval", "accept", "spent-for-sft"):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", type=Path, required=True)
        if name == "accept":
            command.add_argument("--require-quality", action="store_true")
        elif name == "find-base-report":
            command.add_argument("--split", default="test")
        elif name == "record-eval":
            command.add_argument("--stage", choices=("base_eval", "sft_eval"), required=True)
            command.add_argument("--report", type=Path, required=True)
        elif name == "spent-for-sft":
            command.add_argument("--minimum-gpu-seconds", type=float, default=360.0)
    charge = commands.add_parser("charge")
    charge.add_argument("--run-dir", type=Path, required=True)
    charge.add_argument("--stage", choices=("base", "base_eval", "sft", "sft_eval"), required=True)
    charge.add_argument("--gpus", type=int, default=1)
    charge.add_argument("--reserve-seconds", type=float, default=0.0)
    charge.add_argument("--expected-step-seconds", type=float, default=0.0)
    charge.add_argument("program", nargs=argparse.REMAINDER)
    select = commands.add_parser("choose-resumable")
    select.add_argument("--root", type=Path, required=True)
    select.add_argument("--run-id")
    args = parser.parse_args(argv)
    try:
        if args.command == "choose-resumable":
            print(choose_resumable(args.root, args.run_id))
            return 0
        if args.command == "charge":
            return _run_charged(args)
        campaign = Campaign(args.run_dir)
        with campaign.locked():
            if args.command == "init":
                quality_policy = (json.loads(args.quality_policy.read_text(encoding="utf-8"))
                                  if args.quality_policy is not None else None)
                campaign.open(
                    mode=args.mode, model_tag=args.model_tag,
                    base_steps=args.base_steps, sft_steps=args.sft_steps,
                    settings_sha256=args.settings_sha256,
                    dataset_sha256=args.dataset_sha256,
                    tokenizer_sha256=args.tokenizer_sha256,
                    source_sha256=args.source_sha256,
                    quality_policy=quality_policy,
                    gpu_budget_hours=args.gpu_budget_hours,
                )
                print(campaign.manifest["run_id"])
            elif args.command == "next":
                action, step = campaign.next_action()
                print(action, "none" if step is None else step)
            elif args.command == "find-base-report":
                campaign.load()
                print(campaign.find_base_report(split=args.split))
            elif args.command == "record-eval":
                campaign.load()
                campaign.record_evaluation(args.stage, args.report)
                print("recorded")
            elif args.command == "spent-for-sft":
                campaign.load()
                spent = campaign.spent_gpu_hours_for_sft(
                    minimum_gpu_seconds=args.minimum_gpu_seconds,
                )
                print("none" if spent is None else repr(spent))
            elif args.command == "accept":
                campaign.load()
                accepted = campaign.accept()
                print(campaign.root / "acceptance.json")
                if args.require_quality and accepted["quality_passed"] is not True:
                    parser.exit(3, "campaign: formal quality was not established\n")
                if (not accepted["resumable"] or not accepted["inferable"]
                        or accepted["quality_passed"] is False):
                    parser.exit(3, "campaign: acceptance gate failed; inspect acceptance.json\n")
    except (CampaignError, Timeout, OSError, ValueError) as error:
        parser.exit(2, f"campaign: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Interactive nanochat CLI."""

import argparse
import math

from chat.chat import load_chat_session
from chat.self_consistency import (
    DEFAULT_MIN_AGREEMENT,
    DEFAULT_SAMPLES,
    DEFAULT_TEMPERATURE,
    validate_self_consistency,
)
from chat.tool_runtime import run_tool_turn
from nanochat.runtime.checkpoint_manager import parse_checkpoint_step


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat with the model")
    parser.add_argument(
        "-i", "--source", default="sft", choices=("base", "mid", "sft", "dpo", "rl")
    )
    parser.add_argument("-g", "--model-tag", default=None)
    parser.add_argument("-s", "--step", type=parse_checkpoint_step, default=None)
    parser.add_argument("-p", "--prompt", default="")
    parser.add_argument("-t", "--temperature", type=float, help="defaults to 0.6, or 0.7 with Self-Consistency")
    parser.add_argument("-k", "--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--logits-softcap",
        type=float,
        default=0.0,
        help="decode-only logits soft cap in [0, 1000]; 0 disables it",
    )
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument("-m", "--max-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tools", action="store_true", help="enable local calculator, units and date/time")
    parser.add_argument("--self-consistency", action="store_true", help="select one reply by voting over samples")
    parser.add_argument("--self-consistency-samples", type=int, default=DEFAULT_SAMPLES, help="sample count (2–8)")
    parser.add_argument("--self-consistency-min-agreement", type=float, default=DEFAULT_MIN_AGREEMENT)
    parser.add_argument("--device-type", default="", choices=("cuda", "cpu", "mps"))
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.temperature is None:
        args.temperature = DEFAULT_TEMPERATURE if args.self_consistency else 0.6
    if args.self_consistency and args.tools:
        parser.error("--self-consistency cannot be combined with --tools")
    try:
        validate_self_consistency(
            args.self_consistency_samples,
            args.self_consistency_min_agreement,
            args.temperature if args.self_consistency else DEFAULT_TEMPERATURE,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if not math.isfinite(args.logits_softcap) or not 0.0 <= args.logits_softcap <= 1000.0:
        parser.error("--logits-softcap must be finite and between 0 and 1000")
    if args.temperature < 0:
        parser.error("--temperature must be non-negative")
    if not math.isfinite(args.temperature):
        parser.error("--temperature must be finite")
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    if not math.isfinite(args.top_p) or not 0.0 <= args.top_p <= 1.0:
        parser.error("--top-p must be finite and within [0.0, 1.0]")
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be > 0")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.repetition_penalty < 0:
        parser.error("--repetition-penalty must be >= 0")
    return parser, args


def run_chat_turn(
    user_input,
    *,
    args,
    session,
    emit=print,
):
    """Run the exact production dispatch for one non-command user turn."""

    generation = dict(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        logits_softcap=args.logits_softcap,
        repetition_penalty=args.repetition_penalty,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty,
        seed=args.seed,
    )
    emit("\nAssistant: ", end="", flush=True)
    if getattr(args, "self_consistency", False):
        response = session.generate_self_consistent_reply(
            user_input,
            num_samples=args.self_consistency_samples,
            min_agreement=args.self_consistency_min_agreement,
            **generation,
        )
        vote = response.self_consistency
        emit(response.text if vote.selected_index is not None else "No valid answer.")
        emit(
            f"\nSelf-Consistency:\nSamples: {vote.sample_count}\nValid samples: {vote.valid_sample_count}"
            f"\nWinning votes: {vote.winning_count}\nAgreement: {vote.agreement_rate:.2%}"
            f"\nConsensus: {str(vote.consensus).lower()}"
        )
        if vote.answer is not None and vote.answer != response.text:
            emit(f"Answer: {vote.answer}")
        return "model"
    if getattr(args, "tools", False):
        messages = session.conversation_messages + [{"role": "user", "content": user_input}]
        reply, messages = run_tool_turn(session, messages, **generation)
        session.conversation_messages = messages
        emit(reply.text)
        return "model"
    for _token, token_text in session.stream_reply(user_input, **generation):
        emit(token_text, end="", flush=True)
    emit()
    return "model"


def main(argv=None):
    _parser, args = parse_args(argv)
    session, _meta = load_chat_session(
        source=args.source,
        model_tag=args.model_tag,
        step=args.step,
        device_type=args.device_type,
    )
    print("\nNanoChat Interactive Mode")
    print("-" * 50)
    print("Type 'quit' or 'exit' to end the conversation")
    print("Type 'clear' to start a new conversation")
    print("-" * 50)

    while True:
        if args.prompt:
            user_input = args.prompt
        else:
            try:
                user_input = input("\nUser: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

        normalized_input = user_input.lower()
        if normalized_input in ("quit", "exit"):
            print("Goodbye!")
            break
        if normalized_input == "clear":
            session.clear()
            print("Conversation cleared.")
            if args.prompt:
                break
            continue
        if not user_input:
            continue

        run_chat_turn(
            user_input,
            args=args,
            session=session,
        )
        if args.prompt:
            break


if __name__ == "__main__":
    main()

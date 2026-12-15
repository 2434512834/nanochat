"""Run interactive or single-response chat with a nanochat checkpoint."""

import argparse
import json
import sys

from nanochat.assistant_response import AssistantResponseParser
from nanochat.checkpoint_manager import load_model
from nanochat.common import autodetect_device_type, compute_init
from nanochat.context_policy import resolve_context_policy
from nanochat.engine import Engine
from nanochat.flash_attention import add_attention_backend_argument
from nanochat.generation_config import (
    CLI_GENERATION_DEFAULTS, add_generation_arguments, resolve_generation_config,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_attention_backend_argument(parser)
    add_generation_arguments(parser, short_flags=True)
    parser.add_argument("-i", "--source", default="sft", help="Source of the model: sft|rl")
    parser.add_argument("-g", "--model-tag", help="Model tag to load")
    parser.add_argument("-s", "--step", type=int, help="Step to load")
    parser.add_argument("--allow-unverified-tokenizer", action="store_true",
                        help="Allow a legacy checkpoint with no verified tokenizer binding")
    parser.add_argument("-p", "--prompt", help="Prompt the model, get a single response back")
    parser.add_argument("--system", default="", help="Optional system instruction for the first turn")
    parser.add_argument("--device-type", default="", choices=("cuda", "cpu", "mps"),
                        help="Device type for evaluation (default: autodetect)")
    args = parser.parse_args(argv)
    one_shot = args.prompt is not None
    if one_shot and not args.prompt.strip():
        parser.error("--prompt must contain nonempty text")
    try:
        generation = resolve_generation_config(args, defaults=CLI_GENERATION_DEFAULTS)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    device_type = args.device_type or autodetect_device_type()
    _, _, _, _, device = compute_init(device_type)
    model, tokenizer, meta = load_model(
        args.source, device, phase="eval", model_tag=args.model_tag, step=args.step,
        attention_backend=args.attention_backend, allow_unverified_tokenizer=args.allow_unverified_tokenizer,
    )
    engine = Engine(model, tokenizer, resolve_context_policy(model.config, meta))
    # Interactive history needs a synthetic end marker for a length-limited reply.
    generation_budget = generation.max_new_tokens + (0 if one_shot else 1)
    generation_kwargs = generation.engine_kwargs()
    print("Generation settings " + json.dumps(generation.as_dict(), sort_keys=True), file=sys.stderr)
    if not one_shot:
        print("\nNanoChat Interactive Mode")
        print("-" * 50)
        print("Type 'quit' or 'exit' to end the conversation")
        print("Type 'clear' to start a new conversation")
        print("-" * 50)

    conversation_tokens = None
    while True:
        if one_shot:
            user_input = args.prompt
        else:
            try:
                user_input = input("\nUser: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            command = user_input.lower()
            if command in ("quit", "exit"):
                print("Goodbye!")
                break
            if command == "clear":
                conversation_tokens = None
                print("Conversation cleared.")
                continue
            if not user_input:
                continue

        try:
            # Build the next turn separately so a refused request cannot corrupt history.
            candidate_tokens = tokenizer.render_next_turn(
                user_input, history_tokens=conversation_tokens, system_text=args.system,
            )
            engine.context_policy.check_request(len(candidate_tokens), generation_budget, model=model)
        except ValueError as error:
            if one_shot:
                print(f"Request rejected: {error}")
                return 2
            print(f"Request rejected: {error}. Use 'clear' or a smaller --max-new-tokens.")
            continue

        print("\nAssistant: ", end="", flush=True)
        try:
            response_parser = AssistantResponseParser(tokenizer, enable_tools=generation.enable_tools, stream=True)
            for step in engine.generate_steps(candidate_tokens, **generation_kwargs):
                chunk = response_parser.feed(step)
                if chunk:
                    print(chunk, end="", flush=True)
            tail = response_parser.close()
            if tail:
                print(tail, end="", flush=True)
            response = response_parser.response
            if not response.content.strip():
                displayed_results = [
                    tokenizer.decode(list(event.result_token_ids))
                    for event in response.tool_results if event.status == "success" and event.complete
                ]
                if displayed_results:
                    print("\n".join(displayed_results), end="", flush=True)
        except ValueError as error:
            print(f"\nRequest rejected: {error}")
            if one_shot:
                return 2
            continue
        print()
        if one_shot:
            break
        # Replay the original model and tool tokens. The synthetic ending belongs
        # to history separately from the actual EOS/BOS stored on the response.
        history_assistant_end = tokenizer.encode_special("<|assistant_end|>")
        conversation_tokens = [*candidate_tokens, *response.history_token_ids, history_assistant_end]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

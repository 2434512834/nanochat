"""
New and upgraded chat mode because a lot of the code has changed since the last one.

Intended to be run single GPU only atm:
python -m scripts.chat_cli
"""
import argparse
import torch
from nanochat.common import compute_init, autodetect_device_type
from nanochat.engine import Engine
from nanochat.context_policy import resolve_context_policy
from nanochat.checkpoint_manager import load_model
from nanochat.flash_attention import add_attention_backend_argument


def collect_response_tokens(token_stream, response_tokens):
    for step in token_stream:
        if not step.active_mask[0]:
            continue
        token = step.token_ids[0]  # The CLI generates one sample at a time.
        response_tokens.append(token)
        yield token


parser = argparse.ArgumentParser(description='Chat with the model')
add_attention_backend_argument(parser)
parser.add_argument('-i', '--source', type=str, default="sft", help="Source of the model: sft|rl")
parser.add_argument('-g', '--model-tag', type=str, default=None, help='Model tag to load')
parser.add_argument('-s', '--step', type=int, default=None, help='Step to load')
parser.add_argument('--allow-unverified-tokenizer', action='store_true', help='Allow a legacy checkpoint with no verified tokenizer binding')
parser.add_argument('-p', '--prompt', type=str, default='', help='Prompt the model, get a single response back')
parser.add_argument('-t', '--temperature', type=float, default=0.6, help='Temperature for generation')
parser.add_argument('-k', '--top-k', type=int, default=50, help='Top-k sampling parameter')
parser.add_argument('-m', '--max-new-tokens', type=int, default=256, help='Maximum assistant tokens per response')
parser.add_argument('--device-type', type=str, default='', choices=['cuda', 'cpu', 'mps'], help='Device type for evaluation: cuda|cpu|mps. empty => autodetect')
args = parser.parse_args()
if args.max_new_tokens < 1:
    parser.error('--max-new-tokens must be positive')

# Init the model and tokenizer

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
model, tokenizer, meta = load_model(
    args.source, device, phase="eval", model_tag=args.model_tag, step=args.step,
    attention_backend=args.attention_backend,
    allow_unverified_tokenizer=args.allow_unverified_tokenizer,
)

# Special tokens for the chat state machine
bos = tokenizer.get_bos_token_id()
user_start, user_end = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|user_end|>")
assistant_start, assistant_end = tokenizer.encode_special("<|assistant_start|>"), tokenizer.encode_special("<|assistant_end|>")

# Create Engine for efficient generation
engine = Engine(model, tokenizer, resolve_context_policy(model.config, meta))

print("\nNanoChat Interactive Mode")
print("-" * 50)
print("Type 'quit' or 'exit' to end the conversation")
print("Type 'clear' to start a new conversation")
print("-" * 50)

conversation_tokens = [bos]

while True:

    if args.prompt:
        # Get the prompt from the launch command
        user_input = args.prompt
    else:
        # Get the prompt interactively from the console
        try:
            user_input = input("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

    # Handle special commands
    if user_input.lower() in ['quit', 'exit']:
        print("Goodbye!")
        break

    if user_input.lower() == 'clear':
        conversation_tokens = [bos]
        print("Conversation cleared.")
        continue

    if not user_input:
        continue

    # Build the next turn separately so a refused request cannot corrupt history.
    candidate_tokens = [*conversation_tokens, user_start, *tokenizer.encode(user_input), user_end, assistant_start]
    generate_kwargs = {
        "num_samples": 1,
        "max_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
    }
    try:
        # Reserve one position for a synthetic assistant_end when generation
        # reaches its token budget before sampling the terminal token.
        engine.context_policy.check_request(
            len(candidate_tokens), args.max_new_tokens + 1, model=model,
        )
    except ValueError as error:
        print(f"Request rejected: {error}. Use 'clear' or a smaller --max-new-tokens.")
        if args.prompt:
            break
        continue
    response_tokens = []
    print("\nAssistant: ", end="", flush=True)
    try:
        token_stream = engine.generate_steps(candidate_tokens, **generate_kwargs)
        response_token_ids = collect_response_tokens(token_stream, response_tokens)
        for text in tokenizer.decode_stream(response_token_ids):
            print(text, end="", flush=True)
    except ValueError as error:
        print(f"\nRequest rejected: {error}")
        if args.prompt:
            break
        continue
    print()
    # we have to ensure that the assistant end token is the last token
    # so even if generation ends due to max tokens, we have to append it to the end
    if not response_tokens or response_tokens[-1] != assistant_end:
        response_tokens.append(assistant_end)
    conversation_tokens = candidate_tokens + response_tokens

    # In the prompt mode, we only want a single response and exit
    if args.prompt:
        break

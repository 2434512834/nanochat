"""Run interactive or single-response chat with a nanochat checkpoint."""

import argparse
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict
import json
import sys
from time import perf_counter

import torch

from nanochat.assistant_response import AssistantResponseParser
from nanochat.attention_report import hybrid_execution
from nanochat.chat_protocol import append_assistant_turn, request_budget
from nanochat.inference import add_inference_weight_arguments, load_inference_model as load_model, qsa_inference_overrides
from nanochat.common import autodetect_device_type, compute_init
from nanochat.context_policy import resolve_context_policy
from nanochat.engine import Engine, validate_repetition_penalty
from nanochat.flash_attention import ATTENTION_BACKENDS
from nanochat.generation_config import (
    CLI_GENERATION_DEFAULTS, add_generation_arguments, resolve_generation_config,
)
from nanochat.reasoning.answer_verification import arithmetic_goal, verify_arithmetic_answer
from nanochat.reasoning.protocol import ANSWER_MODES, condition_prompt


class InferencePerformance:
    """Measure one generation attempt at the iterator boundary."""

    def __init__(self, device, prompt_tokens):
        self.device = torch.device(device)
        self.prompt_tokens = prompt_tokens
        self.generated_tokens = 0
        self.first = None
        self.last = 0.0
        self.peak = None
        self.baseline = None

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def measure(self, steps):
        self.synchronize()
        if self.device.type == "cuda":
            self.baseline = torch.cuda.memory_allocated(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        steps = iter(steps)
        elapsed = 0.0
        while True:
            start = perf_counter()
            try:
                step = next(steps)
            except StopIteration:
                self.synchronize()
                break
            self.synchronize()
            elapsed += perf_counter() - start
            # The mask identifies model-sampled tokens, including EOS/BOS,
            # and excludes calculator tokens injected into the stream.
            if step.active_mask[0] and step.token_masks[0]:
                self.generated_tokens += 1
                if self.first is None:
                    self.first = elapsed
                self.last = elapsed
            yield step
        if self.baseline is not None:
            self.peak = torch.cuda.max_memory_allocated(self.device)

    def print_summary(self, *, file):
        ttft = self.first
        tpot = None
        if ttft is not None and self.generated_tokens > 1:
            tpot = (self.last - ttft) / (self.generated_tokens - 1)
        speed = f"{self.generated_tokens / self.last:.2f} tokens/s" if self.last > 0 else "N/A"
        vram = "N/A"
        if self.peak is not None:
            vram = (f"{self.peak / (1 << 20):.2f} MiB "
                    f"(baseline {self.baseline / (1 << 20):.2f} MiB, "
                    f"+{(self.peak - self.baseline) / (1 << 20):.2f} MiB)")
        print("\nInference Performance", file=file)
        print("---------------------", file=file)
        print(f"Prompt Tokens:       {self.prompt_tokens}", file=file)
        print(f"Generated Tokens:    {self.generated_tokens}", file=file)
        print("TTFT:                " + (f"{ttft * 1000:.2f} ms" if ttft is not None else "N/A"), file=file)
        print("Decode TPOT:         " + (f"{tpot * 1000:.2f} ms" if tpot is not None else "N/A"), file=file)
        print(f"Generation Speed:    {speed}", file=file)
        print(f"Peak VRAM:           {vram}", file=file)


def verified_arithmetic_response(engine, tokenizer, prompt, retry_prompt, settings, goal, *, generate_steps=None):
    """Use the remaining generation budget for at most one evidence-triggered retry."""
    def generate(tokens, budget):
        parser = AssistantResponseParser(tokenizer, enable_tools=settings["enable_tools"], stream=False,
                                         answer_mode="direct")
        for step in generate_steps(tokens, **{**settings, "max_tokens": budget}):
            parser.feed(step)
        parser.close()
        return parser.response

    if generate_steps is None:
        generate_steps = engine.generate_steps
    first = generate(prompt, settings["max_tokens"])
    status = verify_arithmetic_answer(goal, first.content)
    spent = len(first.raw_token_ids)
    report = {"status": status, "attempts": 1, "generated_tokens": spent}
    remaining = settings["max_tokens"] - spent
    if status == "failed" and remaining >= 2:
        revised_prompt = retry_prompt(remaining)
        if revised_prompt is not None:
            revised = generate(revised_prompt, remaining)
            status = verify_arithmetic_answer(goal, revised.content)
            report.update(status=status, attempts=2, generated_tokens=spent + len(revised.raw_token_ids))
            return revised if status == "passed" else None, report
    return first if status == "passed" else None, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention-backend", choices=ATTENTION_BACKENDS,
                        help="Attention backend (default: $NANOCHAT_INFER_ATTENTION_BACKEND, or FA2 on CUDA BF16)")
    parser.add_argument("--sdpa-kernel", choices=("math", "flash", "efficient", "cudnn"),
                        help="Pin the PyTorch SDPA kernel for this invocation")
    add_inference_weight_arguments(parser)
    parser.add_argument("--prefix-cache-mib", type=int, default=0,
                        help="KV snapshot budget for this local conversation in MiB (default: disabled)")
    add_generation_arguments(parser, short_flags=True)
    parser.add_argument("--top-p", type=float, default=1., help="Nucleus probability after top-k, in (0, 1]")
    parser.add_argument("--repetition-penalty", type=float, default=1., help="Native history penalty (1 disables)")
    parser.add_argument("--prefill-chunk-size", type=int, help="Prompt tokens per forward (default: whole prompt)")
    parser.add_argument("--control-level", type=int, choices=range(4),
                        help="Optional compression level for a conditional SFT checkpoint (default: no injection)")
    parser.add_argument("-i", "--source", default="sft", help="Model source: base, cpt, sft, distill, dpo, rl or rlvr")
    parser.add_argument("-g", "--model-tag", help="Model tag to load")
    parser.add_argument("-s", "--step", type=int, help="Step to load")
    parser.add_argument("-p", "--prompt", help="Prompt the model, get a single response back")
    parser.add_argument("--show-performance", action="store_true", help="Show inference performance per response")
    parser.add_argument("--system", default="", help="Optional system instruction for the first turn")
    parser.add_argument("--answer-mode", choices=ANSWER_MODES, default="chat")
    parser.add_argument("--verify-arithmetic", action="store_true",
                        help="Verify explicit integer arithmetic answers and retry one clear mismatch")
    parser.add_argument("--show-reasoning", type=int, choices=(0, 1), default=0,
                        help="Display the generated steps in text mode")
    parser.add_argument("--max-steps", type=int,
                        help="Reject a stepwise response with more than this many steps after generation")
    parser.add_argument("--enable-tools", type=int, choices=(0, 1), help="Override tool execution")
    parser.add_argument("--speculative", action="store_true", help="Use verified MTP on a greedy, tool-free native checkpoint")
    parser.add_argument("--mtp-draft-cache", action="store_true", help="Cache the speculative MTP draft attention state")
    parser.add_argument("--mtp-draft-tokens", type=int, choices=(1, 2, 3), default=1,
                        help="Maximum recursive MTP drafts per verification (requires matching training depth)")
    parser.add_argument("--json", action="store_true", help="Emit the full structured one-shot response")
    parser.add_argument("--device-type", default="", choices=("cuda", "cpu", "mps"),
                        help="Device type for evaluation (default: autodetect)")
    args = parser.parse_args(argv)
    if args.sdpa_kernel is None:
        return run_chat(args, parser)
    if args.attention_backend != "sdpa":
        parser.error("--sdpa-kernel requires --attention-backend=sdpa")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    kernel = {
        "math": SDPBackend.MATH,
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "cudnn": SDPBackend.CUDNN_ATTENTION,
    }[args.sdpa_kernel]
    with sdpa_kernel(kernel):
        print(f"SDPA kernel: {args.sdpa_kernel}", file=sys.stderr)
        return run_chat(args, parser)


def run_chat(args, parser):
    overrides = qsa_inference_overrides(args)
    if args.control_level is not None and (args.speculative or args.verify_arithmetic):
        parser.error("--control-level requires native, non-speculative text generation without arithmetic retries")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    try:
        validate_repetition_penalty(args.repetition_penalty)
    except ValueError as exc:
        parser.error(str(exc))
    if args.repetition_penalty != 1 and args.speculative:
        parser.error("--repetition-penalty requires ordinary native decoding")
    if args.mtp_draft_cache and not args.speculative:
        parser.error("--mtp-draft-cache requires --speculative")
    if args.mtp_draft_tokens > 1 and (not args.speculative or args.mtp_draft_cache):
        parser.error("--mtp-draft-tokens > 1 requires --speculative without --mtp-draft-cache")
    if args.speculative and (args.prefix_cache_mib or args.prefill_chunk_size):
        parser.error("--speculative requires the native engine with ordinary prefill")
    if args.prefix_cache_mib < 0:
        parser.error("--prefix-cache-mib must be non-negative")
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < 1:
        parser.error("--prefill-chunk-size must be positive")
    one_shot = args.prompt is not None
    if one_shot and not args.prompt.strip():
        parser.error("--prompt must contain nonempty text")
    if args.json and not one_shot:
        parser.error("--json requires --prompt")
    if args.verify_arithmetic and args.answer_mode != "direct":
        parser.error("--verify-arithmetic requires --answer-mode direct")
    if args.max_steps is not None and (args.max_steps < 1 or args.answer_mode != "steps"):
        parser.error("--max-steps requires steps mode and a positive integer")
    if args.enable_tools is not None:
        if args.tools is not None:
            parser.error("Select one of --enable-tools or --tools")
        args.tools = "calculator" if args.enable_tools else "off"
    try:
        generation = resolve_generation_config(args, defaults=CLI_GENERATION_DEFAULTS)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    output = sys.stdout
    with redirect_stdout(sys.stderr) if args.json else nullcontext():
        device_type = args.device_type or autodetect_device_type()
        _, _, _, _, device = compute_init(device_type)
        model, tokenizer, meta = load_model(
            args.source, device, resident_weights=args.resident_weights, model_tag=args.model_tag, step=args.step,
            diagnostic_checkpoint=args.diagnostic_checkpoint, checkpoint_id=args.checkpoint_id,
            inference_context_len=args.inference_context_len, inference_dtype=args.inference_dtype,
            context_validation_report=args.context_validation_report,
            attention_backend=args.attention_backend,
            **({"qsa_overrides": overrides} if overrides else {}),
            **({"prepack_qkv": True} if args.prepack_qkv else {}),
            **({"moe_skip_empty": True} if args.moe_skip_empty else {}),
        )
        if args.mtp_draft_tokens > 1:
            trained_depth = ((meta or {}).get("user_config") or {}).get("mtp_depth")
            if type(trained_depth) is not int or trained_depth < args.mtp_draft_tokens:
                parser.error("Checkpoint does not record sufficient MTP training depth")
        policy = getattr(model, "context_policy", None) or resolve_context_policy(model.config, meta)
        options = {"prefix_cache_bytes": args.prefix_cache_mib << 20} if args.prefix_cache_mib else {}
        engine = Engine(model, tokenizer, policy, **options)
    # Leave one slot for the assistant ending in both one-shot and interactive CLI requests.
    generation_budget = request_budget(generation.max_new_tokens)
    generation_kwargs = generation.engine_kwargs()
    if args.repetition_penalty != 1:
        generation_kwargs["repetition_penalty"] = args.repetition_penalty
        print(f"Repetition penalty {args.repetition_penalty}", file=sys.stderr)
    if args.control_level is not None:
        if not getattr(model.config, "conditional_embedding", False):
            parser.error("--control-level requires a conditional embedding checkpoint")
        generation_kwargs["control_level"] = args.control_level
        print(f"Compression embedding level {args.control_level}", file=sys.stderr)
    if args.top_p < 1:
        generation_kwargs["top_p"] = args.top_p
        print(f"Top-p sampling threshold {args.top_p}", file=sys.stderr)
    if args.speculative:
        generation_kwargs["speculative"] = True
        if args.mtp_draft_tokens > 1:
            generation_kwargs["mtp_draft_tokens"] = args.mtp_draft_tokens
        if args.mtp_draft_cache:
            generation_kwargs["mtp_draft_cache"] = True
    if args.prefix_cache_mib:
        generation_kwargs["cache_scope"] = "local-cli"
    if args.prefill_chunk_size is not None:
        generation_kwargs["prefill_chunk_size"] = args.prefill_chunk_size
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
                if args.prefix_cache_mib:
                    engine.prefix_cache.clear()
                conversation_tokens = None
                print("Conversation cleared.")
                continue
            if not user_input:
                continue

        try:
            # Build the next turn separately so a refused request cannot corrupt history.
            candidate_tokens = tokenizer.render_next_turn(
                condition_prompt(user_input, args.answer_mode),
                history_tokens=conversation_tokens, system_text=args.system,
            )
            engine.context_policy.check_request(len(candidate_tokens), generation_budget, model=model)
        except ValueError as error:
            if one_shot:
                print(f"Request rejected: {error}", file=sys.stderr if args.json else sys.stdout)
                return 2
            print(f"Request rejected: {error}. Use 'clear' or a smaller --max-new-tokens.")
            continue

        if not args.json:
            print("\nAssistant: ", end="", flush=True)
        performance = []

        def generate_steps(tokens, **settings):
            steps = engine.generate_steps(tokens, **settings)
            if not args.show_performance:
                return steps
            measurement = InferencePerformance(device, len(tokens))
            performance.append(measurement)
            return measurement.measure(steps)

        try:
            goal = arithmetic_goal(user_input) if args.verify_arithmetic else None
            if goal is not None:
                def retry_prompt(remaining):
                    retry_text = f"{user_input}\n\n上一次结果未通过算式校验。请重新计算，并只输出最终整数。"
                    try:
                        tokens = tokenizer.render_next_turn(
                            condition_prompt(retry_text, "direct"),
                            history_tokens=conversation_tokens, system_text=args.system,
                        )
                        engine.context_policy.check_request(len(tokens), request_budget(remaining),
                                                            model=model)
                    except ValueError:
                        return None
                    return tokens

                response, verification = verified_arithmetic_response(
                    engine, tokenizer, candidate_tokens, retry_prompt, generation_kwargs, goal,
                    generate_steps=generate_steps,
                )
                if args.json:
                    result = asdict(response) if response is not None else {"content": ""}
                    print(json.dumps({**result, "arithmetic_verification": verification}, ensure_ascii=False))
                elif response is not None:
                    print(response.content)
                else:
                    print("[未得到通过整数校验的答案]")
                for measurement in performance:
                    measurement.print_summary(file=sys.stderr if args.json else output)
                if one_shot:
                    return 0 if response is not None else 3
                if response is not None:
                    conversation_tokens = append_assistant_turn(tokenizer, candidate_tokens, response.history_token_ids)
                continue
            response_parser = AssistantResponseParser(
                tokenizer, enable_tools=generation.enable_tools, stream=not args.json,
                answer_mode=args.answer_mode, max_steps=args.max_steps,
            )
            for step in generate_steps(candidate_tokens, **generation_kwargs):
                chunk = response_parser.feed(step)
                if chunk:
                    print(chunk, end="", flush=True)
            tail = response_parser.close()
            if tail:
                print(tail, end="", flush=True)
            response = response_parser.response
            if args.json:
                result = asdict(response)
                if args.verify_arithmetic:
                    result["arithmetic_verification"] = {"status": "unsupported"}
                print(json.dumps(result, ensure_ascii=False))
            elif args.answer_mode != "chat":
                if response.content:
                    display = response.visible_content if args.show_reasoning else response.content
                    print(display, end="", flush=True)
                else:
                    reason = response.reason_code or response.finish_reason
                    print(f"[回复不完整 · {reason}]", end="", flush=True)
            elif generation.enable_tools and not response.content.strip():
                displayed_results = [
                    tokenizer.decode(list(event.result_token_ids))
                    for event in response.tool_results if event.status == "success" and event.complete
                ]
                if displayed_results:
                    print("\n".join(displayed_results), end="", flush=True)
        except ValueError as error:
            print(f"\nRequest rejected: {error}", file=sys.stderr if args.json else sys.stdout)
            if one_shot:
                return 2
            continue
        if overrides or getattr(model.config, "qsa_budget", None) is not None:
            print("QSA execution " + json.dumps(hybrid_execution(model)), file=sys.stderr)
        if not args.json:
            print()
        for measurement in performance:
            measurement.print_summary(file=sys.stderr if args.json else output)
        if one_shot:
            return 3 if args.answer_mode != "chat" and not response.content else 0
        # Replay the original model and tool tokens. The synthetic ending belongs
        # to history separately from the actual EOS/BOS stored on the response.
        conversation_tokens = append_assistant_turn(tokenizer, candidate_tokens, response.history_token_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

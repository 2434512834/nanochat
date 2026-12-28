"""Run interactive or single-response chat with a nanochat checkpoint."""

import argparse
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict
import json
import sys

from nanochat.assistant_response import AssistantResponseParser
from nanochat.attention.config import QSA_BACKENDS, QSA_DEFAULTS, QSA_INDEX_BACKENDS
from nanochat.attention_report import hybrid_execution
from nanochat.chat_protocol import append_assistant_turn, request_budget
from nanochat.inference import add_inference_weight_arguments, load_inference_model as load_model
from nanochat.common import autodetect_device_type, compute_init
from nanochat.context_policy import resolve_context_policy
from nanochat.engine import Engine, validate_repetition_penalty
from nanochat.flash_attention import ATTENTION_BACKENDS
from nanochat.generation_config import (
    CLI_GENERATION_DEFAULTS, add_generation_arguments, resolve_generation_config,
)
from nanochat.reasoning.answer_verification import arithmetic_goal, verify_arithmetic_answer
from nanochat.reasoning.protocol import ANSWER_MODES, condition_prompt


def verified_arithmetic_response(engine, tokenizer, prompt, retry_prompt, settings, goal):
    """Use the remaining generation budget for at most one evidence-triggered retry."""
    def generate(tokens, budget):
        parser = AssistantResponseParser(tokenizer, enable_tools=settings["enable_tools"], stream=False,
                                         answer_mode="direct")
        for step in engine.generate_steps(tokens, **{**settings, "max_tokens": budget}):
            parser.feed(step)
        parser.close()
        return parser.response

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


def qwen_chat(args, generation, device):
    """Use HF's Qwen template and KV cache with the common checkpoint selector."""
    import torch
    from nanochat.qwen_runtime import resolve_qwen, load_qwen
    from nanochat.qwen_inference import GreedyGraph, prepare_inference
    path = resolve_qwen(args.qwen, args.step)
    if path is None:
        raise ValueError("Expected a local Qwen model, adapter or training directory")
    model, tok, meta = load_qwen(path, args.step, device, "eval", args.attention_backend)
    mode = meta["mode"]
    if mode in ("bf16", "fp8") and not getattr(model, "peft_config", None):
        if device.type == "cuda":
            if args.qwen_precision == "auto":
                mode = "bf16"
                if args.qwen_priority == "memory":
                    mode = "fp8" if torch.cuda.get_device_capability(device) >= (8, 9) else "int8"
            elif args.qwen_precision != "checkpoint":
                mode = args.qwen_precision
            if args.qwen_keep_bf16 != "auto":
                prepare_inference(model, mode, cache=args.resident_weights, keep_bf16=args.qwen_keep_bf16)
        else:
            if args.qwen_precision not in ("checkpoint","auto"):
                raise ValueError("Explicit Qwen quantization needs CUDA")
            mode = "float32"
    elif args.qwen_precision not in ("checkpoint","auto") or args.qwen_graph:
        raise ValueError("Adapter inference preserves its original precision and uses eager decoding")
    if args.inference_dtype not in (None, "auto", str(model.dtype).split(".")[-1]):
        raise ValueError("Requested inference dtype does not match Qwen base weights")
    limit = model.config.max_position_embeddings
    if args.inference_context_len is not None:
        limit = min(limit, args.inference_context_len)
    graph = None
    calibration = {}
    torch.manual_seed(generation.seed)
    initial = [{"role": "system", "content": args.system}] if args.system else []
    history = initial.copy()
    while True:
        if args.prompt is None:
            try:
                prompt = input("User: ").strip()
            except EOFError:
                return
            if prompt in ("quit", "exit"):
                return
            if prompt == "clear":
                history = initial.copy()
                continue
            if not prompt:
                continue
        else:
            prompt = args.prompt
        history.append({"role": "user", "content": prompt})
        text = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        batch = tok(text, add_special_tokens=False, return_tensors="pt").to(device)
        length = batch.input_ids.size(1)
        needed = length + generation.max_new_tokens
        if needed > limit:
            raise ValueError(f"Qwen context limit exceeded: {needed} > {limit}")
        if args.qwen_keep_bf16 == "auto" and not calibration:
            prepare_inference(model, mode, keep_bf16="auto", calibration_ids=batch.input_ids[:, :512],
                              max_error=args.qwen_max_error, report=calibration)
        sample = generation.temperature > 0
        if args.qwen_graph:
            if graph is None or graph.capacity < needed:
                graph = GreedyGraph(model, min(limit, 1 << (needed-1).bit_length()))
            ids = graph.generate(batch.input_ids, generation.max_new_tokens, model.generation_config.eos_token_id)
        else:
            tokens = model.generate(**batch, use_cache=True, max_new_tokens=generation.max_new_tokens,
                                    do_sample=sample, temperature=generation.temperature if sample else None,
                                    top_k=(generation.top_k or 0) if sample else None,
                                    top_p=args.top_p if sample else None)
            ids = tokens[0, length:]
        answer = tok.decode(ids, skip_special_tokens=True)
        history.append({"role":"assistant", "content":answer})
        response = dict(content=answer, step=meta["step"], mode=mode)
        if calibration:
            response["protected_projections"] = [k for k, v in calibration.items() if v["bf16"]]
        if args.qwen_keep_bf16 != "none":
            response["keep_bf16"] = args.qwen_keep_bf16
        print(json.dumps(response, ensure_ascii=False) if args.json else answer)
        if args.prompt is not None:
            return


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention-backend", choices=ATTENTION_BACKENDS,
                        help="Attention backend (default: $NANOCHAT_INFER_ATTENTION_BACKEND, or FA2 on CUDA BF16/FP16)")
    parser.add_argument("--sdpa-kernel", choices=("math", "flash", "efficient", "cudnn"),
                        help="Pin the PyTorch SDPA kernel for this invocation")
    add_inference_weight_arguments(parser)
    qsa = parser.add_argument_group("QSA evaluation overrides", "Omitted options inherit the checkpoint.")
    qsa.add_argument("--qsa-attention-backend", choices=QSA_BACKENDS)
    qsa.add_argument("--qsa-index-backend", choices=QSA_INDEX_BACKENDS)
    qsa.add_argument("--qsa-index-tile", type=int)
    for name, default in QSA_DEFAULTS.items():
        if isinstance(default, bool):
            qsa.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction)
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
    parser.add_argument("--qwen", help="Local Qwen checkpoint or training run directory")
    parser.add_argument("--qwen-precision", choices=("checkpoint","auto","bf16","fp8","fp8-row","int8","nf4","fp4"),
                        default="checkpoint")
    parser.add_argument("--qwen-keep-bf16", choices=("none", "edges", "attention-edges", "auto"), default="none",
                        help="Auto calibrates on up to 512 tokens from the first prompt")
    parser.add_argument("--qwen-max-error", type=float, default=0.10,
                        help="Maximum relative projection output error for auto calibration")
    parser.add_argument("--qwen-priority", choices=("speed","memory"), default="speed",
                        help="Auto: BF16 for speed, packed FP8 on SM89+ or INT8 for memory")
    parser.add_argument("--qwen-graph", action="store_true", help="Reusable CUDA greedy decoding (-t 0)")
    parser.add_argument("-s", "--step", type=int, help="Step to load")
    parser.add_argument("-p", "--prompt", help="Prompt the model, get a single response back")
    parser.add_argument("--system", default="", help="Optional system instruction for the first turn")
    parser.add_argument("--answer-mode", choices=ANSWER_MODES, default="chat")
    parser.add_argument("--ins-execution-mode", choices=("direct", "two-pass-reference", "two-pass-gpu-resident"),
                        default="direct")
    parser.add_argument("--max-understanding-tokens", type=int, default=32)
    parser.add_argument("--max-execution-tokens", type=int, default=128)
    parser.add_argument("--ins-total-budget", type=int)
    parser.add_argument("--ins-timeout", type=float, help="ISN wall-clock timeout in seconds")
    parser.add_argument("--ins-sampler", choices=("eager", "compile", "cuda-graph"), default="eager")
    parser.add_argument("--ins-strict-cache", action="store_true", help="Read and check each device KV position on host")
    parser.add_argument("--show-understanding", type=int, choices=(0, 1), default=0)
    parser.add_argument("--verify-arithmetic", action="store_true",
                        help="Verify explicit integer arithmetic answers and retry one clear mismatch")
    parser.add_argument("--show-reasoning", type=int, choices=(0, 1), default=0,
                        help="Display the generated steps in text mode")
    parser.add_argument("--max-steps", type=int,
                        help="Reject a stepwise response with more than this many steps after generation")
    parser.add_argument("--enable-tools", type=int, choices=(0, 1), help="Override tool execution")
    parser.add_argument("--speculative", action="store_true", help="Use verified MTP on a greedy, tool-free native checkpoint")
    parser.add_argument("--mtp-draft-cache", action="store_true", help="Cache the speculative MTP draft attention state")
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
    two_pass = args.ins_execution_mode != "direct"
    if args.ins_sampler != "eager" and args.ins_execution_mode != "two-pass-gpu-resident":
        parser.error("--ins-sampler requires two-pass-gpu-resident")
    if not two_pass and (args.show_understanding or args.ins_timeout is not None or args.ins_total_budget is not None):
        parser.error("Understanding output, ISN timeout and total budget require a two-pass mode")
    if two_pass and (args.qwen or args.control_level is not None or args.speculative or args.system
                     or args.answer_mode != "chat" or args.verify_arithmetic or args.prefix_cache_mib
                     or args.prefill_chunk_size or args.repetition_penalty != 1 or args.tools == "calculator"
                     or args.enable_tools or args.temperature not in (None, 0) or args.generation_config
                     or args.max_new_tokens is not None or args.top_p != 1 or args.top_k not in (None, 0)):
        parser.error("ISN uses independent greedy native requests and dedicated phase budgets")
    overrides = {k: getattr(args, k) for k in QSA_DEFAULTS if getattr(args, k) is not None}
    if overrides and args.qwen:
        parser.error("QSA overrides require a native GDN+QSA checkpoint")
    if args.control_level is not None and (args.qwen or args.speculative or args.verify_arithmetic):
        parser.error("--control-level requires native, non-speculative text generation without arithmetic retries")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    try:
        validate_repetition_penalty(args.repetition_penalty)
    except ValueError as exc:
        parser.error(str(exc))
    if args.repetition_penalty != 1 and (args.qwen or args.speculative):
        parser.error("--repetition-penalty requires ordinary native decoding")
    if args.mtp_draft_cache and not args.speculative:
        parser.error("--mtp-draft-cache requires --speculative")
    if (args.packed_mx or args.moe_skip_empty) and args.qwen:
        parser.error("--packed-mx and --moe-skip-empty require native checkpoints")
    if args.prepack_qkv and args.qwen:
        parser.error("--prepack-qkv requires a native checkpoint")
    if args.speculative and (args.qwen or args.prefix_cache_mib or args.prefill_chunk_size):
        parser.error("--speculative requires the native engine with ordinary prefill")
    if args.qwen_keep_bf16 != "none" and args.qwen_precision not in ("fp8-row", "nf4", "fp4"):
        parser.error("--qwen-keep-bf16 requires --qwen-precision fp8-row, nf4 or fp4")
    if args.qwen_graph and args.qwen_precision in ("nf4", "fp4"):
        parser.error("4-bit Qwen inference uses eager decoding")
    if not args.qwen and (args.qwen_graph or args.qwen_precision != "checkpoint" or args.qwen_priority != "speed"):
        parser.error("Qwen options require --qwen")
    if args.qwen_priority == "memory" and args.qwen_precision != "auto":
        parser.error("--qwen-priority memory requires --qwen-precision auto")
    if args.qwen and args.inference_context_len is not None and args.inference_context_len < 1:
        parser.error("--inference-context-len must be positive")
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
        if args.qwen:
            if args.qwen_graph and (device.type != "cuda" or generation.temperature != 0):
                parser.error("--qwen-graph requires CUDA and greedy decoding (-t 0)")
            if args.context_validation_report or (not args.resident_weights and (
                    args.qwen_precision in ("int8","fp8-row","nf4","fp4") or args.qwen_priority == "memory")):
                parser.error("Unsupported Qwen context report or non-resident packed projection")
            if (args.verify_arithmetic or args.prefix_cache_mib or args.prefill_chunk_size or args.model_tag
                    or args.tools == "calculator" or generation.num_samples != 1 or args.answer_mode == "steps"):
                parser.error("Qwen supports one chat or direct response without nanochat tools or prefix caching")
            with redirect_stdout(output):
                try:
                    return qwen_chat(args, generation, device)
                except ValueError as exc:
                    parser.error(str(exc))
        model, tokenizer, meta = load_model(
            args.source, device, resident_weights=args.resident_weights, model_tag=args.model_tag, step=args.step,
            inference_context_len=args.inference_context_len, inference_dtype=args.inference_dtype,
            context_validation_report=args.context_validation_report,
            attention_backend=args.attention_backend,
            **({"qsa_overrides": overrides} if overrides else {}),
            **({"prepack_qkv": True} if args.prepack_qkv else {}),
            **({"packed_mx": True} if args.packed_mx else {}),
            **({"moe_skip_empty": True} if args.moe_skip_empty else {}),
        )
        policy = getattr(model, "context_policy", None) or resolve_context_policy(model.config, meta)
        options = {"prefix_cache_bytes": args.prefix_cache_mib << 20} if args.prefix_cache_mib else {}
        engine = Engine(model, tokenizer, policy, **options)
    if two_pass:
        from nanochat.reasoning.gpu_two_stage import InstructionRuntime
        runtime = InstructionRuntime(engine, args.ins_execution_mode, sampler=args.ins_sampler,
                                     strict_cache=args.ins_strict_cache)
        while True:
            try:
                question = args.prompt if one_shot else input("User: ")
            except (KeyboardInterrupt, EOFError):
                return 0
            if not one_shot and question in ("quit", "exit"):
                return 0
            try:
                result = runtime.generate(question, max_understanding_tokens=args.max_understanding_tokens,
                                          max_execution_tokens=args.max_execution_tokens, timeout=args.ins_timeout,
                                          total_budget=args.ins_total_budget, show_understanding=args.show_understanding)
            except ValueError as exc:
                result = dict(status="failed", content="", error=str(exc))
            if args.json or result["status"] != "finished":
                print(json.dumps(result, ensure_ascii=False))
            else:
                if args.show_understanding:
                    print("理解", result["understanding"])
                print(result["content"])
            if one_shot:
                return 0 if result["status"] == "finished" else 3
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
                )
                if args.json:
                    result = asdict(response) if response is not None else {"content": ""}
                    print(json.dumps({**result, "arithmetic_verification": verification}, ensure_ascii=False))
                elif response is not None:
                    print(response.content)
                else:
                    print("[未得到通过整数校验的答案]")
                if one_shot:
                    return 0 if response is not None else 3
                if response is not None:
                    conversation_tokens = append_assistant_turn(tokenizer, candidate_tokens, response.history_token_ids)
                continue
            response_parser = AssistantResponseParser(
                tokenizer, enable_tools=generation.enable_tools, stream=not args.json,
                answer_mode=args.answer_mode, max_steps=args.max_steps,
            )
            for step in engine.generate_steps(candidate_tokens, **generation_kwargs):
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
        if one_shot:
            return 3 if args.answer_mode != "chat" and not response.content else 0
        # Replay the original model and tool tokens. The synthetic ending belongs
        # to history separately from the actual EOS/BOS stored on the response.
        conversation_tokens = append_assistant_turn(tokenizer, candidate_tokens, response.history_token_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

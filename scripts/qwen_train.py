"""Offline Qwen training, using HF checkpoints and nanochat FP8."""
import argparse
import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import torch
from nanochat import fp8
from nanochat.dataset_isolation import admit_base_dataset, dataset_identity, shard_stat
from nanochat.qwen_runtime import distributed, load_qwen_tokenizer, training_state
from scripts.qwen_quant_check import batches, conversations, conversation_text, evaluate
from nanochat.stage_objectives import distillation_loss
from scripts.qwen_eval_cases import guarded_kd_rate


@contextmanager
def attempt_metrics(workers, output, step):
    stream = None
    error = None
    if not workers.rank:
        try:
            try:
                stream = (output / f"metrics-{step}.jsonl").open("x", encoding="utf-8")
            except FileExistsError:
                stream = (output / f"metrics-{step}-{uuid4().hex}.jsonl").open("x", encoding="utf-8")
        except OSError as exc:
            error = f"{type(exc).__name__}: {exc}"
    if failure := workers.gather(error)[0]:
        raise OSError(f"Cannot open Qwen attempt metrics: {failure}")
    try:
        yield stream
    finally:
        if stream is not None:
            stream.close()


def write_attempt_metric(workers, stream, row):
    error = None
    if stream is not None:
        try:
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        except (OSError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
    if failure := workers.gather(error)[0]:
        raise OSError(f"Cannot write Qwen attempt metrics: {failure}")


class CapturedBackward:
    """Replay only forward/backward. Keep finite checks and updates outside capture."""
    def __init__(self, model, sample):
        self.x = sample.clone()
        self.graph = torch.cuda.CUDAGraph()
        model.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph):
            self.loss = model(self.x, labels=self.x, use_cache=False).loss
            self.loss.backward()

    def __call__(self, x):
        self.x.copy_(x)
        self.graph.replay()
        return self.loss


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--mode", choices=["bf16", "fp8", "nf4", "fp4"], default="bf16")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--kd-teacher", help="Local HF teacher with the same vocabulary")
    p.add_argument("--kd-warmup", type=int, default=10)
    p.add_argument("--kd-lr", type=float, default=1e-5)
    p.add_argument("--kd-temperature", type=float, default=2.)
    p.add_argument("--kd-weight", type=float, default=.5)
    p.add_argument("--validate-all", action="store_true", help="Check the entire LCCC files before training")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch-size", type=int, default=1, help="128-token windows per rank")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--train-batches", type=int, default=100,
                   help="Number of 128-token windows before repeating the training sample")
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--cuda-graph", action="store_true", help="Capture fixed-shape forward/backward after three updates")
    p.add_argument("--benchmark", action="store_true", help="Measure training without saving a final checkpoint")
    casting = p.add_mutually_exclusive_group()
    casting.add_argument("--compile-cast", action="store_true")
    casting.add_argument("--triton-cast", action="store_true")
    args = p.parse_args(argv)
    if args.kd_teacher and (args.cuda_graph or args.kd_warmup < 0 or not 0 <= args.kd_weight <= 1
                            or not all(math.isfinite(v) and v > 0 for v in (args.kd_lr, args.kd_temperature))):
        p.error("KD requires eager execution, positive finite LR/temperature, weight in [0,1] and warmup >= 0")
    if (args.compile_cast or args.triton_cast) and args.mode != "fp8":
        p.error("Cast kernels require --mode fp8")
    if args.steps < 1 or args.save_every < 0 or min(args.train_batches, args.batch_size) < 1:
        p.error("Invalid step count")
    if args.device == "cpu" and args.mode != "bf16":
        p.error("CPU smoke tests support only the unquantized path")
    with distributed(args.device) as workers:
        if args.cuda_graph and (args.device != "cuda" or workers.size != 1 or
                                args.mode not in ("bf16", "fp8") or args.compile_cast):
            p.error("CUDA graphs support one GPU, BF16 or FP8, without --compile-cast")
        if workers.size * args.batch_size > args.train_batches:
            p.error("The global batch exceeds the available training windows")
        train_model(args, workers)


def lccc_inventory(data_dir):
    directory = data_dir.resolve()
    paths = {
        "train": directory / "LCCC-base_train.json",
        "val": directory / "LCCC-base_valid.json",
        "test": directory / "LCCC-base_test.json",
    }
    return {
        split: [(str(directory), str(path))] if split != "test" or path.exists() else []
        for split, path in paths.items()
    }


def lccc_documents(path):
    for turns in conversations(Path(path)):
        yield conversation_text(turns)


def train_model(args, workers):
    report, snapshot = admit_base_dataset(
        args.data, args.output / "data_quality", inventory_builder=lccc_inventory,
        read_documents=lccc_documents, document_view="lccc-qwen-conversation-v1",
    )
    data_identity = dataset_identity(report)
    if args.resume:
        resume_error = None
        try:
            state = training_state(args.resume)
            if state.get("training_data_identity") != data_identity:
                raise ValueError("Qwen BASE resume requires a matching verified dataset identity")
        except Exception as error:
            resume_error = f"{type(error).__name__}: {error}"
        if any(errors := workers.gather(resume_error)):
            raise ValueError(f"Qwen BASE resume refused: {errors}")
    from transformers import AutoModelForCausalLM

    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    adapter = args.mode in ("nf4", "fp4")
    source = args.model if adapter else args.resume or args.model
    tok = load_qwen_tokenizer(args.resume or source)
    teacher = kd_config = None
    averages = {}
    if args.kd_teacher:
        kd_config = dict(teacher=args.kd_teacher, warmup=args.kd_warmup, lr=args.kd_lr,
                         temperature=args.kd_temperature, weight=args.kd_weight)
        if load_qwen_tokenizer(args.kd_teacher).get_vocab() != tok.get_vocab():
            raise ValueError("KD teacher vocabulary mismatch")
        teacher = AutoModelForCausalLM.from_pretrained(
            args.kd_teacher, local_files_only=True, dtype=torch.bfloat16
        ).to(workers.device).eval().requires_grad_(False)
        kd_config["revision"] = teacher.config._commit_hash
    if args.resume:
        if state.get("kd_config") != kd_config:
            raise ValueError("KD configuration changed since checkpoint")
        averages = state.get("kd_averages", {})
    loader_error = None
    try:
        train = batches(Path(snapshot["splits"]["train"][0]["path"]), tok, args.train_batches,
                        workers.device, validate_all=args.validate_all)
        val = batches(Path(snapshot["splits"]["val"][0]["path"]), tok, 64,
                      workers.device, validate_all=args.validate_all)
        for records in snapshot["splits"].values():
            for row in records:
                if shard_stat(row["path"]) != row["stat"]:
                    raise ValueError(f"Dataset file changed after split isolation audit: {row['path']}")
    except Exception as error:
        loader_error = f"{type(error).__name__}: {error}"
    if any(errors := workers.gather(loader_error)):
        raise ValueError(f"Qwen BASE dataset initialization failed: {errors}")
    args.data_hash = hashlib.sha256(torch.cat((train, val)).cpu().numpy().tobytes()).hexdigest()
    if len(set(workers.gather(args.data_hash))) != 1:
        raise ValueError("Inconsistent tokens across ranks")
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16)
    if args.device == "cuda":
        kwargs["device_map"] = {"": workers.device.index}
    if adapter:
        from transformers import BitsAndBytesConfig
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=args.mode,
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
    if teacher is not None and teacher.config.vocab_size != model.config.vocab_size:
        raise ValueError("KD output vocabulary size mismatch")
    if adapter:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        if args.resume:
            model = PeftModel.from_pretrained(model, args.resume, is_trainable=True, local_files_only=True)
        else:
            model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                                     target_modules=["q_proj","v_proj"]))
    if args.mode == "fp8":
        fp8.convert_to_float8_training(model, module_filter_fn=lambda l,n:
            n != "lm_head" and l.in_features % 16 == l.out_features % 16 == 0)
        if args.triton_cast:
            from nanochat.fp8_triton import cast_fp8
            for layer in model.modules():
                if isinstance(layer, fp8.Float8Linear):
                    layer.cast_fp8 = cast_fp8
        elif args.compile_cast:
            # Normalize Parameter vs Tensor and matrix shapes before tracing.
            cast = torch.compile(fp8._to_fp8, dynamic=True)
            def flat_cast(x, dtype):
                data, inv = cast(x.detach().reshape(-1), dtype)
                return data.view_as(x), inv
            for layer in model.modules():
                if isinstance(layer, fp8.Float8Linear):
                    layer.cast_fp8 = flat_cast
    wrapped = workers.wrap(model)
    torch.manual_seed(42 + workers.rank)
    if adapter:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=1e-4, fused=args.device == "cuda")
    else:
        from nanochat.training_routes.mixed_optimizer import mixed_optimizer
        opt = mixed_optimizer(model, lr=1e-5)
    first = 0
    if args.resume:
        if state["mode"] != args.mode or state["model"] != args.model:
            raise ValueError("Mismatched checkpoint")
        if state.get("batch_size", 1) != args.batch_size:
            raise ValueError("Batch size changed since checkpoint")
        if state.get("train_batches", 100) != args.train_batches or state.get("data_hash") != args.data_hash:
            raise ValueError("Training or validation tokens changed since checkpoint")
        first = state["step"]
        workers.restore(state, opt)
        del state
    if first >= args.steps:
        raise ValueError("--steps must exceed resumed step")
    if workers.rank == 0:
        print("initial_ppl", evaluate(model.eval(), val), flush=True)
    wrapped.train()
    captured = None
    start = time.perf_counter()
    with attempt_metrics(workers, args.output, first) as log:
        for i in range(first, args.steps):
            if i == first+10:
                start = time.perf_counter()
            start_idx = workers.indices(i, len(train), args.batch_size)[0]
            x = train[start_idx:start_idx+args.batch_size]
            if len(x) < args.batch_size:
                x = torch.cat((x, train[:args.batch_size-len(x)]))
            if args.cuda_graph and i == first + 3:
                captured = CapturedBackward(model, x)
            if captured is None:
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=adapter):
                    if teacher is None:
                        loss = wrapped(x, labels=x, use_cache=False).loss
                    else:
                        stats = {}
                        with torch.no_grad():
                            target = teacher(x, use_cache=False).logits[:, :-1]
                        loss = distillation_loss(wrapped(x, use_cache=False).logits[:, :-1],
                                                 target, x[:, 1:], args.kd_temperature,
                                                 args.kd_weight, metrics=stats)
                        del target
                loss.backward()
            else:
                # Replay overwrites the static .grad buffers captured from None.
                loss = captured(x)
            loss = workers.mean(loss)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if not math.isfinite(loss.item()):
                raise FloatingPointError(i)
            step = i+1
            row = dict(step=step, loss=loss.item(), norm=norm.item())
            if teacher is not None:
                row.update({k: workers.mean(v).item() for k, v in stats.items()})
                rate = guarded_kd_rate(row, averages, args.kd_lr, args.kd_warmup,
                                       same_source=args.kd_teacher == args.model)
                for group in opt.param_groups:
                    group["lr"] = rate
                row["lr"] = rate
                for key in ("loss", "norm"):
                    averages[key] = .95 * averages.get(key, row[key]) + .05 * row[key]
            opt.step()
            write_attempt_metric(workers, log, row)
            if workers.rank == 0 and (step % 100 == 0 or step == args.steps):
                tokens = (step-first-(10 if i>=first+10 else 0))*x.numel()*workers.size
                print(row, "tokens/s", tokens/(time.perf_counter()-start), flush=True)
            if not args.benchmark and (step == args.steps or (args.save_every and step % args.save_every == 0)):
                workers.save(args.output, model, tok, opt, step=step, mode=args.mode, model=args.model,
                             data_hash=args.data_hash, train_batches=args.train_batches, batch_size=args.batch_size,
                             training_data_identity=data_identity,
                             **(dict(kd_config=kd_config, kd_averages=averages) if teacher is not None else {}))
    if workers.rank == 0:
        peak = torch.cuda.max_memory_allocated()/2**20 if args.device == "cuda" else None
        print("final_ppl", evaluate(model.eval(), val), "peak_MiB", peak)


if __name__ == "__main__":
    main()

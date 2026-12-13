"""
Reinforcement learning on GSM8K via "GRPO".

I put GRPO in quotes because we actually end up with something a lot
simpler and more similar to just REINFORCE:

1) Delete trust region, so there is no KL regularization to a reference model
2) We are on policy, so there's no need for PPO ratio+clip.
3) We use DAPO style normalization that is token-level, not sequence-level.
4) Instead of z-score normalization (r - mu)/sigma, only use (r - mu) as the advantage.

1 GPU:
python -m scripts.chat_rl

8 GPUs:
torchrun --standalone --nproc_per_node=8 -m scripts.chat_rl -- --run=default
"""

import argparse
from dataclasses import asdict
import os
import itertools
from pathlib import Path
import wandb
import torch
import torch.distributed as dist
from nanochat.common import compute_init, compute_cleanup, print0, get_base_dir, DummyWandb, autodetect_device_type, COMPUTE_DTYPE
from nanochat.checkpoint_manager import save_checkpoint, load_model, tokenizer_sha256
from nanochat.engine import Engine
from nanochat.run_identity import RunRecorder, fingerprint_manifested_parquet, local_device_topology
from nanochat.offline import offline_enabled, preflight_offline
from nanochat.context_policy import resolve_context_policy
from nanochat.flash_attention import ATTENTION_BACKENDS, BACKEND_ENV, add_attention_backend_argument
from nanochat.training_config import validate_distributed_launch
from scripts.chat_rl_config import validate_sampling_config, validate_runtime_config
from tasks.gsm8k import GSM8K

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Reinforcement learning on GSM8K")
add_attention_backend_argument(parser)
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# Model loading
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
# Training horizon
parser.add_argument("--num-epochs", type=int, default=1, help="number of epochs over GSM8K")
# Batch sizes / sampling
parser.add_argument("--device-batch-size", type=int, default=8, help="max batch size per forward pass")
parser.add_argument("--examples-per-step", type=int, default=16, help="total examples per optimization step across all ranks")
parser.add_argument("--num-samples", type=int, default=16, help="number of samples per example/question")
# Generation
parser.add_argument("--max-new-tokens", type=int, default=256, help="max tokens to generate per sample")
parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature")
parser.add_argument("--top-k", type=int, default=0, help="top-k sampling (RL training requires 0)")
# Optimization
parser.add_argument("--embedding-lr", type=float, default=0.2, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.004, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--weight-decay", type=float, default=0.0, help="weight decay for embedding/unembedding parameters (Adam)")
parser.add_argument("--init-lr-frac", type=float, default=0.05, help="initial LR as fraction of base LR")
# Evaluation / checkpointing
parser.add_argument("--eval-every", type=int, default=60, help="evaluate pass@k every N steps")
parser.add_argument("--eval-examples", type=int, default=400, help="number of examples for pass@k evaluation")
parser.add_argument("--save-every", type=int, default=60, help="save checkpoint every N steps")
args = parser.parse_args()
try:
    num_sampling_steps = validate_sampling_config(args.num_samples, args.device_batch_size)
except ValueError as error:
    parser.error(str(error))
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

# Init compute/precision
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
if device_type not in ("cuda", "cpu", "mps"):
    parser.error("--device-type must be cuda, cpu, or mps")
try:
    world_size = validate_distributed_launch(os.environ, device_type)
    validate_runtime_config(args, world_size)
except ValueError as error:
    parser.error(str(error))
requested_backend = args.attention_backend or os.environ.get(BACKEND_ENV, "auto")
if requested_backend not in ATTENTION_BACKENDS:
    parser.error(f"attention backend must be one of {', '.join(ATTENTION_BACKENDS)}")
if requested_backend not in ("auto", "sdpa") and device_type != "cuda":
    parser.error(f"attention backend {requested_backend} requires CUDA")
if requested_backend in ("fa2", "fa2-torch", "fa3") and COMPUTE_DTYPE not in (torch.bfloat16, torch.float16):
    parser.error(f"attention backend {requested_backend} requires BF16 or FP16 compute dtype")
if requested_backend == "fa3" and COMPUTE_DTYPE != torch.bfloat16:
    parser.error("attention backend fa3 requires BF16 compute dtype")
if offline_enabled():
    offline_base = Path(get_base_dir())
    offline_model_paths = []
    if args.model_tag is not None and args.model_step is not None:
        source_dir = offline_base / "chatsft_checkpoints" / args.model_tag
        label = f"{args.model_step:06d}"
        offline_model_paths = [source_dir / f"meta_{label}.json",
                               source_dir / f"model_{label}.pt"]
    missing = preflight_offline(
        model_paths=offline_model_paths,
        task_caches=(("openai/gsm8k", "main", "train"),
                     ("openai/gsm8k", "main", "test")),
        attention_backend=requested_backend, base_dir=offline_base,
    )
    if missing:
        parser.error("Offline resources are missing:\n" + "\n".join(missing))
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-rl", name=args.run, config=user_config)

# Init model and tokenizer
model, tokenizer, meta = load_model(
    "sft", device, phase="eval", model_tag=args.model_tag, step=args.model_step,
    attention_backend=args.attention_backend,
)
model.context_policy = resolve_context_policy(model.config)
engine = Engine(model, tokenizer) # for sampling rollouts

# -----------------------------------------------------------------------------
# Rollout / sampling generator loop that yields batches of examples for training

train_task = GSM8K(subset="main", split="train")
val_task = GSM8K(subset="main", split="test")
num_steps = (len(train_task) // args.examples_per_step) * args.num_epochs
if num_steps <= 0:
    parser.error("RL schedule has zero updates; reduce --examples-per-step or increase --num-epochs")
print0(f"Calculated number of steps: {num_steps}")

@torch.no_grad()
def get_batch():
    assistant_end = tokenizer.encode_special("<|assistant_end|>") # ok to use this token, it's only for padding and isn't used in the loss.
    rank_indices = range(ddp_rank, len(train_task), ddp_world_size) # each rank is responsible for different examples in the training data
    for example_idx in itertools.cycle(rank_indices):

        # First get the full conversation of both user and assistant messages
        conversation = train_task[example_idx]

        # Tokenize the conversation, deleting the last Assistant message and priming the Assistant for a completion instead
        # (i.e. keep the <|assistant_start|>, but delete everything after it)
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)

        # Generate num_samples samples using batched generation, use loop to avoid OOMs
        model.eval() # ensure the model is in eval mode
        generated_token_sequences = []
        masks = []
        for sampling_step in range(num_sampling_steps):
            seed = hash((step, example_idx, sampling_step)) & 0x7FFFFFFF # positive half of int32
            generated_token_sequences_batch, masks_batch = engine.generate_batch(
                tokens,
                num_samples=args.device_batch_size,
                max_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=seed, # must make sure to change the seed for each sampling step
            )
            generated_token_sequences.extend(generated_token_sequences_batch)
            masks.extend(masks_batch)

        # Calculate the rewards for each sample
        rewards = []
        for sample_tokens in generated_token_sequences:
            # Get just the generated tokens (after the prompt)
            generated_tokens = sample_tokens[prefix_length:]
            # Decode the generated response
            generated_text = tokenizer.decode(generated_tokens)
            # Calculate the reward
            reward = train_task.reward(conversation, generated_text)
            rewards.append(reward)

        # Pad the sequences so that their lengths (in time) match
        max_length = max(len(seq) for seq in generated_token_sequences)
        padded_generated_token_sequences = [seq + [assistant_end] * (max_length - len(seq)) for seq in generated_token_sequences]
        padded_masks = [mask + [0] * (max_length - len(mask)) for mask in masks]
        # Stack up the sequences and masks into PyTorch tensors
        ids = torch.tensor(padded_generated_token_sequences, dtype=torch.long, device=device)
        mask_ids = torch.tensor(padded_masks, dtype=torch.long, device=device)
        # Generate autoregressive inputs and targets to the Transformer
        inputs = ids[:, :-1]
        targets = ids[:, 1:].clone() # clone to avoid in-place modification:
        targets[mask_ids[:, 1:] == 0] = -1 # <-- inplace modification right here. -1 is the ignore index
        # NOTE also that the Engine returns mask=0 for BOTH the prompt tokens AND the tool use tokens.
        # So we will (correctly) end up not training on the prompt tokens, or the tool use forced tokens.
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        # Calculate the advantages by simply subtracting the mean (instead of z-score (x-mu)/sigma)
        mu = rewards.mean()
        advantages = rewards - mu
        # yield inputs/targets as (B, T) of ids and rewards as (B,) of floats
        yield generated_token_sequences, inputs, targets, rewards, advantages

# -----------------------------------------------------------------------------
# Simple evaluation loop for GSM8K pass@k
def run_gsm8k_eval(task, tokenizer, engine,
    max_examples=None,
    num_samples=1,
    max_completion_tokens=256,
    temperature=0.0,
    top_k=50
):
    """
    Evaluates GSM8K task and returns a list of records of evaluation outcomes.
    In a distributed setting, all ranks cooperate but this function will NOT
    do the reduction across ranks. This is the responsibility of the caller.
    Because the evaluation can take a while, this function will yield records one by one.
    """
    max_examples = min(max_examples, len(task)) if max_examples is not None else len(task)
    for idx in range(ddp_rank, max_examples, ddp_world_size):
        conversation = task[idx]
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)
        # Generate k samples using batched generation inside the Engine
        assert num_samples <= args.device_batch_size # usually this is true. we can add a loop if not...
        generated_token_sequences, masks = engine.generate_batch(
            tokens,
            num_samples=num_samples,
            max_tokens=max_completion_tokens,
            temperature=temperature,
            top_k=top_k
        )
        # Check each sample for correctness
        outcomes = []
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = tokenizer.decode(generated_tokens)
            is_correct = task.evaluate(conversation, generated_text)
            outcomes.append({
                "is_correct": is_correct
            })
        # A bit bloated because I wanted to do more complex logging at one point.
        record = {
            "idx": idx,
            "outcomes": outcomes,
        }
        yield record

# -----------------------------------------------------------------------------
# Training loop

# Init the optimizer
optimizer = model.setup_optimizer(
    unembedding_lr=args.unembedding_lr,
    embedding_lr=args.embedding_lr,
    matrix_lr=args.matrix_lr,
    weight_decay=args.weight_decay,
)

# Set the initial learning rate as a fraction of the base learning rate
for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]

# Learning rate scheduler: simple rampdown to zero over num_steps
def get_lr_multiplier(it):
    lrm = 1.0 - it / num_steps
    return lrm

# Calculate the number of examples each rank handles to achieve the desired examples_per_step
print0(f"Total sequences per step: {args.examples_per_step * args.num_samples}") # total batch size in sequences/step
examples_per_rank = args.examples_per_step // ddp_world_size # per GPU
print0(f"Calculated examples per rank: {examples_per_rank}")


def cached_gsm8k_fingerprint(split):
    cache_dir = Path(get_base_dir()) / "task_data" / "openai--gsm8k" / "main" / split
    return fingerprint_manifested_parquet(cache_dir / "manifest.json")


local_topology = local_device_topology(ddp_rank, ddp_local_rank, device)
topology = [None] * ddp_world_size
if ddp:
    dist.all_gather_object(topology, local_topology)
else:
    topology[0] = local_topology
output_dirname = args.model_tag if args.model_tag else f"d{model.config.n_layer}"
checkpoint_dir = os.path.join(get_base_dir(), "chatrl_checkpoints", output_dirname)
run_recorder = None
run_identity_status = [None]
if master_process:
    try:
        run_recorder = RunRecorder(
            checkpoint_dir, "rl", source_root=Path(__file__).resolve().parents[1],
            effective_config={
                "device_type": device_type, "world_size": ddp_world_size,
                "device_batch_size": args.device_batch_size,
                "max_seq_len": model.config.sequence_len,
                "compute_dtype": str(model.cos.dtype),
                "attention_backend": model.attention_backend,
                "num_iterations": num_steps, "train_context_len": model.config.sequence_len,
                "model_tag": output_dirname,
            },
            data_fingerprints={"gsm8k_train": cached_gsm8k_fingerprint("train"),
                               "gsm8k_test": cached_gsm8k_fingerprint("test")},
            tokenizer_sha256=tokenizer_sha256(tokenizer),
            source_checkpoint={"step": meta["step"], "checkpoint_id": meta.get("checkpoint_id")},
            topology=topology,
        )
        run_identity_status[0] = ({"run_id": run_recorder.run_id,
                                   "attempt_id": run_recorder.attempt_id}, None)
    except Exception as error:
        run_identity_status[0] = (None, f"{type(error).__name__}: {error}")
if ddp:
    dist.broadcast_object_list(run_identity_status, src=0)
run_identity, run_identity_error = run_identity_status[0]
if run_identity_error:
    raise RuntimeError(f"Cannot initialize RL run record: {run_identity_error}")


def log_run_event(event, *, step, **fields):
    error_status = [None]
    if master_process:
        try:
            run_recorder.log(event, step=step, **fields)
        except Exception as error:
            error_status[0] = f"{type(error).__name__}: {error}"
    if ddp:
        dist.broadcast_object_list(error_status, src=0)
    if error_status[0]:
        raise RuntimeError(f"RL run record write failed: {error_status[0]}")

# Kick off the training loop
batch_iterator = get_batch()
for step in range(num_steps):

    # Evaluate the model once in a while and log to wandb
    if step % args.eval_every == 0:
        model.eval()
        passk = torch.zeros(args.device_batch_size, device=device) # pass@k for k=1..device_batch_size
        records_iter = run_gsm8k_eval(val_task, tokenizer, engine, num_samples=args.device_batch_size, max_examples=args.eval_examples, temperature=1.0)
        records = list(records_iter) # collect all records
        for k in range(1, args.device_batch_size + 1):
            passk[k - 1] = sum(any(o["is_correct"] for o in r["outcomes"][:k]) for r in records)
        num_records = torch.tensor(len(records), dtype=torch.long, device=device)
        if ddp:
            dist.all_reduce(num_records, op=dist.ReduceOp.SUM)
            dist.all_reduce(passk, op=dist.ReduceOp.SUM)
        passk = passk / num_records.item() # normalize by the total number of records
        print_passk = [f"Pass@{k}: {passk[k - 1].item():.4f}" for k in range(1, args.device_batch_size + 1)]
        print0(f"Step {step} | {', '.join(print_passk)}")
        log_passk = {f"pass@{k}": passk[k - 1].item() for k in range(1, args.device_batch_size + 1)}
        wandb_run.log({
            "step": step,
            **log_passk,
        })
        log_run_event("evaluation", step=step, pass_k=log_passk,
                      evaluated_examples=int(num_records.item()))

    # Forward/Backward on rollouts over multiple examples in the dataset
    rewards_list = []
    sequence_lengths = []
    valid_targets_local = torch.zeros((), dtype=torch.int64, device=device)
    for example_step in range(examples_per_rank):
        # Get one batch corresponding to one example in the training dataset
        sequences_all, inputs_all, targets_all, rewards_all, advantages_all = next(batch_iterator)
        # Evaluate the loss and gradients
        model.train() # ensure the model is in train mode
        # We need one more loop because we can never exceed the device_batch_size
        assert inputs_all.size(0) % args.device_batch_size == 0
        num_passes = inputs_all.size(0) // args.device_batch_size
        for pass_idx in range(num_passes):
            # Pluck out the batch for this pass
            b0, b1 = pass_idx * args.device_batch_size, (pass_idx + 1) * args.device_batch_size
            inputs = inputs_all[b0:b1]
            targets = targets_all[b0:b1]
            rewards = rewards_all[b0:b1]
            advantages = advantages_all[b0:b1]
            # Calculate log probabilities. Note that the loss calculates NLL = -logp, so we negate
            logp = -model(inputs, targets, loss_reduction='none').view_as(inputs) # (B, T)
            # Calculate the PG objective. Note that ignore_index=-1 ensures that invalid tokens have loss 0.
            pg_obj = (logp * advantages.unsqueeze(-1)).sum()
            # normalize by the number of valid tokens, number of passes, and examples_per_rank
            raw_num_valid = (targets >= 0).sum()
            valid_targets_local += raw_num_valid
            num_valid = raw_num_valid.clamp(min=1)
            pg_obj = pg_obj / (num_valid * num_passes * examples_per_rank)
            # Note, there is no need to add PPO ratio+clip because we are on policy
            # Finally, formulate the loss that we want to minimize (instead of objective we wish to maximize)
            loss = -pg_obj
            loss.backward()
            print0(f"Step {step}/{num_steps} | Example step {example_step} | Pass {pass_idx} | loss: {loss.item():.6f} | Average reward: {rewards.mean().item()}")
        # For logging
        rewards_list.append(rewards_all.mean().item())
        sequence_lengths.extend(len(seq) for seq in sequences_all)

    # A bunch of logging for how the rollouts went this step
    mean_reward = sum(rewards_list) / len(rewards_list)
    mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)
    if ddp:
        dist.all_reduce(valid_targets_local, op=dist.ReduceOp.SUM)
    if ddp: # aggregate across ranks
        mean_reward_tensor = torch.tensor(mean_reward, dtype=torch.float, device=device)
        mean_sequence_length_tensor = torch.tensor(mean_sequence_length, dtype=torch.float, device=device)
        dist.all_reduce(mean_reward_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(mean_sequence_length_tensor, op=dist.ReduceOp.AVG)
        mean_reward = mean_reward_tensor.item()
        mean_sequence_length = mean_sequence_length_tensor.item()
    print0(f"Step {step}/{num_steps} | Average reward: {mean_reward} | Average sequence length: {mean_sequence_length:.2f}")
    wandb_run.log({
        "step": step,
        "reward": mean_reward,
        "sequence_length": mean_sequence_length,
    })

    # Update the model parameters
    lrm = get_lr_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
    optimizer.step()
    model.zero_grad(set_to_none=True)
    log_run_event("update", step=step + 1, valid_targets=int(valid_targets_local.item()),
                  reward=mean_reward, mean_sequence_length=mean_sequence_length)
    wandb_run.log({
        "step": step,
        "lrm": lrm,
    })

    # Master process saves the model once in a while. Skip first step. Save last step.
    if (step > 0 and step % args.save_every == 0) or step == num_steps - 1:
        save_error = [None]
        if master_process:
            try:
                save_checkpoint(
                    checkpoint_dir,
                    step,
                    model.state_dict(),
                    None, # model-only RL checkpoint
                    {
                        "model_config": asdict(model.config),
                        "model_init_seed": meta.get("model_init_seed"),
                        "source_checkpoint_id": meta.get("checkpoint_id"),
                        "run_identity": run_identity,
                        "user_config": user_config,
                        "context_policy": {
                            "train_context_len": model.config.sequence_len,
                            "validated_context_len": None,
                        },
                    },
                    tokenizer=tokenizer,
                    tokenizer_verified=meta["tokenizer_verified"],
                )
                print(f"✅ Saved model checkpoint to {checkpoint_dir}")
            except Exception as error:
                save_error[0] = f"{type(error).__name__}: {error}"
        if ddp:
            dist.broadcast_object_list(save_error, src=0)
        if save_error[0]:
            raise RuntimeError(f"RL checkpoint save failed: {save_error[0]}")
        log_run_event("checkpoint", step=step, checkpoint_dir=checkpoint_dir)

log_run_event("finished", step=num_steps, status="complete")
if run_recorder is not None:
    run_recorder.close()
wandb_run.finish() # wandb run finish
compute_cleanup()

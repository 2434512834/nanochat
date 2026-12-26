# nanochat

[文档导航](docs/README.md) · [实验报告](实验报告/README.md) · [研究目录](research/README.md)

![nanochat logo](dev/nanochat.png)
![scaling laws](dev/scaling_laws_jan26.png)

nanochat is the simplest experimental harness for training LLMs. It is designed to run on a single GPU node, the code is minimal/hackable, and it covers all major LLM stages including tokenization, pretraining, finetuning, evaluation, and inference. For example, you can train your own GPT-2 capability LLM (which cost ~$43,000 to train in 2019) for only $48 (~2 hours of 8XH100 GPU node) and then talk to it over a simple CLI. On a spot instance, the total cost can be closer to ~$15. More generally, nanochat is configured out of the box to train an entire miniseries of compute-optimal models by setting one single complexity dial: `--depth`, the number of layers in the GPT transformer model (GPT-2 capability happens to be approximately depth 26). All other hyperparameters (the width of the transformer, number of heads, learning rate adjustments, training horizons, weight decays, ...) are calculated automatically in an optimal way.

For questions about the repo, I recommend either using [DeepWiki](https://deepwiki.com/karpathy/nanochat) from Devin/Cognition to ask questions about the repo, or use the [Discussions tab](https://github.com/karpathy/nanochat/discussions), or come by the [#nanochat](https://discord.com/channels/1020383067459821711/1427295580895314031) channel on Discord.

## Time-to-GPT-2 Leaderboard

Presently, the main focus of development is on tuning the pretraining stage, which takes the most amount of compute. Inspired by the modded-nanogpt repo and to incentivise progress and community collaboration, nanochat maintains a leaderboard for a "GPT-2 speedrun", which is the wall-clock time required to train a nanochat model to GPT-2 grade capability, as measured by the DCLM CORE score. The [runs/H100_speedrun.sh](runs/H100_speedrun.sh) script always reflects the reference way to train GPT-2 grade model and talk to it. The current leaderboard looks as follows:

| # | time | val_bpb | CORE | Description | Date | Commit | Contributors |
|---|-------------|---------|------|-------------|------|--------|--------------|
| 0 | 168 hours | - | 0.2565 | Original OpenAI GPT-2 checkpoint | 2019 | - | OpenAI |
| 1 | 3.04 | 0.74833 | 0.2585 | d24 baseline, slightly overtrained | Jan 29 2026 | 348fbb3 | @karpathy |
| 2 | 2.91 | 0.74504 | 0.2578 | d26 slightly undertrained **+fp8** | Feb 2 2026 | a67eba3 | @karpathy |
| 3 | 2.76 | 0.74645 | 0.2602 | bump total batch size to 1M tokens | Feb 5 2026 | 2c062aa | @karpathy |
| 4 | 2.02 | 0.71854 | 0.2571 | change dataset to NVIDIA ClimbMix | Mar 4 2026 | 324e69c | @ddudek @karpathy |
| 5 | 1.80 | 0.71808 | 0.2690 | autoresearch [round 1](https://x.com/karpathy/status/2031135152349524125) | Mar 9 2026 | 6ed7d1d | @karpathy |
| 6 | 1.65 | 0.71800 | 0.2626 | autoresearch round 2 | Mar 14 2026 | a825e63 | @karpathy |

The primary metric we care about is "time to GPT-2" - the wall clock time needed to outperform the GPT-2 (1.6B) CORE metric on an 8XH100 GPU node. The GPT-2 CORE score is 0.256525. In 2019, the training of GPT-2 cost approximately $43,000 so it is incredible that due to many advances over 7 years across the stack, we can now do so much faster and for well below $100 (e.g. at the current ~$3/GPU/hr, an 8XH100 node is ~$24/hr, so 2 hours is ~$48).

See [dev/LEADERBOARD.md](dev/LEADERBOARD.md) for more docs on how to interpret and contribute to the leaderboard.

## Getting started

### Setup

nanochat uses [uv](https://docs.astral.sh/uv/) for dependency management. To install:

```bash
uv sync --extra gpu    # Use for CUDA (A100/H100/etc.)
uv sync --extra cpu    # (or) Use for CPU-only / MPS
source .venv/bin/activate
```

For development (adds pytest, matplotlib, ipykernel, transformers, etc.):

```bash
uv sync --extra gpu --group dev
```

### Reproduce and talk to GPT-2

The most fun you can have is to train your own GPT-2 and talk to it. The entire pipeline to do so is contained in the single file [runs/H100_speedrun.sh](runs/H100_speedrun.sh), which is designed to be run on an 8XH100 GPU node. Boot up a new 8XH100 GPU box from your favorite provider (e.g. I use and like [Lambda](https://lambda.ai/service/gpu-cloud)).

Set `NANOCHAT_DATASET_DIR` to your local pretraining dataset directory before launching a run script. If the dataset has `train/`, `val/`, and `test/` directories, the loader searches each requested split recursively for Parquet files. In the legacy flat layout, the last file in filename order is used for validation and the others are used for training. The example below uses a Windows D drive path as seen from WSL.

```bash
export NANOCHAT_DATASET_DIR="/mnt/d/datasets/pretraining"
bash runs/H100_speedrun.sh
```

You may wish to do so in a screen session as this will take ~1.5 hours to run. Once it's done, you can talk to your model over the CLI. Make sure again that your local uv virtual environment is active (run `source .venv/bin/activate`), and chat:

```bash
python -m scripts.chat_cli
```

Get it to write stories or poems. Ask it to tell you who you are to see a hallucination. Ask it why the sky is blue. Or why it's green. The speedrun is a 4e19 FLOPs capability model so it's a bit like talking to a kindergartener :). An example conversation with a speedrun model:

> **User:** Hello whats up?
>
> **Assistant:** Hello! How can I help you today?
>
> **User:** Why is the sky blue?
>
> **Assistant:** The sky is blue due to an optical illusion called the Rayleigh Scattering of Light, which occurs when sunlight passes through tiny particles in the air. These particles are made up of tiny blue and violet particles that cause the light to bend in a particular way.
>
> **User:** That's cool. Write a poem about it.
>
> **Assistant:** In the twilight's glow, the sky is blue,<br>
> A canvas of shimmering blue, where skies unfold,<br>
> A world of blue, where blue and more blue,<br>
> Are woven together in a tapestry so fine,<br>
> Where every hue seems to sing a story.<br>
> ...

A few more notes:

- The code will run just fine on the Ampere 8XA100 GPU node as well, but a bit slower.
- Fresh training defaults to one global microbatch per update. For BASE and SFT this is `device_batch_size × sequence_length × world_size` tokens. Set `--total-batch-size` to a larger multiple to accumulate gradients. BASE also accepts an explicit `--total-batch-size=-1` for automatic scaling.
- Stage training defaults to `--accumulation-steps=1`. Chat RL defaults to one prompt per rank and one device batch of replies per prompt. With a device batch of one, explicitly request at least two samples for group-relative rewards. Explicit recipe settings and frozen checkpoint schedules still apply.
- Single-GPU pretraining detects supported cards by default. See [GPU profiles](docs/运行与评测/gpu_profiles.md) for `--gpu-model auto`, explicit device checks and per-kernel controls. Set `--device-batch-size` explicitly to override the starting microbatch if the model needs more memory.
- Most of the code is fairly vanilla PyTorch so it should run on anything that supports that - xpu, mps, or etc, but I haven't personally exercised all of these code paths so there might be sharp edges.

## Research

When running the tokenizer, pretraining, or BPB evaluation modules directly, `--dataset-path` overrides `NANOCHAT_DATASET_DIR` for that command. Repeat the flag to use multiple datasets together.

```bash
python -m scripts.tok_train --dataset-path "/mnt/d/datasets/pretraining"
```

### Prepare local datasets

Run these commands from the repository root in WSL. The [example YAML](data/parquet/datasets.example.yaml) preserves the predefined LCCC train, validation, and test splits. The CLI defaults to `/mnt/d/LLM数据集` for relative input paths and `/mnt/d/data/nanochat` for output. Use `--config`, `--dataset-path`, and `--output-dir` to override those settings.

```bash
uv run --no-project --with-requirements data/requirements.txt python -m data.cli inspect
uv run --no-project --with-requirements data/requirements.txt python -m data.cli validate
uv run --no-project --with-requirements data/requirements.txt python -m data.cli convert --workers 3
```

Pass `--dataset-path` to scan a directory recursively without a custom config. A folder containing `train/`, `val/`, and `test/` keeps those splits. The LCCC preset also works when you point directly at `LCCC-base-split`.

```bash
uv run --no-project --with-requirements data/requirements.txt \
    python -m data.cli inspect --dataset-path "/mnt/d/LLM数据集/my-corpus"
```

With a YAML config, `--dataset-path` is the root for relative paths and a dataset entry can use `path: .` to scan that root. Each entry can point to a file or directory. Use `split_files` with paths to files or directories to preserve custom splits, or set `split_ratios` and `seed` to split unassigned records. Directory paths are searched recursively. The input formats are CSV, TSV, JSON, JSONL, NDJSON, TXT, Parquet, XLSX, and XLS. For structured data use `text_field` or `text_columns`. For Excel use `sheet` to select a sheet by name or zero-based index. For TXT use `text_mode: file` to read one record per file.

All source files selected for one dataset must use the same format across its subdirectories and splits. JSONL and NDJSON are equivalent, and separate datasets may use different formats.

The converter writes each dataset under its name with Parquet shards in `train/`, `val/`, and `test/` and a manifest that lists the outputs. A completed dataset directory must be moved before reusing its output name.

```bash
python -m eval.base_eval --eval bpb --split test \
    --dataset-path "/mnt/d/data/nanochat/lccc_base"
```

### Single-GPU RTX 4060 smoke run in WSL

Run `bash runs/4060.sh` from WSL. It converts `/mnt/d/LLM数据集/LCCC-base-split` into `/mnt/d/data/nanochat/lccc_base`, trains and evaluates a tokenizer, trains a two-layer BASE model, fine-tunes it on local LCCC dialogues, and generates a reply. Training and inference use PyTorch's CUDA FlashAttention-2 backend (`fa2-torch`) with BF16 and full attention.

The smoke run defaults to 20 BASE updates and 8 SFT updates. Each invocation without `NANOCHAT_4060_RUN_DIR` creates a unique directory under `dev-ignore/4060/` and writes its log, checkpoints, run manifest, evaluation report, and acceptance record there. To resume that exact run, set `NANOCHAT_4060_RUN_DIR` to its directory. The workflow verifies the converted Parquet, tokenizer, saved settings, and checkpoint identity before continuing from the last valid BASE or SFT step; an unfinished evaluation is retried without restarting training. Changed `BASE_STEPS`, `SFT_STEPS`, data, or tokenizer settings require a new run directory. The bundled Chinese development suite is diagnostic only; its result is not a formal quality acceptance. Set `PUBLIC_EVAL=1` to include the public BASE and chat benchmarks, or `CHAT_PROMPT` to change the final inference prompt.

### Built-in SFT and RL validation

Without a local SFT dataset, `scripts.chat_sft` reserves a fixed, disjoint tail of the shuffled SmolTalk and GSM8K training splits for development validation. MMLU uses its separate `validation` split. The official test splits remain for final evaluation; periodic public-test ChatCORE is disabled by default and requires an explicit `--chatcore-every` value. The split boundaries and source identity are saved with SFT resume state.

`scripts.chat_rl` trains on the remaining GSM8K training rows and validates on the same held-out GSM8K development rows. A fresh RL run requires an SFT v3 checkpoint that proves the matching holdout and source fingerprint. Checkpoints from older built-in SFT/RL split protocols cannot be resumed as if they had used this validation protocol. See the [single-GPU audit](docs/审计/single_gpu_audit_2026-12-14.md) for the migration and verification limits.

### Moving and loading checkpoints

New tokenizer training uses special-token registry v1. Byte IDs occupy `0–255`, the nine special tokens occupy `256–264`, and learned merges start at `265`. To adopt the registry for a new training run, use a fresh `NANOCHAT_BASE_DIR` so historical checkpoints can still find their original tokenizer.

New checkpoints store the tokenizer snapshot in `tokenizers/<sha256>.json` within each model-tag directory. Steps trained with the same tokenizer share the snapshot. The model weights and step metadata both record its SHA-256. Evaluation and inference load that snapshot, so the checkpoint keeps its original token IDs even after the run's default tokenizer changes.

For inference on another machine, copy the model-tag directory with its weights, metadata, and `tokenizers/` subdirectory. Keep it under the same stage directory (`base_checkpoints`, `chatsft_checkpoints`, or `chatrl_checkpoints`) and set `NANOCHAT_BASE_DIR` to the parent of the stage directory. Install the locked dependencies on the destination machine. Both supported tokenizer encoding behavior versions use `tiktoken==0.11.0` from `uv.lock`. Exact BASE resume also uses the optimizer shards for every rank and requires the matching training data and resume settings.

Nanochat requires v2 checkpoints and v2 tokenizer snapshots with the fixed special-token registry. Model weights must match the file manifest, model configuration digest and bundled tokenizer snapshot. Chat checkpoints also require the current chat protocol. Train a new tokenizer and start a fresh run if the original artifacts use an earlier format.

### Training experiments

If you are a researcher and wish to help improve nanochat, two scripts of interest are [runs/scaling_laws.sh](runs/scaling_laws.sh) and [runs/miniseries.sh](runs/miniseries.sh). See [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) for related documentation. For quick experimentation (~5 min pretraining runs) my favorite scale is to train a 12-layer model (GPT-1 sized), e.g. like this:

```
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --dataset-path "/mnt/d/datasets/pretraining" \
    --depth=12 \
    --run="d12" \
    --model-tag="d12" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
```

This uses wandb (run name "d12"), only runs the CORE metric on last step, and it doesn't sample and save intermediate checkpoints. I like to change something in the code, re-run a d12 (or a d16 etc) and see if it helped, in an iteration loop. To see if a run helps, I like to monitor the wandb plots for:

1. `val_bpb` (validation loss in vocab-size-invariant units of bits per byte) as a function of `step`, `total_training_time` and `total_training_flops`.
2. `core_metric` (the DCLM CORE score)
3. Peak CUDA memory, `train/mfu` (Model FLOPS utilization), and `train/steady_tok_per_sec` (steady-state training throughput).

New pretraining runs default to `--attention=gqa-2`. Use `--attention=mha` or `--attention=gqa-4` to compare attention configurations. The GQA options use 2 or 4 KV heads, which must divide the query head count. With the default aspect ratio and head dimension, `--depth=16` gives 8 query heads for all three modes. The miniseries and scaling-law sweeps specify MHA because they include depths with odd query head counts. Set a distinct `--model-tag` for each run. To resume, select the checkpoint with `--model-tag` and `--resume-from-step`. The saved model configuration supplies the attention head counts.

Base pretraining shuffles all training Parquet row groups and the documents within each group independently for every data-reading epoch. `--data-shuffle-seed` defaults to 42 for a new run; a resumed run uses the seed stored in its checkpoint. Validation and test data keep their original order. Each Parquet `text` row must contain a complete document or dialogue if its internal order must be preserved. Checkpoints save each rank's reading cursor and ordered Best Fit buffer so the prefetched batch can be replayed exactly. Resuming requires a checkpoint written with the shuffled dataloader state format. `train/read_epoch` reports the most recently refilled document's epoch; a packed batch may contain documents from multiple epochs.

Pretraining reports model initialization, first-batch preparation, first validation, and the first training step. Resumed runs also report checkpoint loading and optimizer restoration. Use `--profile-compile` to report time spent in PyTorch compilation and CUDA graph capture during the first validation, first training step, and full run.

`train/tok_per_sec` measures individual training steps. `train/steady_tok_per_sec` and `total_training_time` exclude the first 11 training steps after each launch or resume and steps with PyTorch compilation or CUDA graph capture events. Use `--timing-warmup-steps` to adjust the number of excluded warmup steps independently of learning-rate warmup.

See an example [here](https://github.com/karpathy/nanochat/pull/498#issuecomment-3850720044).

The important thing to note is that nanochat is written and configured around one single dial of complexity - the depth of the transformer. This single integer automatically determines all other hyperparameters (the width of the transformer, number of heads, learning rate adjustments, training horizons, weight decays, ...) so that the trained model comes out compute optimal. The idea is that the user doesn't have to think about or set any of this, they are simply asking for a smaller or bigger model using `--depth`, and everything "just works". By sweeping out the depth, you achieve the nanochat miniseries of compute optimal models at various sizes. GPT-2 capability model (which is of most interest at the moment) happens to be somewhere around d24-d26 range with the current code. But any candidate changes to the repo have to be principled enough that they work for all settings of depth.

## Running on CPU / MPS

The script [runs/runcpu.sh](runs/runcpu.sh) shows a very simple example of running on CPU or Apple Silicon. It dramatically shrinks the LLM that is being trained to make things fit into a reasonable time interval of a few ten minutes of training. You will not get strong results in this way.

## Arithmetic experiments

Run `python -m experiments.arithmetic --help` in WSL to list profiles. The first item of each [profile](experiments/arithmetic/profiles.json) names its module. The remaining items set defaults. Command-line arguments follow those defaults.

~~~bash
python -m experiments.arithmetic depth outputs/depth-demo --depth 2 --base-steps 100
python -m experiments.arithmetic small outputs/sample-demo --counts 20 40
python -m experiments.arithmetic sum --help
~~~

## Attention backend

Use `--attention-backend` for the current command. Training reads `NANOCHAT_TRAIN_ATTENTION_BACKEND`. Chat CLI, Engine CLI and infer_bench read `NANOCHAT_INFER_ATTENTION_BACKEND`. An explicit command-line value takes priority. Use the same backend on all distributed training workers.

| Value | Backend selection |
|-------|-------------------|
| `auto` | Select once from device, dtype and head dimension. A failed probe stops the launch. |
| `fa2` | Require FlashAttention 2. |
| `fa2-torch` | Require PyTorch's CUDA FlashAttention implementation; full attention only for multi-token queries. |
| `fa3` | Require FlashAttention 3. |
| `sdpa` | Use PyTorch scaled dot-product attention (SDPA). |

When you require FA2 or FA3, nanochat reports an error if the backend is unavailable or incompatible. In pretraining, `--attention` sets the model's head configuration with `mha`, `gqa-2`, or `gqa-4`. `--attention-backend` selects the implementation at runtime. Existing compatible checkpoints can be used directly after switching backends.

For external FA2 on Linux x86-64 (including WSL), enable both extras on every sync. Source builds need a CUDA toolkit with nvcc and a C++ compiler. The example targets an A800 (SM80) with PyTorch 2.9.1+cu128. Omit `FLASH_ATTN_CUDA_ARCHS=80` for a build targeting other supported GPUs. Lower `MAX_JOBS` on hosts with limited memory.

```bash
FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=80 MAX_JOBS=4 NVCC_THREADS=1 \
  uv sync --locked --extra gpu --extra fa2 --group dev
.venv/bin/python -m scripts.verify_flash --backend fa2 --output fa2-check.json
```

Use a fresh output filename for each probe. The [upstream FA3 release](https://github.com/Dao-AILab/flash-attention#flashattention-3-beta-release) targets Hopper. On A800 the project uses a separate [community FA3 build](https://huggingface.co/kernels-community/flash-attn3) via `kernels`. Verify that build with `--backend fa3` and a separate output file before selecting it. The FA2 extra does not install the FA3 kernel. See the [A800 workload comparison](实验报告/训练性能与显存/flash_validation.md) for differences between continuous training, prefill and decoding.

With a tokenizer prepared and `NANOCHAT_DATASET_DIR` set, the following example uses FA2 for a single-GPU GQA run. SFT loads that base checkpoint, and the chat CLI loads the resulting SFT checkpoint.

```bash
python -m scripts.base_train --attention=gqa-2 --attention-backend=fa2 \
    --depth=8 --device-batch-size=1 --max-seq-len=2048 --model-tag=d8-fa2
python -m scripts.chat_sft --attention-backend=fa2 --model-tag=d8-fa2
python -m scripts.chat_cli --attention-backend=fa2 --model-tag=d8-fa2
```

GPU profiles can select a backend based on the stage, attention variant, document isolation and installed packages. Without a profile or checkpoint override, dense CUDA FP16/BF16 base training defaults to FA2. The generic CUDA `auto` resolver selects FA3 for BF16 with a head dimension divisible by eight and FA2 otherwise. Non-CUDA devices use SDPA. A failed load or probe stops the launch. To use SDPA on CUDA, pass `--attention-backend=sdpa`. Independent-document training can use variable-length FA2 or segmented SDPA for packed batches. Base training saves per-rank reports under `base_checkpoints/<model-tag>/attention_preflight/` and embeds the rank-zero report in the run manifest and checkpoint training policy.

## Precision / dtype

nanochat does not use `torch.amp.autocast`. Instead, precision is managed explicitly through a single global `COMPUTE_DTYPE` (defined in `nanochat/common.py`). By default this is auto-detected based on your hardware:

| Hardware | Default dtype | Why |
|----------|--------------|-----|
| CUDA SM 80+ (A100, H100, ...) | `bfloat16` | Native bf16 tensor cores |
| CUDA SM < 80 (V100, T4, ...) | `float32` | Base and SFT support `--compute-dtype=float16` with GradScaler |
| CPU / MPS | `float32` | Safe default. On recent macOS, MPS also runs `NANOCHAT_DTYPE=bfloat16` fine (~25% less memory, similar speed) |

Base, SFT and RL use `--compute-dtype` or `NANOCHAT_TRAIN_DTYPE`. Resume checks still apply. Standalone generation uses `--inference-dtype` or `NANOCHAT_INFER_DTYPE`.

```bash
NANOCHAT_INFER_DTYPE=float32 python -m scripts.chat_cli -p "hello"
python -m scripts.chat_cli --no-resident-weights  # cast Linear weights on each forward
NANOCHAT_TRAIN_DTYPE=bfloat16 torchrun --nproc_per_node=8 -m scripts.base_train
```

Training keeps Linear weights in FP32 and casts during forward. Standalone CUDA generation can keep Linear weights in BF16 or FP16. Embedding storage follows the model's precision policy.

#### Independent generation budgets

| Command | Prompt plus output cap | Output budget | Sampling options |
| --- | --- | --- | --- |
| base_train previews | `--sample-context-len` | `--sample-max-new-tokens` (16) | `--sample-{temperature,top-k,seed,tools}` |
| chat_sft ChatCORE | `--chatcore-context-len` | `--chatcore-max-new-tokens` (512) | `--chatcore-{temperature,top-k,seed,tools}` |
| chat_rl rollouts | `--rollout-context-len` | `--rollout-max-new-tokens` (256, alias `--max-new-tokens`) | `--temperature`, `--top-k`, `--sampling-base-seed`, `--tools` |
| chat_rl validation | `--eval-context-len` | `--eval-max-new-tokens` (256) | `--eval-{temperature,top-k,seed,tools}` |
| chat_cli | `--inference-context-len` | `--max-new-tokens` (256) | CLI flags or generation JSON |

Training generation defaults to the checkpoint model sequence length. These caps never extend model capacity or change training row length. Only Base previews shorten or skip an over-budget completion. ChatCORE and RL reject over-budget examples. For new RL jobs, set the validation budget and tools explicitly if you previously used a custom rollout budget or calculator for both. Old RL checkpoints restore their original validation behavior.

The inference cap can only lower the checkpoint runtime limit. Interactive chat reserves one extra token for the end marker. Inference flags and generation JSON are local to the standalone command.

Note: `float16` training automatically enables a `GradScaler` in `base_train.py` to prevent gradient underflow. SFT supports this too but RL currently does not. Inference in fp16 works fine everywhere.

## Guides

I've published a number of guides that might contain helpful information, most recent to least recent:

- [Feb 1 2026: Beating GPT-2 for <<$100: the nanochat journey](https://github.com/karpathy/nanochat/discussions/481)
- [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) documents the first nanochat miniseries of models.
- To add new abilities to nanochat, see [Guide: counting r in strawberry (and how to add abilities generally)](https://github.com/karpathy/nanochat/discussions/164).
- [Oct 13 2025: original nanochat post](https://github.com/karpathy/nanochat/discussions/1) introducing nanochat, though now it contains some deprecated information and the model is a lot older (with worse results) than current master.

## File structure

```
.
├── LICENSE
├── README.md
├── dev
│   ├── nanochat.png
│   └── repackage_data_reference.py # Pretraining data shard generation
├── nanochat
│   ├── __init__.py                 # empty
│   ├── checkpoint_manager.py       # Save/Load model checkpoints
│   ├── common.py                   # Misc small utilities, quality of life
│   ├── core_eval.py                # Evaluates base model CORE score (DCLM paper)
│   ├── dataloader.py               # Tokenizing Distributed Data Loader
│   ├── dataset.py                  # Read local pretraining data
│   ├── engine.py                   # Efficient model inference with KV Cache
│   ├── execution.py                # Allows the LLM to execute Python code as tool
│   ├── gpt.py                      # The GPT nn.Module Transformer
│   ├── loss_eval.py                # Evaluate bits per byte (instead of loss)
│   ├── optim.py                    # AdamW + Muon optimizer, 1GPU and distributed
│   └── tokenizer.py                # BPE Tokenizer wrapper in style of GPT-4
├── pyproject.toml
├── runs
│   ├── miniseries.sh               # Miniseries training script
│   ├── runcpu.sh                   # Small example of how to run on CPU/MPS
│   ├── scaling_laws.sh             # Scaling laws experiments
│   └── H100_speedrun.sh                 # Train the ~$100 nanochat d20
├── scripts
│   ├── base_eval.py                # Base model: CORE score, bits per byte, samples
│   ├── base_train.py               # Base model: train
│   ├── chat_cli.py                 # Chat model: talk to over CLI
│   ├── chat_eval.py                # Chat model: eval tasks
│   ├── chat_rl.py                  # Chat model: reinforcement learning
│   ├── chat_sft.py                 # Chat model: train SFT
│   ├── infer_bench.py              # Inference: latency/throughput/VRAM bench
│   ├── tok_eval.py                 # Tokenizer: evaluate compression rate
│   └── tok_train.py                # Tokenizer: train it
├── tasks
│   ├── arc.py                      # Multiple choice science questions
│   ├── common.py                   # TaskMixture | TaskSequence
│   ├── gsm8k.py                    # 8K Grade School Math questions
│   ├── humaneval.py                # Misnomer; Simple Python coding task
│   ├── mmlu.py                     # Multiple choice questions, broad topics
│   └── smoltalk.py                 # Conglomerate dataset of SmolTalk from HF
├── tests
│   ├── test_attention_fallback.py  # Attention backend selection and correctness
│   ├── test_engine.py              # Inference engine, KV cache
│   ├── test_execution.py           # Sandboxed code execution
│   ├── test_optim.py               # MuonAdamW optimizer (needs GPU)
│   ├── test_tasks.py               # Task slicing, mixtures, HubDataset
│   └── test_tokenizer.py           # BPE round-trips, chat rendering
└── uv.lock
```

## Data and training optimization

See [implementation and acceptance guide](docs/变更记录/optimization_implementation.md) for document-boundary training, data integrity, SFT resume, effective-token accounting, and WSL test commands.

The current Excel optimization review is recorded in the [81-row audit and per-item plan](docs/审计/optimization_audit_2026-12-13.md) and [implementation status](docs/变更记录/optimization_implementation_2026-12-13.md). The [4060 campaign guide](docs/运行与评测/campaign.md) describes the local workflow and its acceptance records.

## Contributing

The goal of nanochat is to improve the state of the art in micro models that are accessible to work with end to end on budgets of < $1000 dollars. Accessibility is about overall cost but also about cognitive complexity - nanochat is not an exhaustively configurable LLM "framework"; there are no giant configuration objects, model factories, or if-then-else monsters in the code base. It is a single, cohesive, minimal, readable, hackable, maximally-forkable "strong baseline" codebase designed to run start to end and produce a ChatGPT model you can talk to. Currently, the most interesting part personally is speeding up the latency to GPT-2 (i.e. getting a CORE score above 0.256525). Currently this takes ~1.5 hours (down from 3h), but by improving the pretraining stage we can improve this further.

Current AI policy: disclosure. When submitting a PR, please declare any parts that had substantial LLM contribution and that you have not written or that you do not fully understand.

## Acknowledgements

- The name (nanochat) derives from my earlier project [nanoGPT](https://github.com/karpathy/nanoGPT), which only covered pretraining.
- nanochat is also inspired by [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt), which gamified the nanoGPT repo with clear metrics and a leaderboard, and borrows a lot of its ideas and some implementation for pretraining.
- Thank you to [HuggingFace](https://huggingface.co/) for fineweb and smoltalk.
- Thank you [Lambda](https://lambda.ai/service/gpu-cloud) for the compute used in developing this project.
- Thank you to chief LLM whisperer 🧙‍♂️ Alec Radford for advice/guidance.
- Thank you to the repo czar Sofie [@svlandeg](https://github.com/svlandeg) for help with managing issues, pull requests and discussions of nanochat.

## Cite

If you find nanochat helpful in your research cite simply as:

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that \$100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## License

MIT

# Offline runs and disk preflight

Set `NANOCHAT_OFFLINE=1` before starting a WSL training or evaluation process. This
also enables offline behavior in Hugging Face libraries and W&B. A missing
resource raises an error instead of starting a download.

Prepare the resources used by the selected command on the target machine:

- Base data: local Parquet shards passed through `--dataset-path` (or
  `NANOCHAT_DATASET_DIR`).
- Tokenizer: `NANOCHAT_BASE_DIR/tokenizer/tokenizer.json`, unless the selected
  checkpoint carries a tokenizer snapshot. BPB evaluation without a supplied
  tokenizer also needs `token_bytes.pt`.
- Model: the selected local checkpoint and its tokenizer binding.
- CORE evaluation: `NANOCHAT_BASE_DIR/eval_bundle/` containing `core.yaml`,
  `eval_meta_data.csv`, and `eval_data/`, or a cached `eval_bundle.zip` that can
  be extracted without network access.
- SFT/RL task data: each task's `task_data/<repo>--<name>/<subset>/<split>/`
  cache with a manifest and all listed Parquet shards.
- FA3: a compatible predownloaded kernel in the cache used by the installed
  `kernels` package. The exact kernel build depends on PyTorch, CUDA, and device.
- `tok_eval.py` with a pretrained tiktoken encoding: the encoding's tiktoken
  files must already be in `TIKTOKEN_CACHE_DIR` (or tiktoken's default cache).

The output filesystem is checked before downloads, Parquet conversion, Token
cache construction, and Checkpoint saves. These estimates include staging but
cannot predict every concurrent write; actual disk-full errors still abort the
current unpublished artifact. The code does not delete an older valid
Checkpoint to free space.

Entrypoints can aggregate missing dependencies before model allocation:

```python
from nanochat.offline import preflight_offline

missing = preflight_offline(
    dataset_paths=["/mnt/d/data/nanochat"],
    tokenizer_dir="/home/user/.cache/nanochat/tokenizer",
    task_caches=[("openai/gsm8k", "main", "train")],
    core_eval=True,
    attention_backend="fa3",
    device_capability=(9, 0),
)
if missing:
    raise FileNotFoundError("Offline resources are missing:\n" + "\n".join(missing))
```

The function returns an empty list during online runs, preserving their
existing on-demand download behavior. Callers choose only the resources their
run will use; an `auto` Attention backend may use SDPA and does not require an
external kernel in the preflight.

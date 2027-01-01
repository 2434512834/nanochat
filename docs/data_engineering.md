# Million-token document acceptance

For the separate real-data LCCC Dense BASE acceptance, see
[LCCC BASE acceptance](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/lccc_base_acceptance.md). That run used ModelScope
`OmniData/LCCC` revision `f10e2a940db862dd744a4f92faa4c90f58f4c567`,
downloaded only `raw/LCCC-base-split.zip`, retained Train/Validation/Test
boundaries, and removed 31,342 detected cross-split overlaps in derived data.
The original archive and derived Parquet are kept outside Git; source hashes,
row counts, training metrics, and unresolved failures are in its evidence
directory and report.

For the bounded single-card default-training upgrade, the script
`scripts/prepare_modelscope_lccc_acceptance.py` selects only 1,024 admitted
Train rows, 128 Validation rows and 128 Test rows from that existing source.
It reads row batches until each requested count is reached, retains the
accepted source fields and split boundaries, counts tokens with the trained
project tokenizer, and writes source and output SHA256 identities. See
[single-GPU upgrade report](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/training_upgrade_single_gpu.md) and
[selection JSON](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/training_upgrade_subset_actual.json). This small sample is
for pipeline verification and cannot support quality promotion.

The source is ModelScope `common-pile/project_gutenberg_filtered`, pinned to
revision `0085662f59d69c7c54eb6051e9652c9322f84846`. The preparation script
streams the first gzip shard and stops at Project Gutenberg ID 100, *The Complete
Works of William Shakespeare*. It writes one Parquet row in `train/`, preserving
the document boundary, and a manifest with the original ID, URL,
license, revision, text SHA256, Parquet SHA256, tokenizer and token count. The
large Parquet file and model checkpoints belong outside Git. A second,
independent Gutenberg record (ID 10, the King James Bible) supplies the CPT
`val/` split and held-out retrieval background. Its provenance is in
`gutenberg_val_actual.json`.

Set the local Gutenberg directory, for example `data-local/gutenberg`. The observed GPT-2
token count is **1,686,351**, giving 1,686,350 adjacent next-token targets. The
source reports `Public Domain`. The recorded text SHA256 is
`40e61efb7fe4a9c74ef843fd900634e6e06e62e619cd0cca2bfccfbf85b616da`.
The observed Parquet SHA256 is
`1b441a36ee42bd61c3cb34cd58e8cf1dc6aedb2f1d3fbfbfed94daa4fc042e79`.

Reproduce the preparation from the repository root:

```bash
python -m scripts.prepare_gutenberg_long data-local/gutenberg
python -m scripts.prepare_gutenberg_long data-local/gutenberg \
  --document-id 10 --split val --min-tokens 1
```

The engineering probe runs `scripts.base_train` with the formal OBFD loader
and a native 1,024-entry BPE tokenizer fitted to Train. Its report binds the
dataset and tokenizer fingerprints, records actual supervised source offsets,
and compares standard checkpoints after an uninterrupted run and a new process
started from the first committed update.

```bash
data=data-local/gutenberg
work=outputs/long-accept
for length in 8192 32768 131072 524288; do
  python -m scripts.accept_real_long_context \
    --data "$data" --work "$work" --length "$length" --steps 2 --compare-resume
done
python -m scripts.accept_real_long_context \
  --data "$data" --work "$work" --length 1048576 --steps 3 --compare-resume
python -m scripts.bench_data_context \
  128 512 2048 8192 32768 131072 524288 1048576 \
  --checkpoint-dir "$work/1048576/full/base_checkpoints/long-context" --checkpoint-step 3 \
  --background-parquet "$data/train/gutenberg-100.parquet" \
  --held-out-parquet "$data/val/gutenberg-10.parquet" \
  --memorize-work "$work/retrieval-fixed"
for mode in off miss hit resume verify; do
  python -m scripts.accept_real_cpt_cache \
    --data "$data" --tokenizer "$work/tokenizer" \
    --work outputs/cpt-cache-accept --mode "$mode"
done
python -m scripts.bench_bf16_gradient_reference
python -m pytest -q tests/test_prepare_gutenberg_long.py \
  tests/test_bench_data_context.py \
  tests/test_qsa_backends.py::test_historical_binding_and_strict_load
```

The fixed-three memorization stage writes a separate checkpoint and records the
training examples and losses. Retrieval advances from 128 tokens only after
three fixed cases, three held-out cases and at least 90% of 30 additional
independent cases pass. Its metrics are separate from the engineering training
and replay results.

The later single-GPU Run3 acceptance used the existing 16,384-entry LCCC
tokenizer snapshot (`1cc33265e9b2c944cb4ad2e32e868fb6d58c098e71a37e742e2db8a0da86b7d6`).
On Gutenberg ID 100 it produced 4,631,982 consecutive tokens. See
[Run3 acceptance](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/final_acceptance.md) for the recorded results and limitations.

The recorded cloud run used an RTX 3090 and a legacy PyTorch 2.4 image with
compatibility shims for two API calls; project-required PyTorch is 2.9.1.
The native BPE tokenizer produced 2,133,323 tokens, and the one-layer GDN model
had 83,420 parameters. Three 1M updates completed with losses 6.93145,
6.92848, and 6.92551. The peak allocated and reserved CUDA memory were
12,182,031,360 and 15,114,174,464 bytes, respectively. The actual GDN backend
was `chunk_delta`. An uninterrupted three-step control and a save, process exit,
reload, and continuation produced exactly matching model parameters
(`long_checkpoint_comparison_actual.json`). Per-step measurements are in
`long_training_actual.jsonl`. The `parameter_update_l2` field in that run tracks
the first parameter tensor, so it is evidence of a nonzero update, not a norm of
the whole model.

The QSA historical fingerprint failure came from comparing a current schema-2
configuration (default SwiGLU) to a fixed schema-1 digest created with ReLU2
and the historical automatic attention layout. The regression test now
reconstructs that historical configuration explicitly, checks the exact digest,
loads it, and verifies that a changed QSA budget is rejected. The production
fingerprint check remains strict.

The trained engineering model scored 0/3 on the fixed key-value probes and
0/3 on independent held-out probes at every tested length from 128 to
1,048,576 tokens, with the real Shakespeare document as background. Full
predictions are in `long_retrieval_actual.jsonl`. Because it fails at 128
tokens, this result establishes missing short-context retrieval ability, not
long-distance decay. It does not satisfy the retrieval acceptance threshold.

The BF16 LM-head backward diagnostic in `bf16_gradient_reference_actual.json`
compares against FP32 matrix products for quantized inputs and original FP32
inputs. For quantized inputs, the weight gradient matches FP32 exactly; the
activation gradient has relative L2 error 0.00166 and cosine 0.9999986 after
BF16 output rounding. Relative error against original FP32 inputs is larger
because input quantization contributes. Pointwise maximum relative errors near
zero are unstable, so the report includes relative L2 and cosine. This is a
numerical diagnosis on the legacy cloud runtime, not a full BF16 equivalence
pass across kernels.

The existing CPT loader was run at 1,048,576 tokens with its persistent
tokenization cache disabled, then on the first cache write, on a cache hit in
a new process, and with a saved loader cursor in another process. All four
runs yielded 1,048,576 supervised positions, a single document ID, and the
same SHA256 over input, target, and document-ID tensors. Results are in
`long_cpt_cache_actual.jsonl`.

The cloud image did not initially satisfy the project's PyTorch 2.9.1 pin.
Its upgrade download and a subsequent test plus 1M step job were left in the
`codex-work` tmux session (`torch` and `post_upgrade` windows). The pending
outputs are `post-upgrade-tests.log`, `long-29.jsonl`, and
their corresponding `.exit` files. These pending checks are not counted as
passes in `long_context_actual.json`.

# RoPE architecture audit

## Existing path

`GPTConfig.rope_mode` and `rope_factor` select native, linear, NTK or YaRN.
`GPTConfig.position` stores base, partial width and cache bounds. `RoPEConfig`
also accepts the historical `hprope` preset, which supplies base 1,000,000
and partial factor 0.5. `qsa_rope_type=mrope` selects three position axes and
is restricted to native QSA. `qsa_dynamic_rope` is a separate legacy cache
switch for QSA.

`GPT._precompute_rotary_embeddings` builds the single cosine/sine table used
by dense attention and QSA. `scale_frequencies` in `training_routes/rotary.py`
applies linear, NTK or YaRN frequencies. Dense attention rotates the first
`head_dim * partial_rotary_factor` dimensions of Q and K. QSA uses the same
rotation helper. YaRN gain is applied after QK normalization. MRoPE selects
time, height and width positions from the shared table by frequency pair.

The tables are non-persistent buffers. Model configuration, including scaling
and position geometry, is included in the checkpoint config digest. Old
checkpoints without `position` retain their legacy initial cache size.

## Gap and change

The requested top-level `rope_base` and `partial_rotary_factor` CLI fields do
not exist: geometry is specified with `--position` JSON. Adding parallel
fields without a migration rule would create ambiguous precedence and change
checkpoint identities. The `hprope` alias remains necessary for existing
configuration records. The requested experiment directory taxonomy is absent.

Before this change, growth of a custom dynamic cache regenerated all earlier
positions. Growth now computes only the new suffix and appends it to the
existing tables, preserving already published values. The QSA dynamic path
already used this incremental approach. The cache is shared by model requests;
CUDA QSA rejects use from multiple streams on one model.

## Validation still needed

Run the RoPE unit tests, CPU checkpoint and packed sequence tests, and GPU
precision and performance benchmarks in an environment with PyTorch. No
performance or GPU result is claimed here.

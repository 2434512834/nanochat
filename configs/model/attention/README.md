# Attention composition

Fresh BASE runs can select an attention pair with `--attention-config`:

```text
--attention-config configs/model/attention/gdn_qsa.json
--attention-config configs/model/attention/kda_gated_dsa.json
```

`recurrent` selects the ordinary layers. `readout` selects every fourth layer
by default; `options.attention_readout_stride` changes that interval.
`options.attention_last_readout` selects whether the final layer is a readout
even when it falls between intervals for KDA with gated readout. An interval
beyond the model depth requires a final readout where supported.
`options.attention_layout` selects the
standard or grouped QSA tensor layout independently of the text profile.
The other `options` entries supply attention parameters that would otherwise
be CLI flags. Checkpoints store the resolved attention architecture, so a
resume does not need the JSON file. New checkpoint configs contain these
attention fields explicitly. Version 1 checkpoints without them retain their
original layout and final-layer behavior through the legacy `auto` policy.

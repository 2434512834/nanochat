"""Optional native MHA/GQA output gate, with the historical weight layout."""

from nanochat.attention.hybrids import GatedOutput
from nanochat.attention_common import CausalSelfAttention, Linear


class GatedSelfAttention(GatedOutput, CausalSelfAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.output_gate = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.output_gate.zero_init = True

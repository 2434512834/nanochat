"""Transformers adapter for exported Nanochat causal language models."""

import torch
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from nanochat.context_policy import resolve_context_policy
from nanochat.gpt import GPT
from nanochat.hf.configuration_nanochat import NanochatConfig
from nanochat.model_config import parse_model_config


class NanochatForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = NanochatConfig
    base_model_prefix = "model"

    def __init__(self, config):
        super().__init__(config)
        native = parse_model_config(config.nanochat_config, require_digest=True)
        self.model = GPT(native)
        self.model.context_policy = resolve_context_policy(native, {"context_policy": config.context_policy})
        self._runtime_device = None
        self.post_init()

    def get_input_embeddings(self):
        return self.model.transformer.wte

    def get_output_embeddings(self):
        return self.model.lm_head

    def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=None):
        if use_cache:
            raise ValueError("Set use_cache=False for the Nanochat Transformers adapter")
        if attention_mask is not None and (
            attention_mask.shape != input_ids.shape or not torch.all(attention_mask == 1)
        ):
            raise ValueError("Nanochat Transformers inference requires unpadded input")
        if self._runtime_device != input_ids.device:
            self.model.init_rotary_embeddings()
            self.model.configure_attention_backend(input_ids.device)
            self._runtime_device = input_ids.device
        self.model.context_policy.check_sequence_len(input_ids.size(1), model=self.model)
        logits = self.model(input_ids)
        if return_dict is None:
            return_dict = self.config.use_return_dict
        return CausalLMOutput(logits=logits) if return_dict else (logits,)

    def prepare_inputs_for_generation(self, input_ids, attention_mask=None, use_cache=False, **kwargs):
        self.model.context_policy.check_request(input_ids.size(1), 1, model=self.model)
        return dict(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)

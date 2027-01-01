"""Transformers configuration backed by the bound Nanochat architecture."""

from transformers import PretrainedConfig


class NanochatConfig(PretrainedConfig):
    model_type = "nanochat"

    def __init__(self, nanochat_config=None, context_policy=None, **kwargs):
        # Native GPT already owns the shared output projection.
        kwargs["tie_word_embeddings"] = False
        kwargs.setdefault("use_cache", False)
        super().__init__(**kwargs)
        self.nanochat_config = nanochat_config
        self.context_policy = context_policy

"""Context-budget checks shared by RL training and evaluation."""


def validate_rollout_context(prompt_tokens, max_new_tokens, context_length, *, source):
    """Reject a rollout that cannot fit before allocating a generation cache.

    The last sampled token is a target, not an input to the model, so the
    maximum number of generated tokens is context_length - prompt_tokens + 1.
    """
    for name, value in (
        ("prompt_tokens", prompt_tokens),
        ("max_new_tokens", max_new_tokens),
        ("context_length", context_length),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    available = context_length - prompt_tokens + 1
    if available < max_new_tokens:
        raise ValueError(
            f"{source}: prompt has {prompt_tokens} tokens and --max-new-tokens="
            f"{max_new_tokens}, but policy context is {context_length} "
            f"(available completion tokens: {max(0, available)}). "
            "Shorten the prompt, lower --max-new-tokens, or train SFT with a longer context."
        )

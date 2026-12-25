"""Apply a short decoding budget to the model's public direct-answer route."""
from dataclasses import replace


_DIRECT = '{"mode":"direct",'


def budgeted_steps(engine, direct_limit, tokens, **kwargs):
    """Use one sample and count the same tokens as Engine, including EOS."""
    if type(direct_limit) is not int or direct_limit < len(_DIRECT):
        raise ValueError("Allow enough tokens for the full ASCII routing prefix")
    if kwargs.get("num_samples", 1) != 1 or kwargs.get("enable_tools", False) is not False:
        raise ValueError("Adaptive budgets require one sample with tools disabled")
    kwargs["enable_tools"] = False
    generated = []
    for step in engine.generate_steps(tokens, **kwargs):
        if step.finish_reason[0] is not None:
            yield step
            return
        # Decode once and only at the boundary. BPE merges can cross the
        # comma, so matching an independently tokenized prefix is unsafe.
        if step.generated_count[0] <= direct_limit:
            generated.append(step.token_ids[0])
            if len(generated) == direct_limit and engine.tokenizer.decode(generated).startswith(_DIRECT):
                yield replace(step, next_active=[False], finish_reason=["length"])
                return
        yield step

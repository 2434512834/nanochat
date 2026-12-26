"""Use existing deterministic long-context probes and native generation."""

import torch
from eval.context_probes import build_probe, score_probe, POSITIONS


@torch.no_grad()
def context_rows(engine, lengths, budget, seed):
    limit = engine.context_policy.runtime_max_len
    device = engine.model.get_device()
    for length in lengths:
        if type(length) is not int or length < 1:
            raise ValueError("Invalid context length")
        if length + budget > limit:
            yield dict(
                target_input_tokens=length,
                status="unsupported",
                reason=f"input + {budget} > {limit}",
            )
            continue
        for kind in ("key", "join"):
            for position in POSITIONS:
                probe, ids = build_probe(
                    kind=kind,
                    position=position,
                    target_input_tokens=length,
                    seed=seed,
                    context_limit=limit,
                    max_new_tokens=budget,
                    encode_prompt=engine.tokenizer.render_next_turn,
                )
                if probe["status"] != "ready":
                    yield probe
                    continue
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                x = torch.tensor([ids], device=device)
                loss = engine.model(x[:, :-1], x[:, 1:]).item()
                steps = list(
                    engine.generate_steps(
                        ids,
                        temperature=0,
                        seed=seed,
                        max_tokens=budget,
                        enable_tools=False,
                    )
                )
                answer = [
                    s.token_ids[0]
                    for s in steps
                    if s.finish_reason[0] not in ("eos", "bos")
                ]
                result = score_probe(probe, engine.tokenizer.decode(answer))
                yield dict(
                    **result,
                    prompt_loss=loss,
                    peak=torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None,
                    finish=steps[-1].finish_reason[0],
                )

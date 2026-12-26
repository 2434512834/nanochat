"""
Functions for evaluating the CORE metric, as described in the DCLM paper.
https://arxiv.org/abs/2406.11794

TODOs:
- All tasks ~match except for squad. We get 31% reference is 37%. Figure out why.
"""
import math
import random
from functools import lru_cache

from jinja2 import StrictUndefined, Template
import torch
import torch.distributed as dist

from nanochat.context_policy import resolve_context_policy

# -----------------------------------------------------------------------------
# Prompt rendering utilities

@lru_cache(maxsize=3)
def _template(source):
    # Only cache the three constant templates, never examples or rendered text.
    return Template(source, undefined=StrictUndefined)


def _prompt_context(item, continuation_delimiter, fewshot_examples):
    return {
        "fewshot_examples": fewshot_examples or [],
        "continuation_delimiter": continuation_delimiter,
        "item": item,
    }


def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a multiple choice question"""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()
    template = _template(template_str)
    context = _prompt_context(item, continuation_delimiter, fewshot_examples)
    prompts = [template.render(choice=choice, **context) for choice in item['choices']]
    return prompts


def render_prompts_schema(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a schema question"""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}""".strip()
    template = _template(template_str)
    context = _prompt_context(item, continuation_delimiter, fewshot_examples)
    prompts = [template.render(context=context_option, **context)
               for context_option in item['context_options']]
    return prompts


def render_prompts_lm(item, continuation_delimiter, fewshot_examples=None):
    """
    Render complete prompt for a language modeling task.
    Notice that we manually trim the context in the template,
    which in some datasets seems to have trailing whitespace (which we don't want).
    """
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()
    template = _template(template_str)
    context = _prompt_context(item, continuation_delimiter, fewshot_examples)
    # Return two prompts: without and with the continuation
    prompt_without = template.render(include_continuation=False, **context)
    prompt_with = template.render(include_continuation=True, **context)
    # Due to the way the data seems to be stored, I think I need to strip in the case of LM here.
    # Otherwise we may get trailing whitespaces in prompt_without (which get absorbed into the next
    # token in prompt_with), meaning we don't get a nice and clean prefix in the token space
    # to detect the final continuation. Tokenizers...
    prompt_without = prompt_without.strip()
    return [prompt_without, prompt_with]


def find_common_length(token_sequences, direction='left'):
    """
    Find the length of the common prefix or suffix across token sequences
    - direction: 'left' for prefix, 'right' for suffix
    """
    min_len = min(len(seq) for seq in token_sequences)
    indices = {
        'left': range(min_len),
        'right': range(-1, -min_len-1, -1)
    }[direction]
    # Find the first position where the token sequences differ
    for i, idx in enumerate(indices):
        token = token_sequences[0][idx]
        if not all(seq[idx] == token for seq in token_sequences):
            return i
    return min_len


def sample_fewshot_indices(dataset_size, index, count):
    """Sample every index except the query without building an N-item list."""
    rng = random.Random(1234 + index)
    if not 0 <= index < dataset_size:
        # Direct negative indexing is legal for a Python sequence. The old
        # exclusion loop removed no index in that case; keep that behavior.
        return rng.sample(range(dataset_size), count)
    offsets = rng.sample(range(dataset_size - 1), count)
    return [offset if offset < index else offset + 1 for offset in offsets]


def stack_sequences(tokens, pad_token_id):
    """Stack up a list of token sequences, pad to longest on the right"""
    bsz, seq_len = len(tokens), max(len(x) for x in tokens)
    input_ids = torch.full((bsz, seq_len), pad_token_id, dtype=torch.long)
    for i, x in enumerate(tokens):
        input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
    return input_ids


def batch_sequences_mc(tokenizer, prompts):
    # In multiple choice, contexts are the same but the continuation is different (common prefix)
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    # figure out the start and end of each continuation
    answer_start_idx = find_common_length(tokens, direction='left')
    start_indices = [answer_start_idx] * len(prompts)
    end_indices = [len(x) for x in tokens]
    return tokens, start_indices, end_indices


def batch_sequences_schema(tokenizer, prompts):
    # In schema tasks, contexts vary but continuation is the same (common suffix)
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    # figure out the start and end of each context
    suffix_length = find_common_length(tokens, direction='right')
    end_indices = [len(x) for x in tokens]
    start_indices = [ei - suffix_length for ei in end_indices]
    return tokens, start_indices, end_indices


def batch_sequences_lm(tokenizer, prompts):
    # In LM tasks, we have two prompts: without and with continuation
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    tokens_without, tokens_with = tokens
    start_idx, end_idx = len(tokens_without), len(tokens_with)
    if start_idx >= end_idx or tokens_without != tokens_with[:start_idx]:
        raise ValueError("CORE language modeling requires an exact token prefix and a nonempty continuation")
    # we only need the with continuation prompt in the LM task, i.e. batch size of 1
    return [tokens_with], [start_idx], [end_idx]


@torch.no_grad()
def forward_model(model, input_ids, score_from=0, predict=True):
    """
    Forward the full context, but compute metrics only from score_from onward.
    Return B x (T - score_from) losses and optional predictions.
    The last column of losses is set to nan because we don't have autoregressive targets there.
    """
    outputs = model(input_ids)[:, score_from:]
    input_ids = input_ids[:, score_from:]
    batch_size, seq_len = input_ids.size()
    if outputs.dtype in (torch.float16, torch.bfloat16):
        outputs = outputs.float()
    # Roll the tensor to the left by one position to get the (autoregressive) target ids
    target_ids = torch.roll(input_ids, shifts=-1, dims=1)
    # Calculate cross entropy at all positions
    losses = torch.nn.functional.cross_entropy(
        outputs.reshape(batch_size * seq_len, -1),
        target_ids.view(batch_size * seq_len),
        reduction='none'
    ).view(batch_size, seq_len)
    # Set the last column to be nan because there is no autoregressive loss there
    losses[:, -1] = float('nan')
    # Get the argmax predictions at each position
    predictions = outputs.argmax(dim=-1) if predict else None
    return losses, predictions


def _project_scored_spans(model, input_ids, starts, ends, predict):
    """Keep the full causal context and project only the rows predicting each continuation."""
    project = getattr(model, "_project_logits", None)
    if not callable(project):
        raise TypeError("CORE scored projection requires logits_mode='hidden' and _project_logits")
    states = model(input_ids, logits_mode="hidden")
    if states.ndim != 3 or states.shape[:2] != input_ids.shape:
        raise ValueError("CORE hidden states must cover the full input batch and sequence")
    spans = list(zip(starts, ends))
    selected = torch.cat([states[i, start-1:end-1] for i, (start, end) in enumerate(spans)])
    del states
    targets = torch.cat([input_ids[i, start:end] for i, (start, end) in enumerate(spans)])
    logits = project(selected)
    del selected
    if logits.ndim != 2 or logits.size(0) != targets.numel():
        raise ValueError("CORE scored projection requires one vocabulary row per target")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    predictions = logits.argmax(dim=-1) if predict else None
    return losses.split([end - start for start, end in spans]), predictions


@torch.no_grad()
def evaluate_example(idx, model, tokenizer, data, device, task_meta, *, project_scored=False):
    """Evaluate a single example, return True if correct, False otherwise"""
    item = data[idx]
    task_type = task_meta['task_type']
    num_fewshot = task_meta['num_fewshot']
    continuation_delimiter = task_meta['continuation_delimiter']

    # Sample few-shot examples (excluding current item)
    fewshot_examples = []
    if num_fewshot > 0:
        raise ValueError("CORE cannot use labeled evaluation rows as demonstrations")

    # Render prompts and batch sequences based on task type
    if task_type == 'multiple_choice':
        prompts = render_prompts_mc(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_mc(tokenizer, prompts)
    elif task_type == 'schema':
        prompts = render_prompts_schema(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_schema(tokenizer, prompts)
    elif task_type == 'language_modeling':
        prompts = render_prompts_lm(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_lm(tokenizer, prompts)
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    if (not tokens or len(tokens) != len(start_idxs) or len(tokens) != len(end_idxs)
            or any(not sequence for sequence in tokens)):
        raise ValueError("CORE example has no valid scoring candidates")

    # NanoChat checkpoints must reject oversized scoring examples before any
    # optional generic-model truncation or forward pass changes their meaning.
    if hasattr(getattr(model, "config", None), "sequence_len"):
        context_policy = getattr(model, "context_policy", None) or resolve_context_policy(model.config)
        context_policy.check_sequence_len(
            max(len(sequence) for sequence in tokens), model=model, purpose="CORE scoring",
        )

    # Some models can't forward sequences beyond a certain length (e.g. GPT-2)
    # In these cases, we have to truncate sequences to max length and adjust the indices
    if hasattr(model, 'max_seq_len') and model.max_seq_len is not None:
        max_tokens = model.max_seq_len
        new_tokens, new_start_idxs, new_end_idxs = [], [], []
        for t, s, e in zip(tokens, start_idxs, end_idxs):
            if len(t) > max_tokens:
                num_to_crop = len(t) - max_tokens
                new_tokens.append(t[-max_tokens:]) # take the last max_tokens tokens
                new_start_idxs.append(s - num_to_crop) # shift the indices down
                new_end_idxs.append(e - num_to_crop)
                assert s - num_to_crop >= 0, "this should never happen right?"
                assert e - num_to_crop >= 0, "this should never happen right?"
            else:
                new_tokens.append(t) # keep unchanged
                new_start_idxs.append(s)
                new_end_idxs.append(e)
        tokens, start_idxs, end_idxs = new_tokens, new_start_idxs, new_end_idxs

    for candidate, (sequence, start, end) in enumerate(zip(tokens, start_idxs, end_idxs)):
        if not (1 <= start < end <= len(sequence)):
            raise ValueError(f"CORE example {idx} candidate {candidate} has an empty or invalid scoring span")

    # Stack up all the sequences into a batch
    pad_token_id = tokenizer.get_bos_token_id() # use BOS as pad token is ok
    input_ids = stack_sequences(tokens, pad_token_id)
    if project_scored:
        # Reject invalid IDs on CPU before embedding or cross entropy (including
        # the default -100 ignore index, which is never a valid CORE target).
        vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
        low, high = torch.aminmax(input_ids)
        if low < 0 or (vocab_size is not None and high >= vocab_size):
            raise ValueError(f"CORE example {idx} has an invalid token ID")
    input_ids = input_ids.to(device)

    predict = task_type == 'language_modeling'
    if project_scored:
        scored_losses, predicted_tokens = _project_scored_spans(model, input_ids, start_idxs, end_idxs, predict)
    else:
        # Preserve the original projection shape and rounding by default.
        offset = min(start_idxs) - 1
        losses, predictions = forward_model(model, input_ids, offset, predict)
        scored_losses = [losses[i, start-1-offset:end-1-offset]
                         for i, (start, end) in enumerate(zip(start_idxs, end_idxs))]
        if predict:
            predicted_tokens = predictions[0, start_idxs[0]-1-offset:end_idxs[0]-1-offset]

    # See if the losses/predictions come out correctly
    if task_type == 'language_modeling':
        # language modeling task is currently always batch size 1
        si = start_idxs[0]
        ei = end_idxs[0]
        # predictions[i] predict input_ids[i+1] autoregressively
        if not torch.isfinite(scored_losses[0]).all().item():
            raise ValueError(f"CORE example {idx} has NaN or Inf at a scored position")
        actual_tokens = input_ids[0, si:ei]
        is_correct = torch.all(predicted_tokens == actual_tokens).item()
    elif task_type in ['multiple_choice', 'schema']:
        # For MC/schema: find the option with lowest average loss
        # Nonfinite losses propagate to the mean. Check all options in one host read.
        mean_losses = torch.stack([scored.mean() for scored in scored_losses]).tolist()
        if not all(map(math.isfinite, mean_losses)):
            raise ValueError(f"CORE example {idx} has NaN or Inf at a scored position or in its mean")
        if type(item['gold']) is not int or not 0 <= item['gold'] < len(mean_losses):
            raise ValueError(f"CORE example {idx} has an invalid gold index")
        pred_idx = mean_losses.index(min(mean_losses))
        is_correct = pred_idx == item['gold']
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    return is_correct


def evaluate_task(model, tokenizer, data, device, task_meta, *, max_examples=None, project_scored=False):
    """
    This function is responsible for evaluating one task across many examples.
    It also handles dispatch to all processes if the script is run with torchrun.
    max_examples limits scoring only; all data remains available for few-shot.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if not data:
        raise ValueError("CORE task has no examples")
    if max_examples is not None and (type(max_examples) is not int or max_examples < 1):
        raise ValueError("CORE max_examples must be a positive integer or None")
    num_examples = len(data) if max_examples is None else min(len(data), max_examples)
    correct = torch.zeros(num_examples, dtype=torch.float32, device=device)
    # stride the examples to each rank
    local_error = None
    options = {"project_scored": True} if project_scored else {}
    for idx in range(rank, num_examples, world_size):
        try:
            is_correct = evaluate_example(idx, model, tokenizer, data, device, task_meta, **options)
            correct[idx] = float(is_correct)
        except Exception as error:
            local_error = f"example {idx}: {type(error).__name__}: {error}"
            break
    # sync results across all the processes if running distributed
    if world_size > 1:
        statuses = [None] * world_size
        task_size = (len(data), num_examples)
        if project_scored:
            task_size += ("project_scored",)
        dist.all_gather_object(statuses, (task_size, local_error))
        if any(size != task_size for size, _ in statuses):
            raise ValueError("CORE ranks disagree on task size or projection mode")
        errors = [f"rank {i}: {error}" for i, (_, error) in enumerate(statuses) if error]
        if errors:
            raise ValueError("CORE scoring failed: " + "; ".join(errors))
        dist.all_reduce(correct, op=dist.ReduceOp.SUM)
    elif local_error:
        raise ValueError("CORE scoring failed: " + local_error)
    # compute the mean
    mean_correct = correct.mean().item()
    return mean_correct

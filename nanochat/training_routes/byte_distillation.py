"""Cross-vocabulary KL at exact shared byte boundaries in native text replies."""

import torch
from torch.nn import functional as F

from .admission import distill_messages, required_text
from .agent_examples import StageExample
from .loss_chunk import recompute
from .teachers import selected_states


def byte_buckets(tokenizer, specials, device):
    special_ids = {tokenizer.encode_special(name): 256 + n for n, name in enumerate(specials)}
    buckets = [special_ids[i] if i in special_ids else tokenizer.decode_single_token_bytes(i)[0]
               for i in range(tokenizer.get_vocab_size())]
    if set(buckets) != set(range(256 + len(specials))):
        raise ValueError("Cross-tokenizer KD requires full byte and special token coverage")
    return torch.tensor(buckets, dtype=torch.long, device=device)


def bucket_log_probs(logits, buckets, size, temperature):
    """Log-sum-exp per first byte; subtract a per-bucket maximum before exp."""
    scores = logits.float() / temperature
    index = buckets.expand_as(scores)
    maxima = scores.new_full((len(scores), size), -torch.inf)
    maxima.scatter_reduce_(1, index, scores.detach(), reduce="amax")
    scaled = (scores - maxima.gather(1, index)).exp()
    totals = torch.zeros_like(maxima).scatter_add_(1, index, scaled)
    return F.log_softmax(maxima + totals.log(), dim=-1)


def _sequence(tokenizer, messages, limit):
    prefix = tokenizer.render_for_completion({"messages": messages})
    response = required_text(messages[-1]["content"], "response")
    reply = tokenizer.encode(response)
    if not reply or len(prefix) + len(reply) > limit:
        raise ValueError("Cross-tokenizer response is empty or exceeds context")
    # A prediction at the last prefix token is conditioned on zero reply bytes.
    raw = bytearray()
    positions = {0: len(prefix) - 1}
    for i, token in enumerate(reply, len(prefix)):
        raw.extend(tokenizer.decode_single_token_bytes(token))
        positions[len(raw)] = i
    if raw != response.encode("utf-8"):
        raise ValueError("Tokenizer changed the response bytes")
    return prefix + reply, positions


class ByteTeacher:
    def __init__(self, teacher, teacher_tok, student_tok, device):
        if teacher_tok.get_special_tokens() != student_tok.get_special_tokens():
            raise ValueError("Teacher and student require matching chat control symbols")
        specials = sorted(student_tok.get_special_tokens())
        self.teacher, self.teacher_tok, self.student_tok = teacher, teacher_tok, student_tok
        self.teacher_buckets = byte_buckets(teacher_tok, specials, device)
        self.student_buckets = byte_buckets(student_tok, specials, device)
        self.size = 256 + len(specials)

    def encode(self, row, limit):
        messages = distill_messages(row)
        if "agent_metadata" in row or not all(isinstance(m.get("content"), str) for m in messages):
            raise ValueError("Cross-tokenizer KD requires a plain text conversation")
        ids, student = _sequence(self.student_tok, messages, limit)
        other, teacher = _sequence(self.teacher_tok, messages, self.teacher.config.sequence_len)
        offsets = sorted(student.keys() & teacher.keys())
        labels = [-100] * len(ids)
        for offset in offsets:
            i = student[offset]
            labels[i] = ids[i+1] if i+1 < len(ids) else self.student_tok.encode_special("<|assistant_end|>")
        info = dict(teacher_ids=other, teacher_positions=[teacher[offset] for offset in offsets])
        return [StageExample(((ids, labels),), info)]

    def loss(self, model, x, positions, info, args):
        # Teacher and student token indices may differ, but their ordered byte
        # offsets (including the final EOS prediction) must pair one to one.
        count = len(info["teacher_positions"])
        if not count or positions is None or positions.shape != (count,):
            raise ValueError("Expected matching nonempty shared byte boundaries")
        size = getattr(args, "kd_chunk_size", 0)
        temperature = args.temperature
        reverse = args.kd_loss == "reverse"
        with torch.no_grad():
            teacher_ids = torch.tensor([info["teacher_ids"]], device=x.device)
            teacher_pos = torch.tensor(info["teacher_positions"], device=x.device)
            fixed = selected_states(self.teacher, teacher_ids, teacher_pos)
            # Keep only byte/control distributions. The teacher projection and
            # its hidden rows need not survive into student forward or replay.
            targets = tuple(bucket_log_probs(self.teacher._project_logits(rows), self.teacher_buckets,
                                             self.size, temperature) for rows in fixed.split(size or count))
            del fixed

        def evaluate(rows, q):
            p = bucket_log_probs(model._project_logits(rows), self.student_buckets, self.size, temperature)
            if reverse:
                p, q = q, p
            return F.kl_div(p, q, reduction="sum", log_target=True)

        states = selected_states(model, x, positions)
        if not size:
            total = evaluate(states, targets[0])
        else:
            parts = []
            for rows, q in zip(states.split(size), targets, strict=True):
                parts.append(recompute(evaluate, rows, q) if torch.is_grad_enabled() else evaluate(rows, q))
            total = torch.stack(parts).sum()
        return (total / count) * temperature**2

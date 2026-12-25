"""Optional teacher-forced accounting on the exact packed targets scored by SFT."""
from collections import Counter, defaultdict
from itertools import groupby
import math

from nanochat.reasoning.protocol import REGION_IDS


def describe(packed, dataset, task_for_index, tokenizer):
    """Use target-side offsets even when attention does not isolate conversations."""
    from nanochat.chat_protocol import render_supervised_conversation
    result = []
    for b, ids in enumerate(packed.document_ids):
        offset = 0
        for doc, run in groupby(ids):
            length = sum(1 for _ in run)
            start = offset
            offset += length
            if doc < 0:
                continue
            index = packed.item_ids[doc]
            row = dataset[index]
            if "agent_supervision" in row:
                full = row["inputs"] + 1
            else:
                full = len(render_supervised_conversation(tokenizer, row)[0])
            if full < length or doc != len(result):
                raise ValueError("Packed document or source length mismatch")
            regions = packed.region_ids[b][start+1:offset]
            result.append(dict(task=task_for_index(index), batch=b, start=start, end=offset-1,
                               cropped=full > length, regions=regions, agent=row.get("agent_supervision")))
    if len(result) != len(packed.item_ids):
        raise ValueError("Missing packed document")
    return result


def collect(acc, profile, exposures, y, losses, content, stop, correct, answer_mask, short_limit):
    if exposures is None or type(short_limit) is not int or short_limit < 1:
        raise ValueError("Missing supervision metadata or invalid short answer threshold")
    # Only optional evaluation copies compact O(B*T) scalars. No vocabulary rows leave the GPU.
    valid = y.ge(0).tolist()
    nll, text, ends, hits = (x.tolist() for x in (losses, content, stop, correct))
    spans = answer_mask.tolist() if answer_mask is not None else None
    for p, (_, _, declared) in zip(profile, exposures, strict=True):
        b, start, end = p["batch"], p["start"], p["end"]
        positions = range(start, end)
        targets = [j for j in positions if valid[b][j]]
        if not targets or len(targets) != declared:
            raise ValueError("Packed task count disagrees with scored targets")
        c = [j for j in targets if text[b][j]]
        z = [j for j in targets if ends[b][j]]
        if not z or z[-1] != end-1:
            raise ValueError("Task statistics require complete assistant boundaries")
        last = z[-2]+1 if len(z) > 1 else start
        answer = [j for j in c if j >= last and spans and spans[b][j]]
        if not answer:
            answer = [j for j in c if j >= last and p["regions"][j-start] != REGION_IDS["tool_call"]]
        agent = p["agent"]
        tool = sum(r == REGION_IDS["tool_call"] for r in p["regions"])
        if agent:
            if agent["action_tokens"] + agent["answer_tokens"] != declared:
                raise ValueError("Agent supervision did not survive packing")
            tool = agent["action_tokens"] - agent["valid_action_count"]
        stats = acc[p["task"]]
        stats.update(samples=1, truncated=int(p["cropped"]), content_tokens=len(c), eos_tokens=len(z),
                     supervised_tokens=len(targets), masked_tokens=end-start-len(targets),
                     tool_action_tokens=tool, tool_argument_tokens=agent["argument_tokens"] if agent else 0,
                     final_answer_tokens=len(answer), empty_answers=int(not answer),
                     short_answer_tokens=len(answer) if len(answer) <= short_limit else 0,
                     long_answer_tokens=len(answer) if len(answer) > short_limit else 0,
                     content_nll=math.fsum(nll[b][j] for j in c), eos_nll=math.fsum(nll[b][j] for j in z),
                     content_hits=sum(hits[b][j] for j in c), eos_hits=sum(hits[b][j] for j in z),
                     first_hits=int(bool(answer) and hits[b][answer[0]]),
                     last_hits=int(bool(answer) and hits[b][answer[-1]]),
                     sequence_hits=int(not p["cropped"] and all(hits[b][j] for j in targets)))


def summarize(parts):
    totals = defaultdict(Counter)
    for part in parts:
        for task, counts in part.items():
            totals[task].update(counts)
    result = {}
    for task, c in sorted(totals.items()):
        if not all(math.isfinite(v) for v in c.values()):
            raise ValueError("Non-finite per-task metrics")
        n, answers = c["samples"], c["samples"] - c["empty_answers"]
        row = dict(c)
        for k in ("content", "eos"):
            count = c[k+"_tokens"]
            row[k+"_loss"] = c[k+"_nll"] / count if count else None
            row[k+"_accuracy"] = c[k+"_hits"] / count if count else None
        row.update(first_answer_token_accuracy=c["first_hits"]/answers if answers else None,
                   last_answer_token_accuracy=c["last_hits"]/answers if answers else None,
                   sequence_exact_match=c["sequence_hits"]/n, empty_answer_rate=c["empty_answers"]/n,
                   answer_length=c["final_answer_tokens"]/n, truncation_rate=c["truncated"]/n)
        result[task] = row
    return result

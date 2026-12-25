"""Length-matched long-document summaries for manual, blinded review."""

import hashlib
import random


def summary_case(tok, length, budget, seed):
    rng = random.Random(seed)
    title = f"星桥{rng.randrange(10000, 99999)}"
    old, new, other = rng.sample(range(100, 999), 3)
    site, alternative = rng.sample(("东楼", "北楼", "西楼", "南楼"), 2)
    owner = rng.choice(("陈雪", "郑林", "沈阳春", "田海"))
    parts = [f"立项通知。{title}由{owner}负责，原计划在{site}举办，限额{old}人。",
             f"会议纪要。受维修影响，{title}已决定移至{alternative}，原址不再使用。",
             f"最终批复。{title}名额调整为{new}人。扩招至{other}人的提议未通过。"]
    instruction = f"用一句话概括{title}的负责人、场地变更原因和最终地点、最新名额。"
    ids = [tok.get_bos_token_id()] + tok.encode("以下是若干独立项目的归档材料。\n")
    tail = tok.encode("\n" + instruction + "\n摘要：")
    blocks = [tok.encode(p + "\n") for p in parts]
    room = length - budget - len(ids) - len(tail) - sum(map(len, blocks))
    space = tok.encode(" ")
    if room < 64 or len(space) != 1:
        raise ValueError("Cannot fit summary evidence, distractors and output budget")
    for i, block in enumerate(blocks):
        ids.extend(block)
        if i == 2:
            break
        remaining = room // 2 if not i else room - room // 2
        while remaining:
            n = rng.randrange(100, 999)
            line = tok.encode(f"青湖{rng.randrange(10000, 99999)}计划在{site}招收{n}人，仍待审批。\n")
            if len(line) > remaining:
                ids.extend(space * remaining)
                break
            ids.extend(line)
            remaining -= len(line)
    ids.extend(tail)
    if len(ids) + budget != length:
        raise ValueError("Summary length mismatch")
    return ids, dict(instruction=instruction, sources=parts, required=[owner, "维修", alternative, str(new)])


def summaries(engine, tok, length, budget, checks):
    for i in range(checks["repeats"]):
        seed = f"{checks.get('seed', 42)}:{length}:summary:{i}"
        ids, review = summary_case(tok, length, budget, seed)
        output, _, meta = engine.generate_batch(
            ids, num_samples=1, temperature=0.0, max_tokens=budget, prefill_chunk_size=min(2048, len(ids)),
            enable_tools=False, return_metadata=True)
        if output[0][:len(ids)] != ids:
            raise ValueError("Summary context changed")
        yield dict(input_hash=hashlib.sha256(str(ids).encode()).hexdigest(), input_tokens=len(ids),
                   finish_reason=meta[0]["finish_reason"], response=tok.decode(output[0][len(ids):]),
                   review=review, quality="NOT VERIFIED")

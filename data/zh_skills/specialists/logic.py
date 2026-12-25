"""Small finite worlds. Public facts and the independent solver consume the same fields."""
from itertools import permutations, product
from ..prompt_io import dump


RELATIONS = {"size": "积分高于", "time": "到达早于", "space": "在正东边，参照物为",
             "containment": "所在区域严格包含", "transitive": "排名领先于"}
PREDICATES = ("truth", "necessary", "sufficient", "conditions", "insufficient", "conflict")
SKILLS = (*RELATIONS, *PREDICATES, "set", "exclusion", "filter", "constraints", "entity", "multi_hop")
OPTIONS = "判断命题。仅回答真、假、信息不足或条件冲突。只用给定事实，缺失的关系不默认为假。"


def _classify(values):
    outcomes = set(values)
    if not outcomes:
        return "条件冲突"
    if len(outcomes) == 2:
        return "信息不足"
    return "真" if outcomes.pop() else "假"


def solve_logic(env):
    """Decide entailment over all consistent assignments, or return the requested literal."""
    kind = env["kind"]
    if kind in RELATIONS:
        # Strict, transitive relations. Both directions are impossible in a consistent world.
        adjacent = {x: set() for x in env["nodes"]}
        for x, y in env["edges"]:
            adjacent[x].add(y)
        for k in adjacent:
            for x in adjacent:
                if k in adjacent[x]:
                    adjacent[x].update(adjacent[k])
        if any(k in values for k, values in adjacent.items()):
            return "条件冲突"
        x, y = env["query"]
        if y in adjacent[x]:
            return "真"
        return "假" if x in adjacent[y] else "信息不足"
    if kind in PREDICATES:
        def models():
            for bits in product((False, True), repeat=len(env["nodes"])):
                values = dict(zip(env["nodes"], bits))
                if any(values[x] != truth for x, truth in env["facts"]):
                    continue
                if any(all(values[x] for x in xs) and not values[y] for xs, y in env["rules"]):
                    continue
                yield values[env["query"]]
        return _classify(models())
    if kind == "set":
        return "、".join(sorted(set(env["left"]) & set(env["right"]))) or "无"
    if kind == "filter":
        return "、".join(name for name, score, ready in env["rows"] if ready and score >= env["threshold"]) or "无"
    if kind == "exclusion":
        possible = [name for name in env["nodes"] if name not in env["excluded"]]
        return _classify(name == env["query"] for name in possible)
    if kind == "constraints":
        possible = (order for order in permutations(env["nodes"])
                    if all(order.index(a) < order.index(b) for a, b in env["before"])
                    and order[-1] != env["not_last"])
        return _classify(order[0] == env["query"] for order in possible)
    if kind in ("entity", "multi_hop"):
        point = env["start"]
        links = dict(env["edges"])
        for _ in range(env["depth"]):
            point = links[point]
        return point
    raise ValueError(f"Unknown logic world {kind}")


def _rules(c, kind):
    level = c.level
    owner, = c.names(1)
    rng = c.rng
    labels = rng.sample(("报名", "签到", "领证", "注册", "缴费", "入场", "预约", "提交资料"), level+2)
    head, tail = labels[0], labels[-2]
    rules = [([x], y) for x, y in zip(labels, labels[1:-1])]
    if kind == "conditions":
        rules[0][0].append(labels[-1])
    if kind == "truth":
        rules = []
        tail = head
    if kind == "conflict":
        facts, query = [(head, True), (tail, False)], tail
    elif kind == "insufficient":
        facts, query = [(head, True)], labels[-1]
    elif kind == "truth":
        facts, query = [(head, bool(rng.randrange(2)))], head
    else:
        facts, query = rng.choice((([(head, True)], tail), ([(tail, False)], head),
                                   ([(tail, True)], head), ([(head, False)], tail)))
        if kind == "conditions":
            facts.append((labels[-1], True))
    env = {"kind": kind, "nodes": labels, "rules": rules, "facts": facts, "query": query}
    statements = [x + ("为真" if truth else "为假") for x, truth in facts]
    for xs, y in rules:
        condition = "且".join(xs)
        if kind == "necessary":
            statements.append(f"{y}是{condition}的必要条件")
        elif kind == "sufficient":
            statements.append(f"{condition}是{y}的充分条件")
        else:
            statements.append(f"若{condition}，则{y}")
    rng.shuffle(statements)
    prompt = f"关于{owner}的记录如下，各条件仅按所给方向理解。" + "。".join(statements)
    return env, f"{prompt}。命题为“{query}”。{OPTIONS}"


def _relation_prompt(env):
    kind = env["kind"]

    def phrase(x, y):
        if kind == "space":
            return f"{x}的位置在{y}的正东边"
        if kind == "containment":
            return x + RELATIONS[kind] + y + "所在区域"
        return x + RELATIONS[kind] + y

    text = "。".join(phrase(x, y) for x, y in env["edges"])
    return f'以下关系均为严格且可传递的关系。{text}。命题为“{phrase(*env["query"])}”。{OPTIONS}'


def world(c, kind):
    rng = c.rng
    if kind in PREDICATES:
        return _rules(c, kind)
    names = c.names(c.level+3)
    a, b, other = names[0], names[-3], names[-1]
    edges = list(zip(names, names[1:-2]))
    if c.level >= 3:
        edges.append((names[-2], other))
    if kind in RELATIONS:
        query = rng.choice(((a, b), (b, a), (a, other)))
        if c.level >= 4 and rng.randrange(2):
            edges.append((a, names[2]))
        rng.shuffle(edges)
        env = {"kind": kind, "nodes": names, "edges": edges, "query": query}
        return env, _relation_prompt(env)
    if kind == "set":
        n = len(names) // 2
        left, right = rng.sample(names, n), rng.sample(names, n)
        return dict(kind=kind, left=left, right=right), (
            f"队伍甲为{dump(left)}，队伍乙为{dump(right)}。谁同时在两队？按Unicode码点升序，用顿号连接，只写姓名，无人写无。")
    if kind == "filter":
        rows = [(name, c.values()[0], bool(rng.randrange(2))) for name in names]
        cut = rng.choice(rows)[1]
        rendered = "。".join(f"{k}得{n}分，{'已' if ok else '未'}签到" for k, n, ok in rows)
        return dict(kind=kind, rows=rows, threshold=cut), (
            f"{rendered}。列出已签到且至少{cut}分者，按原顺序用顿号连接，只写姓名，无人写无。")
    if kind == "exclusion":
        excluded = rng.sample(names, len(names)-rng.choice([1,2]))
        query = rng.choice(names)
        return dict(kind=kind, nodes=names, excluded=excluded, query=query), (
            f"名单为{dump(names)}。恰好一人当选，已排除{dump(excluded)}。命题为“{query}当选”。{OPTIONS}")
    if kind == "constraints":
        nodes = names[:min(5, len(names))]
        order = rng.sample(nodes, len(nodes))
        query = rng.choice(nodes)
        before = list(zip(order, order[1:]))[:rng.randint(1, len(nodes)-1)]
        not_last = rng.choice(order[:-1])
        rng.shuffle(before)
        clues = "。".join(f"{x}排在{y}之前" for x, y in before)
        env = dict(kind=kind, nodes=nodes, query=query, before=before, not_last=not_last)
        return env, f"{dump(nodes)}各占一个名次，无并列。{clues}。{not_last}不是最后一名。命题为“{query}第一”。{OPTIONS}"
    depth = 1 if kind == "entity" else max(2, c.level)
    edges = list(zip(names, names[1:depth+1]))
    if c.level >= 3:
        edges.append((names[-2], other))
    rng.shuffle(edges)
    links = "。".join(f"{x}把信交给{y}" for x, y in edges)
    return dict(kind=kind, edges=edges, start=a, depth=depth), f"{links}。从{a}开始沿转交关系走{depth}步，收到信的人是谁？只写姓名。"


def logic(c, *, contrast=False):
    skill = c.variant(SKILLS)
    env, question = world(c, skill)
    if contrast and skill in RELATIONS:
        # Same premises, opposite direction, disconnected node. Derive each
        # answer from the world, never from the position of the question.
        names = env["nodes"]
        first, last, other = names[0], names[-3], names[-1]
        worlds = [dict(env, query=q) for q in ((first, last), (last, first), (first, other))]
        c.rng.shuffle(worlds)
        return [c.row(skill, _relation_prompt(w), solve_logic(w), logic_world=w, holdout=["entity"])
                for w in worlds]
    return [c.row(skill, question, solve_logic(env), logic_world=env, holdout=["entity"])]

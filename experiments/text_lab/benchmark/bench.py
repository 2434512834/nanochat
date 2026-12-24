"""Offline paired Chinese probes. The harness never calls or impersonates a model."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random


VERSION = 'zh-pairs-v1'
ROLES = ('nanochat', 'claude', 'gpt')
FAMILIES = ('binding', 'two_hop', 'missing', 'revision_json', 'stock')
NAMES = [a + b for a in '林张白周余柳苏夏凌陈任吴' for b in '溪朗暖音舟然澄清月遥杉辰']
SYSTEM = '只根据本题给出的材料回答，严格按照题目要求的格式输出。'


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def jsonl(rows):
    return b''.join(canonical(row) + b'\n' for row in rows)


def unique_keys(pairs):
    d = {}
    for key, val in pairs:
        if key in d:
            raise ValueError(f'JSON 字段重复 {key!r}')
        d[key] = val
    return d


def parse(raw):
    obj = json.loads(raw, object_pairs_hook=unique_keys)
    if type(obj) is not dict:
        raise ValueError('每条记录必须是 JSON 对象')
    return obj


def rows(raw):
    return [parse(line) for line in raw.decode('utf-8-sig').splitlines()]


def shuffled(rng, parts):
    rng.shuffle(parts)
    return '。'.join(parts) + '。'


def pair(rng, family):
    """Return exactly two (prompt, reference) tuples for one independent cluster."""
    a, b, c = rng.sample(NAMES, 3)
    x, y, z = [f'{n:04}' for n in rng.sample(range(10000), 3)]
    k, l, m = [f'展柜{n}' for n in rng.sample(range(10, 100), 3)]
    suffix = '只输出四位编号，保留前导零。'
    if family == 'binding':
        doc = shuffled(rng, [f'{a}的编号是{x}', f'{b}的编号是{y}', f'{c}的编号是{z}'])
        return [(doc + f'请查出{name}的编号。' + suffix, code) for name, code in ((a, x), (b, y))]
    if family == 'two_hop':
        doc = shuffled(rng, [f'{a}负责{k}', f'{b}负责{l}', f'{c}负责{m}',
                             f'{k}的编号是{x}', f'{l}的编号是{y}', f'{m}的编号是{z}'])
        return [(doc + f'{name}负责的展柜编号是多少？' + suffix, code)
                for name, code in ((a, x), (b, y))]
    if family == 'missing':
        # Both names occur in the material, but only one has a recorded number.
        doc = shuffled(rng, [f'{a}和{b}共同管理{k}', f'{a}的个人编号是{x}',
                             f'{k}的编号是{y}', f'{c}的个人编号是{z}'])
        return [(doc + f'材料能确定{name}的个人编号吗？如能，' + suffix +
                 '如不能，只输出“未知”两字。', code) for name, code in ((a, x), (b, '未知'))]
    if family == 'revision_json':
        doc = (f'原记录中，{k}由{a}管理，{l}由{b}管理。更正记录仅将{k}的管理员改为{c}。'
               f'用紧凑 JSON 输出{k}的管理员，格式严格为' + '{"管理员":"姓名"}，不加空格。')
        return [(doc + f'使用{when}的记录。', canonical({'管理员': name}).decode())
                for when, name in (('更正前', a), ('更正后', c))]
    if family == 'stock':
        total, change, waste, other = (rng.randint(200, 900), rng.randint(10, 90),
                                        rng.randint(1, 19), rng.randint(15, 100))
        return [(f'{k}原有{total}件货物，上午{action}{change}件，下午报废{waste}件。'
                 f'同一天，{l}入库{other}件。求{k}当晚的库存件数，只输出整数，不带单位。',
                 str(total + signed - waste))
                for action, signed in (('入库', change), ('出库', -change))]
    raise ValueError(f'未知题族 {family!r}')


def make(out, seed, groups, mode='model_only', tool_spec=None, max_tool_calls=0,
         max_output_tokens=256):
    if groups < 1 or max_output_tokens < 1:
        raise ValueError('组数与输出预算必须为正')
    if mode == 'model_only':
        if tool_spec is not None or max_tool_calls != 0:
            raise ValueError('纯模型协议禁止提供工具或调用预算')
        tool_digest = None
    elif mode == 'tools':
        if tool_spec is None or max_tool_calls < 1 or not tool_spec.read_bytes().strip():
            raise ValueError('带工具协议需提供非空工具说明文件和正的调用上限')
        tool_digest = sha(tool_spec.read_bytes())
    else:
        raise ValueError('无效模式')
    rng = random.Random(seed)
    public, gold = [], []
    seen = set()
    for family in FAMILIES:
        for i in range(groups):
            for prompt, expected in pair(rng, family):
                rid = sha(prompt.encode('utf-8'))[:24]
                if rid in seen:
                    raise ValueError('生成了重复题目，请更换种子')
                seen.add(rid)
                public.append({'id': rid, 'prompt': prompt})
                gold.append({'id': rid, 'family': family, 'group': i, 'expected': expected})
    rng.shuffle(public)
    prompts, refs = jsonl(public), jsonl(gold)
    contract = {
        'version': VERSION, 'mode': mode, 'system': SYSTEM,
        'attempts': 1, 'fresh_session_per_question': True, 'max_output_tokens': max_output_tokens,
        'tool_spec_sha256': tool_digest, 'max_tool_calls': max_tool_calls,
        'prompts_sha256': sha(prompts), 'n': len(public),
    }
    digest = sha(canonical(contract))
    contract['contract_id'] = digest
    meta = {'seed': seed, 'groups': groups, 'gold_sha256': sha(refs), 'contract_id': digest}
    out.mkdir(parents=True, exist_ok=False)
    (out / 'public').mkdir()
    (out / 'private').mkdir()
    (out / 'public/prompts.jsonl').write_bytes(prompts)
    (out / 'public/contract.json').write_bytes(canonical(contract) + b'\n')
    (out / 'private/gold.jsonl').write_bytes(refs)
    (out / 'private/manifest.json').write_bytes(canonical(meta) + b'\n')
    return contract


def load_suite(suite):
    contract = parse((suite / 'public/contract.json').read_bytes())
    meta = parse((suite / 'private/manifest.json').read_bytes())
    digest = contract.pop('contract_id')
    prompts = (suite / 'public/prompts.jsonl').read_bytes()
    refs = (suite / 'private/gold.jsonl').read_bytes()
    if (contract['version'] != VERSION or contract['mode'] not in ('model_only', 'tools')
            or sha(canonical(contract)) != digest or digest != meta['contract_id']
            or sha(prompts) != contract['prompts_sha256'] or sha(refs) != meta['gold_sha256']):
        raise ValueError('题目、金标或协议不匹配，停止计分')
    contract['contract_id'] = digest
    public, gold = rows(prompts), rows(refs)
    ids = {item['id'] for item in public}
    if not (len(ids) == len(public) == contract['n'] == len(gold) == 2 * len(FAMILIES) * meta['groups']
            and {r['id'] for r in gold} == ids):
        raise ValueError('题目和金标 ID 缺失或重复')
    clusters = defaultdict(lambda: defaultdict(list))
    for item in gold:
        clusters[item['family']][item['group']].append(item)
    if set(clusters) != set(FAMILIES):
        raise ValueError('题族不匹配')
    for family in clusters.values():
        if len(family) != meta['groups'] or any(len(g) != 2 for g in family.values()):
            raise ValueError('反事实组不完整')
    return contract, ids, clusters


def check_answers(path, role, contract, ids, *, finishes=None):
    fields = {'id', 'contract_id', 'mode', 'role', 'model', 'answer', 'tool_calls'}
    answers, models = {}, set()
    recorded = {}
    for i, item in enumerate(rows(path.read_bytes()), start=1):
        label = f'{role} 第 {i} 行'
        native_stop = role == 'nanochat' and 'finish_reason' in item
        expected_fields = fields | {'finish_reason'} if native_stop else fields
        if (set(item) != expected_fields or item['role'] != role or item['mode'] != contract['mode']
                or item['contract_id'] != contract['contract_id']):
            raise ValueError(f'{label} 字段、角色或协议不符')
        if (type(item['tool_calls']) is not int
                or not 0 <= item['tool_calls'] <= contract['max_tool_calls']):
            raise ValueError(f'{label} 工具调用数不符')
        rid, model = item['id'], item['model']
        if not isinstance(rid, str) or rid not in ids or rid in answers:
            raise ValueError(f'{label} 未知或重复 ID')
        if not isinstance(model, str) or not model.strip() or not isinstance(item['answer'], str):
            raise ValueError(f'{label} 模型名和答案需为字符串，模型名不能为空')
        models.add(model.strip())
        answers[rid] = item['answer'].strip()
        if native_stop:
            reason = item['finish_reason']
            if reason not in ('eos', 'length', 'bos'):
                raise ValueError(f'{label} 终止原因无效')
            recorded[rid] = reason
            if reason != 'eos':
                answers[rid] = ''
    if set(answers) != ids or len(models) != 1:
        raise ValueError(f'{role} 缺失答案或混用了模型')
    if recorded and recorded.keys() != ids:
        raise ValueError('不能混用有无终止记录的答案')
    if finishes is not None:
        finishes.update(recorded)
    return models.pop(), answers


def quantile(ordered, q):
    x = q * (len(ordered) - 1)
    i = int(x)
    return ordered[i] + (x - i) * (ordered[math.ceil(x)] - ordered[i])


def paired_delta(differences, width, samples, rng):
    """A difference is the count gap for one WHOLE pair, never a single question."""
    n = len(differences)
    scale = 100 / (n * width)
    draws = sorted(sum(rng.choices(differences, k=n)) * scale for _ in range(samples))
    return {'delta_pp': round(sum(differences) * scale, 4),
            'ci95_pp': [round(quantile(draws, q), 4) for q in (0.025, 0.975)],
            'constant_observed_gap': len(set(differences)) == 1}


def score(suite, files, samples=2000, bootstrap_seed=173):
    if samples < 1000:
        raise ValueError('重采样次数至少为 1000')
    contract, ids, clusters = load_suite(suite)
    models, answers, results = {}, {}, {}
    for role in ROLES:
        models[role], answers[role] = check_answers(files[role], role, contract, ids)
    if len(set(models.values())) != len(ROLES):
        raise ValueError('必须记录三个不同的模型标识')
    rng = random.Random(bootstrap_seed)
    for family in FAMILIES:
        groups = list(clusters[family].values())
        counts = {role: [sum(answers[role][r['id']] == r['expected'] for r in group)
                         for group in groups] for role in ROLES}
        result = {'pairs': len(groups), 'answers': len(groups) * 2}
        for metric, width in (('single', 2), ('both', 1)):
            values = counts if metric == 'single' else {
                r: [int(c == 2) for c in counts[r]] for r in ROLES}
            summary = {r: {'correct': sum(values[r]),
                           'accuracy_pct': round(100 * sum(values[r]) / (width * len(groups)), 4)}
                       for r in ROLES}
            for role in ('claude', 'gpt'):
                diff = [a - b for a, b in zip(values['nanochat'], values[role])]
                summary['nanochat_minus_' + role] = paired_delta(diff, width, samples, rng)
            result[metric] = summary
        results[family] = result
    return {'contract': contract, 'models': models, 'bootstrap_seed': bootstrap_seed,
            'bootstrap_samples': samples, 'families': results,
            'scope': 'Synthetic diagnostics only. Per-family paired percentile intervals, '
                     'no multiple-testing adjustment. Degenerate intervals do not imply equivalence.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('make')
    build.add_argument('--out', type=Path, required=True)
    build.add_argument('--seed', type=int, required=True)
    build.add_argument('--groups', type=int, default=100)
    build.add_argument('--mode', choices=['model_only', 'tools'], default='model_only')
    build.add_argument('--tool-spec', type=Path)
    build.add_argument('--max-tool-calls', type=int, default=0)
    build.add_argument('--max-output-tokens', type=int, default=256)
    compare = sub.add_parser('score')
    compare.add_argument('--suite', type=Path, required=True)
    compare.add_argument('--out', type=Path, required=True)
    for role in ROLES:
        compare.add_argument('--' + role, type=Path, required=True)
    compare.add_argument('--samples', type=int, default=2000)
    compare.add_argument('--bootstrap-seed', type=int, default=173)
    args = parser.parse_args()
    try:
        if args.command == 'make':
            contract = make(args.out, args.seed, args.groups, args.mode, args.tool_spec,
                            args.max_tool_calls, args.max_output_tokens)
            print(f"{contract['n']} prompts, protocol {contract['contract_id']}")
        else:
            report = score(args.suite, {r: getattr(args, r) for r in ROLES},
                           args.samples, args.bootstrap_seed)
            with args.out.open('x', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
                f.write('\n')
            print(args.out)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

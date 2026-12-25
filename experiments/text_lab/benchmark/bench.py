"""Offline paired Chinese probes. The harness never calls or impersonates a model."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory

if __package__:
    from . import practical
else:  # Keep the standalone, standard-library-only CLI.
    import practical


VERSION = 'zh-pairs-v1'
STRICT_VERSION = 'zh-pairs-v2'
PROFILES = ('legacy', 'strict', 'practical', 'custom')
ROLES = ('nanochat', 'claude', 'gpt')
FAMILIES = ('binding', 'two_hop', 'missing', 'revision_json', 'stock')
NAMES = [a + b for a in '林张白周余柳苏夏凌陈任吴' for b in '溪朗暖音舟然澄清月遥杉辰']
SYSTEM = '只根据本题给出的材料回答，严格按照题目要求的格式输出。'
TERMINATION = 'natural_stop_with_token_count_v1'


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
    canonical(obj)  # Reject non-finite values (including 1e999) and isolated surrogates.
    return obj


def rows(raw):
    # Only LF delimits JSONL. U+2028, for example, may be part of a real reply.
    text = raw.decode('utf-8-sig')
    return [parse(line) for line in text.removesuffix('\n').split('\n')] if text else []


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


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def is_digest(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def prompt_id(question):
    if set(question) == {'prompt'} and nonempty(question['prompt']):
        data = question['prompt'].encode('utf-8')
    elif set(question) == {'messages'}:
        messages = question['messages']
        if not isinstance(messages, list) or len(messages) % 2 != 1:
            raise ValueError('多轮题必须以用户消息开始和结束')
        for i, message in enumerate(messages):
            if (not isinstance(message, dict) or set(message) != {'role', 'content'}
                    or message['role'] != ('assistant' if i % 2 else 'user')
                    or not nonempty(message['content'])):
                raise ValueError('多轮题只能包含交替排列的用户和助手消息')
        # A single user message and its text-only form are the same question.
        data = messages[0]['content'].encode('utf-8') if len(messages) == 1 else canonical(messages)
    else:
        raise ValueError('每题只能包含非空 prompt 或 messages')
    return sha(data)[:24]


def custom_pairs(raw):
    for row in rows(raw):
        if (set(row) != {'family', 'pair'} or not nonempty(row['family'])
                or not isinstance(row['pair'], list) or len(row['pair']) != 2):
            raise ValueError('每行需包含题族和一对任务')
        cases = []
        for case in row['pair']:
            if not isinstance(case, dict) or 'expected' not in case:
                raise ValueError('任务缺少金标')
            cases.append(({k: v for k, v in case.items() if k != 'expected'}, case['expected']))
        yield row['family'], cases


def generated_pairs(rng, profile, groups):
    families, generate = (practical.FAMILIES, practical.pair) if profile == 'practical' else (FAMILIES, pair)
    for family in families:
        for _ in range(groups):
            yield family, [({'prompt': q} if isinstance(q, str) else {'messages': q}, expected)
                           for q, expected in generate(rng, family)]


def make(out, seed, groups=None, mode='model_only', tool_spec=None, max_tool_calls=0,
         max_output_tokens=256, *, profile='legacy', tasks=None, tasks_sha256=None):
    if (profile not in PROFILES or type(seed) is not int or type(max_tool_calls) is not int
            or type(max_output_tokens) is not int or max_output_tokens < 1):
        raise ValueError('题集类型、种子或预算无效')
    if mode == 'model_only':
        if tool_spec is not None or max_tool_calls != 0:
            raise ValueError('纯模型协议禁止提供工具或调用预算')
        tool_digest = None
    elif mode == 'tools':
        spec = tool_spec.read_bytes() if tool_spec is not None else b''
        if max_tool_calls < 1 or not spec.strip():
            raise ValueError('带工具协议需提供非空工具说明文件和正的调用上限')
        tool_digest = sha(spec)
    else:
        raise ValueError('无效模式')
    rng = random.Random(seed)
    if profile == 'custom':
        if groups is not None or tasks is None or tasks_sha256 is None:
            raise ValueError('自定义题集需指定 --tasks 和 --tasks-sha256，不能指定 --groups')
        raw = tasks.read_bytes()
        if sha(raw) != tasks_sha256:
            raise ValueError('任务文件 SHA256 不匹配')
        source = custom_pairs(raw)
    else:
        groups = 100 if groups is None else groups
        if tasks is not None or tasks_sha256 is not None or type(groups) is not int or groups < 1:
            raise ValueError('生成题集只接受正整数组数，不接受自定义任务文件')
        source = generated_pairs(rng, profile, groups)
    public, gold, seen = [], [], set()
    counts = Counter()
    for family, cases in source:
        for question, expected in cases:
            rid = prompt_id(question)
            if rid in seen:
                raise ValueError('题目重复，请检查输入或更换种子')
            if not nonempty(expected) or expected != expected.strip():
                raise ValueError('金标必须为非空且无首尾空白的字符串')
            seen.add(rid)
            public.append({'id': rid, **question})
            gold.append({'id': rid, 'family': family, 'group': counts[family], 'expected': expected})
        if len(cases) != 2 or cases[0][1] == cases[1][1]:
            raise ValueError('每对任务必须有两个不同的金标')
        counts[family] += 1
    if not public:
        raise ValueError('题集不能为空')
    rng.shuffle(public)
    prompts, refs = jsonl(public), jsonl(gold)
    contract = {
        'version': VERSION, 'mode': mode, 'system': SYSTEM,
        'attempts': 1, 'fresh_session_per_question': True, 'max_output_tokens': max_output_tokens,
        'tool_spec_sha256': tool_digest, 'max_tool_calls': max_tool_calls,
        'prompts_sha256': sha(prompts), 'n': len(public),
    }
    meta = {'seed': seed, 'groups': groups, 'gold_sha256': sha(refs)}
    if profile != 'legacy':
        if profile == 'custom':
            meta.update(groups=dict(counts), tasks_sha256=tasks_sha256)
        # Bind the private references and partition to the protocol without exposing them.
        contract.update(version=STRICT_VERSION, profile=profile, termination=TERMINATION,
                        private_sha256=sha(canonical(meta)))
    digest = sha(canonical(contract))
    contract['contract_id'] = meta['contract_id'] = digest
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        stage = Path(work) / 'suite'
        (stage / 'public').mkdir(parents=True)
        (stage / 'private').mkdir()
        (stage / 'public/prompts.jsonl').write_bytes(prompts)
        (stage / 'public/contract.json').write_bytes(canonical(contract) + b'\n')
        (stage / 'private/gold.jsonl').write_bytes(refs)
        (stage / 'private/manifest.json').write_bytes(canonical(meta) + b'\n')
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        stage.rename(out)
    return contract


def load_public(directory):
    contract = parse((directory / 'contract.json').read_bytes())
    digest = contract.pop('contract_id', None)
    prompts = (directory / 'prompts.jsonl').read_bytes()
    fields = {'version', 'mode', 'system', 'attempts', 'fresh_session_per_question',
              'max_output_tokens', 'tool_spec_sha256', 'max_tool_calls', 'prompts_sha256', 'n'}
    strict = contract.get('version') == STRICT_VERSION
    if strict:
        fields |= {'profile', 'termination', 'private_sha256'}
    if (set(contract) != fields or contract['version'] not in (VERSION, STRICT_VERSION)
            or sha(canonical(contract)) != digest or sha(prompts) != contract['prompts_sha256']
            or contract['system'] != SYSTEM or contract['fresh_session_per_question'] is not True
            or type(contract['attempts']) is not int or contract['attempts'] != 1
            or type(contract['max_output_tokens']) is not int or contract['max_output_tokens'] < 1
            or type(contract['max_tool_calls']) is not int or type(contract['n']) is not int):
        raise ValueError('Invalid benchmark contract or prompts SHA256')
    if strict and (contract['profile'] not in PROFILES[1:] or contract['termination'] != TERMINATION
                   or not is_digest(contract['private_sha256'])):
        raise ValueError('Invalid strict benchmark contract')
    if contract['mode'] == 'model_only':
        if contract['tool_spec_sha256'] is not None or contract['max_tool_calls'] != 0:
            raise ValueError('纯模型协议禁止提供工具或调用预算')
    elif (contract['mode'] != 'tools' or contract['max_tool_calls'] < 1
          or not is_digest(contract['tool_spec_sha256'])):
        raise ValueError('工具协议不完整')
    public, seen = rows(prompts), set()
    for row in public:
        rid = prompt_id({k: v for k, v in row.items() if k != 'id'})
        if (row.get('id') != rid or rid in seen or ('messages' in row and not strict)):
            raise ValueError('公开题目 ID 无效或重复')
        seen.add(rid)
    if not public or len(seen) != contract['n'] or len(seen) % 2:
        raise ValueError('题目数量不符')
    return dict(contract, contract_id=digest), public


def load_suite(suite):
    contract, public = load_public(suite / 'public')
    meta = parse((suite / 'private/manifest.json').read_bytes())
    refs = (suite / 'private/gold.jsonl').read_bytes()
    if (meta.pop('contract_id', None) != contract['contract_id'] or sha(refs) != meta.get('gold_sha256')
            or 'groups' not in meta or type(meta.get('seed')) is not int
            or (contract['version'] == STRICT_VERSION and sha(canonical(meta)) != contract['private_sha256'])):
        raise ValueError('题目、金标或协议不匹配，停止计分')
    ids, gold = {item['id'] for item in public}, rows(refs)
    clusters = defaultdict(lambda: defaultdict(list))
    for item in gold:
        if (set(item) != {'id', 'family', 'group', 'expected'} or not nonempty(item['id'])
                or not nonempty(item['family'])
                or type(item['group']) is not int or not nonempty(item['expected'])
                or item['expected'] != item['expected'].strip()):
            raise ValueError('金标字段无效')
        clusters[item['family']][item['group']].append(item)
    if len(ids) != len(gold) or {r['id'] for r in gold} != ids:
        raise ValueError('题目和金标 ID 缺失或重复')
    profile = contract.get('profile')
    if profile == 'custom':
        counts = meta['groups']
    else:
        families = practical.FAMILIES if profile == 'practical' else FAMILIES
        counts = dict.fromkeys(families, meta['groups'])
    if not isinstance(counts, dict) or set(clusters) != set(counts):
        raise ValueError('题族不匹配')
    for family, groups in clusters.items():
        count = counts[family]
        if (type(count) is not int or len(groups) != count or any(not 0 <= g < count for g in groups)
                or any(len(g) != 2 or g[0]['expected'] == g[1]['expected'] for g in groups.values())):
            raise ValueError('反事实组不完整')
    return contract, ids, clusters


# Adapter vocabulary for offline JSONL files. Only a natural end is eligible.
# A custom stop sequence, tool handoff, refusal or partial response is not one.
COMMON_STOPS = {'eos', 'length', 'timeout', 'error', 'refusal', 'content_filter', 'context_length'}
ROLE_STOPS = {
    'nanochat': {'bos': 'bos'},
    'gpt': {'stop': 'eos', 'completed': 'eos', 'max_output_tokens': 'length',
            'incomplete': 'incomplete', 'tool_calls': 'tool_use'},
    'claude': {'end_turn': 'eos', 'max_tokens': 'length', 'stop_sequence': 'stop_sequence',
               'tool_use': 'tool_use', 'pause_turn': 'incomplete',
               'model_context_window_exceeded': 'context_length'},
}


def termination(item, role, contract, label):
    raw = item['finish_reason']
    if not isinstance(raw, str) or (raw not in COMMON_STOPS and raw not in ROLE_STOPS[role]):
        raise ValueError(f'{label} 终止原因无效')
    reason = ROLE_STOPS[role].get(raw, raw)
    if contract['version'] == STRICT_VERSION:
        tokens, budget = item['output_tokens'], contract['max_output_tokens']
        if (type(tokens) is not int or not 0 <= tokens <= budget
                or (tokens == 0 and (item['answer'] or reason in ('bos', 'length')))
                or (role == 'nanochat' and reason == 'length' and tokens != budget)
                or (role == 'nanochat' and reason in ('eos', 'bos')
                    and tokens <= int(bool(item['answer'])))):
            raise ValueError(f'{label} 输出 token 数与预算或终止记录不符')
    return reason


def check_answers(path, role, contract, ids, *, finishes=None, diagnostics=None):
    if role not in ROLES:
        raise ValueError('未知模型角色')
    fields = {'id', 'contract_id', 'mode', 'role', 'model', 'answer', 'tool_calls'}
    strict = contract['version'] == STRICT_VERSION
    if strict:
        fields |= {'finish_reason', 'output_tokens'}
    answers, models, recorded = {}, set(), {}
    raw, statuses, token_total, empty = path.read_bytes(), Counter(), 0, 0
    for i, item in enumerate(rows(raw), start=1):
        label = f'{role} 第 {i} 行'
        expected_fields = fields | {'finish_reason'} if 'finish_reason' in item else fields
        if (set(item) != expected_fields or item['role'] != role or item['mode'] != contract['mode']
                or item['contract_id'] != contract['contract_id']):
            raise ValueError(f'{label} 字段、角色或协议不符')
        if (type(item['tool_calls']) is not int
                or not 0 <= item['tool_calls'] <= contract['max_tool_calls']):
            raise ValueError(f'{label} 工具调用数不符')
        rid, model = item['id'], item['model']
        if not isinstance(rid, str) or rid not in ids or rid in answers:
            raise ValueError(f'{label} 未知或重复 ID')
        if not nonempty(model) or not isinstance(item['answer'], str):
            raise ValueError(f'{label} 模型名和答案需为字符串，模型名不能为空')
        models.add(model.strip())
        answer = item['answer'].strip()
        empty += int(not answer)
        if 'finish_reason' in item:
            reason = termination(item, role, contract, label)
            recorded[rid] = reason
            statuses[item['finish_reason']] += 1
            if reason != 'eos':
                answer = ''
        if strict:
            token_total += item['output_tokens']
        answers[rid] = answer
    if set(answers) != ids or len(models) != 1:
        raise ValueError(f'{role} 缺失答案或混用了模型')
    if recorded and recorded.keys() != ids:
        raise ValueError('不能混用有无终止记录的答案')
    if finishes is not None:
        finishes.update(recorded)
    if diagnostics is not None:
        diagnostics.update(sha256=sha(raw), raw_finishes=dict(statuses), empty=empty,
                           finishes=dict(Counter(recorded.values())), answers=len(answers),
                           eligible=sum(bool(answer) for answer in answers.values()),
                           output_tokens=token_total if strict else None)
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


def score(suite, files, samples=2000, bootstrap_seed=173, *, require_strict=False):
    if type(samples) is not int or samples < 1000:
        raise ValueError('重采样次数至少为 1000')
    contract, ids, clusters = load_suite(suite)
    if require_strict and contract['version'] != STRICT_VERSION:
        raise ValueError('严格对测要求 v2 题集、终止记录和输出 token 数')
    models, answers, results = {}, {}, {}
    diagnostics = {role: {} for role in ROLES}
    for role in ROLES:
        models[role], answers[role] = check_answers(files[role], role, contract, ids,
                                                    diagnostics=diagnostics[role])
    if len(set(models.values())) != len(ROLES):
        raise ValueError('必须记录三个不同的模型标识')
    recorded = [bool(diagnostics[role]['finishes']) for role in ROLES]
    if any(recorded) and not all(recorded):
        raise ValueError('三方终止协议不一致，不能混用有无终止记录的答案')
    rng = random.Random(bootstrap_seed)
    for family in clusters:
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
            'scoring': 'exact_eos' if all(recorded) else 'legacy_exact',
            'diagnostics': diagnostics, 'termination_recorded': all(recorded),
            'token_counts_recorded': contract['version'] == STRICT_VERSION,
            'bootstrap_samples': samples, 'families': results,
            'scope': 'Paired diagnostics only. Provider metadata is self-reported. '
                     'Legacy text-only scores cannot establish natural termination. '
                     'Per-family paired percentile intervals, '
                     'no multiple-testing adjustment. Degenerate intervals do not imply equivalence.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('make')
    build.add_argument('--out', type=Path, required=True)
    build.add_argument('--seed', type=int, required=True)
    build.add_argument('--groups', type=int, help='Generated pairs per family (default: 100)')
    build.add_argument('--profile', choices=PROFILES, default='legacy',
                       help='v1 compatibility, v2 synthetic, workplace simulations or private pairs')
    build.add_argument('--tasks', type=Path, help='Private JSONL pairs for the custom profile')
    build.add_argument('--tasks-sha256', help='Pinned SHA256 of the private task file')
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
    compare.add_argument('--require-strict', action='store_true', help='Reject v1 protocols')
    args = parser.parse_args()
    try:
        if args.command == 'make':
            contract = make(args.out, args.seed, args.groups, args.mode, args.tool_spec,
                            args.max_tool_calls, args.max_output_tokens, profile=args.profile,
                            tasks=args.tasks, tasks_sha256=args.tasks_sha256)
            print(f"{contract['n']} prompts, protocol {contract['contract_id']}")
        else:
            report = score(args.suite, {r: getattr(args, r) for r in ROLES},
                           args.samples, args.bootstrap_seed, require_strict=args.require_strict)
            with NamedTemporaryFile(dir=args.out.parent, mode='w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
                f.write('\n')
                f.flush()
                args.out.hardlink_to(f.name)
            print(args.out)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

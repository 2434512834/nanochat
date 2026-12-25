"""Paired, simulated workplace tasks. No real records or generated code execution."""
from datetime import datetime, timedelta
import json


FAMILIES = ('schedule', 'reconciliation', 'order_update', 'escalation', 'policy', 'code_trace')


def pair(rng, family):
    """Change one decision-relevant detail and compute both references independently of a model."""
    ticket = f'{rng.randrange(10**8):08d}'
    if family == 'schedule':
        start = datetime(2025, 1, 1) + timedelta(
            days=rng.randrange(730), hours=rng.randrange(16, 24), minutes=rng.randrange(4) * 15)
        duration = rng.choice((45, 60, 75, 90))
        return [(f'会议 {ticket} 的开始时间为 {start:%Y-%m-%d %H:%M} UTC，持续 {duration} 分钟。'
                 f'按固定时区 UTC+{offset} 计算当地结束时间，跨天要更新日期。只输出 YYYY-MM-DD HH:MM。',
                 (start + timedelta(hours=offset, minutes=duration)).strftime('%Y-%m-%d %H:%M'))
                for offset in (1, 8)]
    if family == 'reconciliation':
        first, second, refund = rng.randint(200, 800), rng.randint(10, 99), rng.randint(1, 99)
        cents = rng.randrange(100)
        return [(f'门店 {ticket} 有两笔已结算收入 {first}.{cents:02d} 元、{second} 元，'
                 f'一笔已撤销订单 30 元。另有退款 {refund} 元，状态为{status}。'
                 '只统计已结算收入和已到账退款，净收入是多少元？只输出保留两位小数的金额。',
                 f'{first + second - deduction}.{cents:02d}')
                for status, deduction in (('处理中', 0), ('已到账', refund))]
    if family == 'order_update':
        old, new = rng.sample(range(101, 990), 2)
        return [([{'role': 'user', 'content': f'订单 {ticket} 原定送到 {old} 室，我想改到 {new} 室。'},
                  {'role': 'assistant', 'content': '需要现在确认改送吗？'},
                  {'role': 'user', 'content': decision + '按最终安排只输出紧凑 JSON，'
                   '字段依次为“订单”和“房间”，值均为字符串，保留前导零，不带单位。'}],
                 json.dumps({'订单': ticket, '房间': str(room)}, ensure_ascii=False, separators=(',', ':')))
                for decision, room in (('取消修改，按原地址配送。', old), ('确认改送。', new))]
    if family == 'escalation':
        limit, minutes = rng.randrange(10, 100), rng.randrange(5, 45)
        return [(f'工单 {ticket}。值班规则：同一服务每分钟失败请求不少于 {limit} 次，'
                 f'且连续达到 {minutes} 分钟才通知值班员，否则继续观察。'
                 f'支付服务连续 {actual} 分钟每分钟均有 {limit} 次失败，之前正常。'
                 '同期搜索服务每分钟失败 150 次。支付服务应如何处理？只输出“通知”或“观察”。',
                 result)
                for actual, result in ((minutes - 1, '观察'), (minutes, '通知'))]
    if family == 'policy':
        days, other = rng.sample(range(3, 61), 2)
        return [(f'合同 {ticket} 的资料仅有两条。[1] 甲类产品签收后 {days} 天内可申请换货。'
                 f'[2] 乙类产品签收后 {other} 天内可申请维修。'
                 f'乙类产品申请{action}的期限是多少天？只输出整数紧接证据编号，如 90[1]。'
                 '若资料不足，只输出“未说明”。', answer)
                for action, answer in (('维修', f'{other}[2]'), ('换货', '未说明'))]
    if family == 'code_trace':
        offset, size, page = rng.randint(100, 900), rng.randint(5, 30), rng.randrange(2, 6)
        return [(f'排查分页工单 {ticket}。阅读 Python 代码，不要调用解释器。\n'
                 f'ids = list(range({offset}, {offset + 200}))\n'
                 f'page, size = {page}, {size}\n'
                 f'start = {formula} * size\n'
                 'print(ids[start:start+size][-1])\n只输出打印的整数。',
                 str(offset + index * size - 1))
                for formula, index in (('(page - 1)', page), ('page', page + 1))]
    raise ValueError(f'未知业务题族 {family!r}')

"""Exact arithmetic references. Calculator rows use the native masked observation protocol."""
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction

from nanochat.calculator import use_calculator
from ..prompt_io import dump

# Restrict tool tickets to integer expressions the runtime can compute exactly.
TOOL_SKILLS = ("add", "subtract", "multiply", "divide", "negative", "mixed", "parentheses",
               "sequence", "unit", "price", "profit", "stock", "equation", "word", "multi_step")
SKILLS = (*TOOL_SKILLS, "decimal", "fraction", "percent", "compare", "time", "date", "discount",
          "mean", "maximum", "minimum", "median")
VIEWS = ("direct", "steps", "json", "tool")


@dataclass(frozen=True)
class Problem:
    question: str
    result: object
    trace: str
    expression: str | None = None


def fixed(value):
    return str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def problem(c, skill):
    a, b = c.values()
    r = c.rng
    d = r.randint(c.min_value, c.max_value)
    if skill in TOOL_SKILLS:
        if skill == "add":
            expr, value = f"{a}+{b}", a + b
        elif skill == "subtract":
            expr, value = f"{a}-{b}", a - b
        elif skill == "multiply":
            expr, value = f"{a}*{b}", a * b
        elif skill == "divide":
            return Problem(f"{a*b}÷{a}等于几？", b, f"{a*b}÷{a}={b}", f"{a*b}//{a}")
        elif skill == "negative":
            expr, value = f"(-{a})+{b}", -a + b
        elif skill == "mixed":
            return Problem(f"求{a}+{b}×{d}。", a + b*d, f"{b}×{d}={b*d}，{a}+{b*d}={a+b*d}", f"{a}+{b}*{d}")
        elif skill == "parentheses":
            return Problem(f"求({a}+{b})×{d}。", (a+b)*d, f"{a}+{b}={a+b}，{a+b}×{d}={(a+b)*d}", f"({a}+{b})*{d}")
        elif skill == "sequence":
            step = r.choice((-b, b))
            return Problem(f"等差数列{a}、{a+step}、{a+2*step}的下一项？", a+3*step,
                           f"公差为{step}，{a+2*step}+({step})={a+3*step}", f"{a+2*step}+({step})")
        elif skill == "unit":
            left, right, ratio = r.choice((("千米", "米", 1000), ("小时", "分钟", 60), ("米", "厘米", 100)))
            return Problem(f"{a}{left}等于多少{right}？", a*ratio, f"{a}×{ratio}={a*ratio}", f"{a}*{ratio}")
        elif skill == "price":
            return Problem(f"每本{a}元的书买{b}本共几元？", a*b, f"{a}×{b}={a*b}", f"{a}*{b}")
        elif skill == "profit":
            return Problem(f"商品总成本{a}元，销售总收入{b}元，净利润几元？亏损时用负数。", b-a,
                           f"收入减成本为{b}-{a}={b-a}", f"{b}-{a}")
        elif skill == "stock":
            sent = r.randint(1, a+b)
            return Problem(f"库存{a}件，补{b}件后发出{sent}件，还剩几件？", a+b-sent,
                           f"{a}+{b}={a+b}，{a+b}-{sent}={a+b-sent}", f"{a}+{b}-{sent}")
        elif skill == "equation":
            target = b * a + d
            return Problem(f"解方程{b}x+{d}={target}，求x。", a,
                           f"{target}-{d}={target-d}，{target-d}÷{b}={a}", f"({target}-{d})//{b}")
        elif skill == "word":
            name, = c.names(1)
            return Problem(f"{name}有{a}盒彩笔，每盒有{b}支，共几支？", a*b, f"{a}×{b}={a*b}", f"{a}*{b}")
        else:
            coupons = r.randint(1, (a+b)*d)
            return Problem(f"一批{a}张，另一批{b}张，票价均为{d}元，整单优惠{coupons}元，实际付几元？",
                           (a+b)*d-coupons, f"共{a+b}张，原价{a+b}×{d}={(a+b)*d}，减{coupons}元",
                           f"({a}+{b})*{d}-{coupons}")
        return Problem(f"计算{expr}。", value, f"{expr}={value}", expr)
    if skill == "decimal":
        x, y = fixed(Decimal(a)/100), fixed(Decimal(b)/100)
        return Problem(f"{x}+{y}等于几？保留两位小数。", fixed(Decimal(a+b)/100), f"按百分之一为单位，{a}+{b}={a+b}")
    if skill == "fraction":
        value = Fraction(a, d) + Fraction(b, a)
        return Problem(f"{a}/{d}+{b}/{a}等于几？用最简分数，分母为1时写整数。",
                       value, f"通分后为{a*a+b*d}/{a*d}，再约分")
    if skill in ("percent", "discount"):
        rate = r.randint(1, 99)
        verb = f"原价{a}元，降价{rate}%后卖多少元？" if skill == "discount" else f"{a}的{rate}%是多少？"
        paid = 100-rate if skill == "discount" else rate
        return Problem(verb + "按四舍五入保留两位小数。", fixed(Decimal(a*paid)/100),
                       f"{a}×{paid}/100={a*paid}/100")
    if skill == "compare":
        return Problem(f"{a}和{b}中较小的数是什么？", min(a,b), f"{min(a,b)}<{max(a,b)}")
    if skill == "time":
        start = r.randrange(24*60)
        end = (start+a) % 1440
        return Problem(f"{start//60:02d}:{start%60:02d}再过{a}分钟是几点？只需24时制HH:MM，忽略日期。",
                       f"{end//60:02d}:{end%60:02d}", f"从零时起算，({start}+{a})除以1440余{end}分钟")
    if skill == "date":
        start = date(2020, 1, 1) + timedelta(days=r.randrange(3600))
        days = r.randint(1, 366*c.level)
        end = start + timedelta(days=days)
        return Problem(f"公历{start}的{days}天后是哪天？按YYYY-MM-DD作答。",
                       end, f"起始日不计入，序日{start.toordinal()}加{days}为{end.toordinal()}")
    vals = [a,b,d] + [r.randint(c.min_value, c.max_value) for _ in range(2*(c.level-1))]
    r.shuffle(vals)
    ordered = sorted(vals)
    if skill == "mean":
        return Problem(f"求{vals}的算术平均值，四舍五入保留两位小数。", fixed(Decimal(sum(vals))/len(vals)),
                       f"合计{sum(vals)}，共{len(vals)}项，计算{sum(vals)}/{len(vals)}")
    label, pos = {"maximum": ("最大值", -1), "minimum": ("最小值", 0), "median": ("中位数", len(vals)//2)}[skill]
    return Problem(f"{vals}的{label}是多少？", ordered[pos], f"从小到大排列为{ordered}，取{label}")


def arithmetic(c, output_format):
    views = output_format if isinstance(output_format, tuple) else (output_format,)
    skill = c.variant(TOOL_SKILLS if "tool" in views else SKILLS)
    with localcontext() as ctx:
        ctx.prec = 48
        p = problem(c, skill)
    if output_format == "mixed":
        views = (c.rng.choice(VIEWS if p.expression else VIEWS[:-1]),)
    return [_render(c, skill, p, view) for view in views]


def _render(c, skill, p, output_format):
    result = str(p.result)
    question = p.question + "答案不加单位。"
    if output_format == "tool":
        computed = use_calculator(p.expression)
        if type(computed) is not int or computed != p.result:
            raise ValueError("Calculator observation does not match the integer reference")
        prompt = question + "先调用计算器，最后只写答案。"
        row = c.row(skill, prompt, result, "review")
        row["messages"][-1]["content"] = [
            {"type": "python", "text": p.expression},
            {"type": "python_output", "text": str(computed)},
            {"type": "text", "text": result},
        ]
    elif output_format == "json":
        row = c.row(skill, question + "只返回JSON对象，唯一键answer的值为字符串。",
                    dump({"answer": result}), "json")
    elif output_format == "steps":
        row = c.row(skill, question + "先写简短计算过程，再另起一行给出答案。",
                    f"{p.trace}。\n答案：{result}", "review")
    else:
        row = c.row(skill, question + "不用工具，只写答案。", result)
    row.update(answer=result, question=p.question, steps=[p.trace], output_format=output_format)
    return row

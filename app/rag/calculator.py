"""安全计算器：供模型通过工具调用完成增长率、差额、占比等计算，避免模型心算出错。"""
import ast
import math
import operator
import re

from app.finance.normalize import to_halfwidth


def _growth(new, old):
    return (new / old - 1) * 100


def _cagr(end, start, years):
    return ((end / start) ** (1 / years) - 1) * 100


FUNCS = {
    'growth': _growth, 'cagr': _cagr, 'ratio': lambda part, total: part / total * 100,
    'sum': lambda *a: sum(a), 'avg': lambda *a: sum(a) / len(a), 'round': round, 'abs': abs,
    'min': min, 'max': max, 'sqrt': math.sqrt, 'log': math.log,
}
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}

TOOL_SPEC = {
    'type': 'function',
    'function': {
        'name': 'calculate',
        'description': ('精确计算数学表达式。支持 + - * / ** 和括号，以及函数：growth(本期, 上期) 返回增长率(%)，'
                        'cagr(期末值, 期初值, 年数) 返回复合增长率(%)，ratio(部分, 总体) 返回占比(%)，'
                        'sum(...)、avg(...)、round(x, n)、abs、min、max。数字可带千分位逗号。'),
        'parameters': {
            'type': 'object',
            'properties': {
                'expression': {'type': 'string', 'description': '例如 growth(3856742315.62, 3120456789.10)'},
                'purpose': {'type': 'string', 'description': '这一步计算的目的'},
            },
            'required': ['expression'],
        },
    },
}


class CalcError(ValueError):
    pass


def _prepare(expr):
    s = to_halfwidth(expr or '').strip()
    s = s.replace('×', '*').replace('÷', '/').replace('^', '**').replace('−', '-')
    s = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', s)
    s = re.sub(r'(\d+(?:\.\d+)?)\s*%', r'(\1/100)', s)
    return s


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise CalcError('指数过大')
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS and not node.keywords:
        return FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise CalcError(f'不支持的表达式成分：{type(node).__name__}')


def evaluate(expr):
    prepared = _prepare(expr)
    if len(prepared) > 500:
        raise CalcError('表达式过长')
    try:
        tree = ast.parse(prepared, mode='eval')
        value = float(_eval(tree))
    except CalcError:
        raise
    except ZeroDivisionError as exc:
        raise CalcError('除数为 0') from exc
    except Exception as exc:
        raise CalcError(f'无法计算：{exc}') from exc
    if math.isnan(value) or math.isinf(value):
        raise CalcError('结果不是有限数')
    return value


def format_result(value):
    if abs(value) >= 1e4:
        return f'{value:,.2f}'
    return f'{value:.6f}'.rstrip('0').rstrip('.')

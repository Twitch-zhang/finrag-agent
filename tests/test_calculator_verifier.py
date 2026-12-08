import pytest

from app.rag.calculator import CalcError, evaluate, format_result
from app.rag.verifier import check_citations, verify_answer


def test_calculator_functions():
    assert evaluate('growth(3,856,742,315.62, 3,120,456,789.10)') == pytest.approx(23.5954, abs=1e-4)
    assert evaluate('cagr(38.57, 25.40, 2)') == pytest.approx(23.2276, abs=1e-3)
    assert evaluate('ratio(216782.45, 385674.23)') == pytest.approx(56.2087, abs=1e-4)
    assert evaluate('（1+2）×3') == 9
    assert evaluate('50%*10') == 5
    assert format_result(3856742315.62) == '3,856,742,315.62'


@pytest.mark.parametrize('expr', ['__import__("os").system("ls")', 'open("x")', '9**9**9', '1/0', 'a+1',
                                  '().__class__', 'x' * 600])
def test_calculator_rejects_unsafe(expr):
    with pytest.raises(CalcError):
        evaluate(expr)


def test_verifier_accepts_unit_conversion_and_rounding():
    sources = ['营业收入 3,856,742,315.62 元，同比增长 23.60%']
    result = verify_answer('营业收入约38.57亿元[1]（385,674.23万元），同比增长23.6%。', sources)
    assert result['unverified'] == []
    assert result['checked'] >= 3


def test_verifier_flags_made_up_numbers():
    result = verify_answer('营业收入为45.10亿元[1]', ['营业收入 3,856,742,315.62 元'])
    assert result['unverified'] == ['45.10亿元']


def test_verifier_accepts_calculated_values():
    result = verify_answer('经计算，复合增长率为23.23%', ['营业收入 38.57 亿元'], [23.226])
    assert result['unverified'] == []


def test_citations():
    assert check_citations('A[1]，B[2][5]', 3) == ([1, 2, 5], [5])

from datetime import date

import pytest

from engine.breakeven import NoBreakevenError, breakeven_relative, breakeven_vs_cash
from engine.decompose import cash_return, total_return

S, H = date(2026, 11, 27), date(2027, 2, 27)


@pytest.mark.parametrize("s3", [-25.0, 0.0, 25.0])
def test_relative(ktb3, ktb10, curve, s3):
    be = breakeven_relative(ktb3, 0.0305, ktb10, 0.0330, S, H, curve, short_shock_bp=s3)
    r3 = total_return(ktb3, 0.0305, S, H, curve, s3 / 1e4)
    r10 = total_return(ktb10, 0.0330, S, H, curve, be / 1e4)
    assert abs(r10 - r3) < 1e-12
    # 장기물 충격이 손익분기보다 크면 단기물 우위
    assert total_return(ktb10, 0.0330, S, H, curve, (be + 1) / 1e4) < r3


@pytest.mark.parametrize("name,y", [("ktb3", 0.0305), ("ktb10", 0.0330)])
def test_vs_cash(name, y, curve, request):
    b = request.getfixturevalue(name)
    be = breakeven_vs_cash(b, y, S, H, curve, 0.032)
    assert abs(total_return(b, y, S, H, curve, be / 1e4) - cash_return(0.032, S, H, 365)) < 1e-12


def test_no_root(ktb3, ktb10, curve):
    with pytest.raises(NoBreakevenError):
        breakeven_relative(ktb3, 0.0305, ktb10, 0.0330, S, H, curve, bracket_bp=(-1.0, 1.0), short_shock_bp=200)

"""엣지케이스: 보유 중 이표 유/무, 만기 임박, 이표일 결제."""

from datetime import date

import pytest

from engine.bond import FixedRateBond
from engine.breakeven import NoBreakevenError, breakeven_vs_cash
from engine.decompose import decompose

S, H = date(2026, 11, 27), date(2027, 2, 27)


def _identity(d):
    return d.carry + d.rolldown + d.rate_change - (d.coupons + d.p_sell - d.p_buy) / d.p_buy


def test_coupon_inside_horizon(ktb10, curve):
    # KTB10Y 이표일 12/10 → 보유기간 안
    assert [c for c, _ in ktb10.cashflows_between(S, H)] == [date(2026, 12, 10)]
    d = decompose(ktb10, 0.033, S, H, curve, 0.001, 0.03)
    assert d.coupons == pytest.approx(1.625)
    assert abs(_identity(d)) < 1e-10


def test_no_coupon_inside_horizon(ktb3, curve):
    # KTB3Y 이표일 3/10 → 보유기간 밖
    assert ktb3.cashflows_between(S, H) == []
    d = decompose(ktb3, 0.0305, S, H, curve, 0.001, 0.03)
    assert d.coupons == 0.0
    assert abs(_identity(d)) < 1e-10


def test_carry_without_coupon_is_accretion(ktb3, curve):
    # 이표 없고 수익률 유지 → 캐리 = (1+y/2)^(Δw) − 1
    d = decompose(ktb3, 0.0305, S, H, curve, 0.0, 0.03)
    dw = 92 / 181  # 직전 9/10, 다음 3/10(181일), 92일 경과
    assert d.carry == pytest.approx((1 + 0.0305 / 2) ** dw - 1, abs=1e-14)


def test_matures_within_horizon(curve):
    b = FixedRateBond("NEAR", date(2023, 12, 10), date(2026, 12, 10), 0.03)  # 13일 후 만기
    d = decompose(b, 0.032, S, H, curve, 0.005, 0.03)
    assert d.p_sell == 0.0 and d.rolldown == 0.0 and d.rate_change == 0.0
    assert d.coupons == pytest.approx(101.5)
    assert d.total == pytest.approx(101.5 / d.p_buy - 1, abs=1e-15)
    with pytest.raises(NoBreakevenError):  # 충격에 무관 → 손익분기 없음
        breakeven_vs_cash(b, 0.032, S, H, curve, 0.03)


def test_matures_just_after_horizon(curve):
    b = FixedRateBond("NEAR2", date(2024, 3, 10), date(2027, 3, 10), 0.03)  # 종료 후 11일
    d = decompose(b, 0.032, S, H, curve, 0.0025, 0.03)
    assert d.p_sell > 0 and abs(_identity(d)) < 1e-10
    assert abs(d.rate_change) < 0.0025 * 11 / 365 * 1.1  # 듀레이션 ≈ 11일


def test_settle_on_coupon_date(ktb10, curve):
    s = date(2026, 12, 10)  # 당일 이표는 매입자에게 없음
    assert ktb10.accrued(s) == 0.0
    d = decompose(ktb10, 0.033, s, date(2027, 3, 10), curve, 0.0, 0.03)
    assert d.coupons == 0.0 and abs(_identity(d)) < 1e-10

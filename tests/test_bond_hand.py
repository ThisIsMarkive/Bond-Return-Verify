"""손계산 예제: 만기 1년, 표면 4%, 연 2회 이표, 수익률 5%."""

from datetime import date

import pytest

from engine.bond import FixedRateBond, add_months

B = FixedRateBond("H1Y", date(2026, 1, 15), date(2027, 1, 15), 0.04)
Y = 0.05


def test_schedule():
    assert B.schedule() == [date(2026, 1, 15), date(2026, 7, 15), date(2027, 1, 15)]
    assert B.cashflows_after(date(2026, 1, 15)) == [(date(2026, 7, 15), 2.0), (date(2027, 1, 15), 102.0)]


def test_price_on_issue_date():
    # 결제일 = 이표일: w = 1
    expected = 2 / 1.025 + 102 / 1.025**2
    assert B.dirty_price(Y, date(2026, 1, 15)) == pytest.approx(expected, abs=1e-12)
    assert B.accrued(date(2026, 1, 15)) == 0.0
    assert B.dirty_price(Y, date(2026, 1, 15)) == pytest.approx(99.0362879238549, abs=1e-10)  # 1.9512195122 + 97.0850684116


def test_price_mid_period():
    # 2026-04-15 결제: 직전 1/15, 다음 7/15. 경과 90일, 기간 181일, w = 91/181
    s = date(2026, 4, 15)
    w = 91 / 181
    expected_dirty = 2 / 1.025**w + 102 / 1.025 ** (1 + w)
    expected_ai = 2 * 90 / 181
    assert B.dirty_price(Y, s) == pytest.approx(expected_dirty, abs=1e-12)
    assert B.accrued(s) == pytest.approx(expected_ai, abs=1e-12)
    assert B.clean_price(Y, s) == pytest.approx(expected_dirty - expected_ai, abs=1e-12)


def test_price_last_period():
    s = date(2026, 10, 15)  # 직전 7/15, 다음 1/15: 경과 92일, 기간 184일
    w = 92 / 184
    assert B.dirty_price(Y, s) == pytest.approx(102 / 1.025**w, abs=1e-12)
    assert B.accrued(s) == pytest.approx(2 * 92 / 184, abs=1e-12)


def test_par_bond():
    # 이표일 결제·수익률 = 표면금리 → 가격 100
    assert B.dirty_price(0.04, date(2026, 1, 15)) == pytest.approx(100.0, abs=1e-12)


@pytest.mark.parametrize("y", [-0.005, 0.0, 0.031, 0.08])
@pytest.mark.parametrize("s", [date(2026, 1, 15), date(2026, 3, 3), date(2026, 12, 31)])
def test_yield_roundtrip(y, s):
    p = B.clean_price(y, s)
    assert B.yield_from_price(p, s) == pytest.approx(y, abs=1e-12)


def test_after_maturity_price_zero():
    assert B.dirty_price(Y, date(2027, 1, 15)) == 0.0


def test_irregular_issue_rejected():
    with pytest.raises(ValueError):
        FixedRateBond("X", date(2026, 2, 1), date(2027, 1, 15), 0.04)


def test_add_months_month_end():
    assert add_months(date(2026, 8, 31), -6) == date(2026, 2, 28)

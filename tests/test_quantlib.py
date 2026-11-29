"""QuantLib FixedRateBond 대조.

동일 관례: NullCalendar, Unadjusted, 만기 역산(Backward), ActualActual(ISMA),
Compounded Semiannual, 결제일 0일. 허용오차: 가격 1e-8 (액면 100).
"""

from datetime import date

import pytest

ql = pytest.importorskip("QuantLib")

from engine.bond import FixedRateBond

TOL = 1e-8


def qd(d: date) -> "ql.Date":
    return ql.Date(d.day, d.month, d.year)


def ql_prices(b: FixedRateBond, y: float, settle: date) -> tuple[float, float, float]:
    ql.Settings.instance().evaluationDate = qd(settle)
    sched = ql.Schedule(
        qd(b.issue_date), qd(b.maturity), ql.Period(ql.Semiannual), ql.NullCalendar(),
        ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False,
    )
    dc = ql.ActualActual(ql.ActualActual.ISMA, sched)
    qb = ql.FixedRateBond(0, b.face, sched, [b.coupon], dc, ql.Unadjusted, b.face)
    clean = ql.BondFunctions.cleanPrice(qb, y, dc, ql.Compounded, ql.Semiannual, qd(settle))
    dirty = qb.dirtyPrice(y, dc, ql.Compounded, ql.Semiannual, qd(settle))
    ai = ql.BondFunctions.accruedAmount(qb, qd(settle))
    return clean, dirty, ai


BONDS = [
    FixedRateBond("KTB3Y", date(2026, 9, 10), date(2029, 9, 10), 0.0300),
    FixedRateBond("KTB10Y", date(2026, 6, 10), date(2036, 6, 10), 0.0325),
    FixedRateBond("H1Y", date(2026, 1, 15), date(2027, 1, 15), 0.04),
]
SETTLES = [date(2026, 11, 27), date(2026, 12, 10), date(2027, 2, 27)]


@pytest.mark.parametrize("b", BONDS, ids=lambda b: b.name)
@pytest.mark.parametrize("settle", SETTLES, ids=str)
@pytest.mark.parametrize("y", [0.01, 0.0305, 0.06])
def test_against_quantlib(b, settle, y):
    if settle >= b.maturity:
        pytest.skip("만기 이후")
    clean, dirty, ai = ql_prices(b, y, settle)
    assert b.accrued(settle) == pytest.approx(ai, abs=TOL)
    assert b.dirty_price(y, settle) == pytest.approx(dirty, abs=TOL)
    assert b.clean_price(y, settle) == pytest.approx(clean, abs=TOL)

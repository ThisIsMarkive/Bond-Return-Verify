from datetime import date

import pytest

from engine.curve import LinearCurve
from engine.decompose import decompose, decompose_table
from engine.scenario import Scenario, default_scenarios

SETTLE, HORIZON = date(2026, 11, 27), date(2027, 2, 27)
YIELDS = {"KTB3Y": 0.0305, "KTB10Y": 0.0330}


def test_sum_identity(ktb3, ktb10, curve):
    """carry + roll + rate = (C + P_sell − P_buy)/P_buy, 1e-10 이내."""
    scs = default_scenarios(["KTB3Y", "KTB10Y"], "KTB10Y") + [Scenario("곡선 스티프닝", {"KTB3Y": -10, "KTB10Y": 30})]
    df = decompose_table([ktb3, ktb10], YIELDS, SETTLE, HORIZON, curve, scs, 0.032)
    assert len(df) == 10
    direct = (df.coupons + df.p_sell - df.p_buy) / df.p_buy
    parts = df.carry + df.rolldown + df.rate_change
    assert (parts - direct).abs().max() < 1e-10
    assert (df.total - direct).abs().max() < 1e-10
    assert ((df.excess - (df.total - df.cash)).abs() < 1e-15).all()


def test_flat_curve_no_rolldown(ktb10):
    flat = LinearCurve([1, 10], [0.03, 0.03])
    d = decompose(ktb10, 0.0330, SETTLE, HORIZON, flat, 0.0, 0.03)
    assert d.rolldown == 0.0
    assert d.rate_change == 0.0
    assert d.y_roll == pytest.approx(0.0330, abs=1e-16)


def test_spread_preserved_in_rolldown(ktb10, curve):
    """y_roll = y0 + curve(T') − curve(T) (A1: 곡선 대비 스프레드 유지)."""
    d = decompose(ktb10, 0.0340, SETTLE, HORIZON, curve, 0.0, 0.03)
    t0, t1 = ktb10.time_to_maturity(SETTLE), ktb10.time_to_maturity(HORIZON)
    assert d.y_roll - 0.0340 == pytest.approx(curve.rate(t1) - curve.rate(t0), abs=1e-16)


def test_upward_curve_positive_rolldown(ktb10):
    up = LinearCurve([1, 10], [0.02, 0.04])
    assert decompose(ktb10, 0.035, SETTLE, HORIZON, up, 0.0, 0.03).rolldown > 0


def test_cash_and_sign(ktb3, curve):
    d_up = decompose(ktb3, 0.0305, SETTLE, HORIZON, curve, 0.0025, 0.032)
    d_dn = decompose(ktb3, 0.0305, SETTLE, HORIZON, curve, -0.0025, 0.032)
    assert d_up.rate_change < 0 < d_dn.rate_change
    assert d_up.cash == pytest.approx(0.032 * 92 / 365, abs=1e-16)


def test_missing_shock_raises(ktb3, curve):
    with pytest.raises(KeyError):
        decompose_table([ktb3], {"KTB3Y": 0.03}, SETTLE, HORIZON, curve, [Scenario("x", {"KTB10Y": 1})], 0.03)

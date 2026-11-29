"""T-04 구성요소: 일별 평가, 무이표곡선 가격·파 수익률, TP 시나리오, 전 과정 시연."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from acm.model import estimate_acm
from acm.scenarios import tp_change_shocks, tp_scenarios
from engine.bond import FixedRateBond
from engine.conventions import US_DEFAULT
from engine.curve import par_yield, price_from_zero


def flat(z):
    return lambda t: np.full_like(np.atleast_1d(np.asarray(t, dtype=float)), z)


def test_par_yield_flat():
    z = 0.04
    assert par_yield(flat(z), 10) == pytest.approx(2 * (np.exp(z / 2) - 1), abs=1e-14)


def test_price_from_zero_consistent_yield():
    """평탄 연속복리 z → 반기 복리 수익률 ≈ 2(e^{z/2} − 1). 일수 기준 차이(ACT/365.25 vs 이표기간)만 남는다."""
    b = FixedRateBond("T", date(2026, 11, 15), date(2036, 11, 15), 0.045, convention=US_DEFAULT)
    s = date(2026, 11, 20)
    y = b.yield_from_price(price_from_zero(b, s, flat(0.045)), s, clean=False)
    assert y == pytest.approx(2 * (np.exp(0.045 / 2) - 1), abs=0.5e-4)


def test_tp_shocks():
    now = pd.Series({36: 0.0010, 120: 0.0060})
    ref = pd.Series({36: -0.0005, 120: 0.0050})
    m = {"A": 36, "B": 120}
    assert tp_change_shocks(now, ref, m) == pytest.approx({"A": -15.0, "B": -10.0})
    assert tp_change_shocks(now, ref, m, -1.0) == pytest.approx({"A": 15.0, "B": 10.0})
    scs = tp_scenarios(now, ref, m, "ref")
    assert [s.shocks_bp["B"] for s in scs] == pytest.approx([-10.0, -5.0, 10.0])


def test_evaluate_reproduces_in_sample():
    from tests.test_acm_model import _simulate

    y, _, _ = _simulate(T=600)
    r = estimate_acm(y, n_factors=3)
    fit, rn, tp = r.evaluate(y.iloc[[10, 200]])
    np.testing.assert_allclose(tp.to_numpy(), r.term_premium.iloc[[10, 200]].to_numpy(), atol=1e-15)
    np.testing.assert_allclose(fit.to_numpy(), r.fitted.iloc[[10, 200]].to_numpy(), atol=1e-15)


RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "us"


@pytest.mark.skipif(not (RAW / "feds200628.csv").exists() or not (RAW / "ACMTermPremium.xls").exists(), reason="원자료 없음")
def test_demo_end_to_end():
    from examples.us_demo import run

    r = run()
    df = r.table
    parts = df.carry + df.rolldown + df.rate_change
    assert (parts - (df.coupons + df.p_sell - df.p_buy) / df.p_buy).abs().max() < 1e-10
    # 지표물은 파 근처
    for b in r.bonds:
        assert abs(b.clean_price(r.yields[b.name], r.settle) - 100) < 1.5
    # TP 되돌림 충격 = −(TP 변화)
    full = df[df.scenario.str.contains("되돌림") & ~df.scenario.str.contains("50%")].set_index("bond").shock_bp
    chg = (r.tp.iloc[0] - r.tp.iloc[1]) * 1e4
    assert full["UST10Y"] == pytest.approx(-chg["UST10Y"], abs=1e-9)
    # 손익분기 정의
    assert r.be_by_scenario_bp and all(np.isfinite(list(r.be_by_scenario_bp.values())))

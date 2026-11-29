from pathlib import Path

import numpy as np
import pytest

from loaders.acm_nyfed import DEFAULT_PATH, read_acm, term_premium

pytestmark = pytest.mark.skipif(not Path(DEFAULT_PATH).exists(), reason="data/raw/us/ACMTermPremium.xls 없음")


@pytest.mark.parametrize("freq", ["monthly", "daily"])
def test_structure(freq):
    acm = read_acm(freq=freq)
    assert set(acm.columns.get_level_values("kind")) == {"yield", "term_premium", "risk_neutral"}
    assert sorted(set(acm.columns.get_level_values("maturity_years"))) == list(range(1, 11))
    assert acm.index.is_monotonic_increasing and not acm.index.has_duplicates
    assert acm.notna().all().all()


@pytest.mark.parametrize("freq", ["monthly", "daily"])
def test_identity_yield_eq_rn_plus_tp(freq):
    """적합금리 = 위험중립금리 + 기간프리미엄 (공시 반올림 수준)."""
    acm = read_acm(freq=freq)
    gap = acm["yield"] - acm["risk_neutral"] - acm["term_premium"]
    assert np.abs(gap.to_numpy()).max() < 1e-6


def test_units_decimal():
    tp = term_premium(read_acm(), 10)
    assert tp.abs().max() < 0.06  # 소수 단위(6% 미만)


GSW = Path(DEFAULT_PATH).with_name("feds200628.csv")


@pytest.mark.skipif(not GSW.exists(), reason="feds200628.csv 없음")
def test_month_end_dates_match_nyfed():
    """GSW 월말 표본 날짜 = 뉴욕연은 ACM 월별 날짜(785개월 전부)."""
    from loaders.gsw import read_gsw, zero_curve_monthly

    z = zero_curve_monthly(read_gsw(GSW))
    acm = read_acm()
    assert z.index.equals(acm.index)

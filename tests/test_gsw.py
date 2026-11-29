"""GSW 로더: 수식 단위 테스트 + 원자료 재계산 대조(원자료 없으면 skip)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loaders.gsw import DEFAULT_PATH, PARAMS, month_end_sample, nss_zero, read_gsw, zero_curve_monthly


def _p(**kw) -> pd.DataFrame:
    base = dict(BETA0=4.0, BETA1=-1.0, BETA2=2.0, BETA3=1.0, TAU1=1.5, TAU2=10.0)
    base.update(kw)
    return pd.DataFrame([base])


def test_nss_limits():
    p = _p()
    short, long = nss_zero(p, np.array([1e-8, 1e6]))[0]
    assert short == pytest.approx(4.0 - 1.0, abs=1e-6)  # n→0: β0+β1
    assert long == pytest.approx(4.0, abs=1e-4)  # n→∞: β0


def test_nss_hand_value():
    p = _p()
    n = 5.0
    x1, x2 = n / 1.5, n / 10.0
    l1, l2 = (1 - np.exp(-x1)) / x1, (1 - np.exp(-x2)) / x2
    expected = 4 - l1 + 2 * (l1 - np.exp(-x1)) + (l2 - np.exp(-x2))
    assert nss_zero(p, np.array([n]))[0, 0] == pytest.approx(expected, abs=1e-14)


def test_ns_sentinel():
    p = _p(BETA3=0.0, TAU2=-999.99)
    q = _p(BETA3=0.0, TAU2=10.0)
    np.testing.assert_allclose(nss_zero(p, np.array([1, 10])), nss_zero(q, np.array([1, 10])), atol=1e-14)
    with pytest.raises(ValueError):
        nss_zero(_p(BETA3=0.5, TAU2=-999.99), np.array([1.0]))


def _frame(dates, nan_dates=()):
    idx = pd.DatetimeIndex(pd.to_datetime(dates), name="Date")
    df = pd.concat([_p()] * len(idx), ignore_index=True)
    df.index = idx
    for c in [f"SVENY{k:02d}" for k in range(1, 31)]:
        df[c] = 1.0 if c <= "SVENY05" else np.nan
    df.loc[pd.to_datetime(list(nan_dates)), PARAMS] = np.nan
    return df


def test_month_end_rules():
    df = _frame(
        ["2026-09-29", "2026-09-30", "2026-10-29", "2026-10-30", "2026-11-19", "2026-11-20"],
        nan_dates=["2026-09-30"],
    )
    me = month_end_sample(df)
    # 9/30 결측 → 9/29 채택, 10/30(금, 마지막 영업일) 채택, 11월은 미완성 → 제외
    assert list(me.index.date.astype(str)) == ["2026-09-29", "2026-10-30"]


def test_month_end_keeps_complete_final_month():
    me = month_end_sample(_frame(["2026-10-29", "2026-10-30"]))
    assert len(me) == 1


def test_zero_curve_mask():
    z = zero_curve_monthly(_frame(["2026-10-30"]), max_months=120)
    assert z.shape == (1, 120)
    assert z.loc[:, :60].notna().all().all() and z.loc[:, 61:].isna().all().all()
    z2 = zero_curve_monthly(_frame(["2026-10-30"]), mask_beyond_published=False)
    assert z2.notna().all().all()
    assert z2.iloc[0, 59] == pytest.approx(nss_zero(_p(), np.array([5.0]))[0, 0] / 100, abs=1e-15)


raw = pytest.mark.skipif(not Path(DEFAULT_PATH).exists(), reason="data/raw/us/feds200628.csv 없음")


@raw
def test_recompute_published_sveny():
    """공시 SVENY(소수 4자리, %)와 파라미터 재계산 대조.

    기준: 99% 이상 칸이 반올림 오차(0.5e-4%) 이내, 전 칸 0.05bp(5e-4%) 이내.
    """
    df = read_gsw()
    v = df.dropna(subset=PARAMS)
    cols = [f"SVENY{k:02d}" for k in range(1, 31)]
    pub = v[cols].to_numpy()
    d = np.abs(nss_zero(v, np.arange(1, 31)) - pub)[np.isfinite(pub)]
    assert d.size > 300_000
    assert np.mean(d <= 0.5e-4 + 1e-9) > 0.99
    assert d.max() < 5e-4


@raw
def test_monthly_panel_real():
    z = zero_curve_monthly(read_gsw())
    assert z.shape[1] == 120
    assert z.index.is_monotonic_increasing
    assert z.index.to_period("M").is_unique
    full = z.dropna()
    assert full.index[0] == pd.Timestamp("1971-08-31")  # 10년 공시 시작 월
    # 1년 이상은 공시 범위 안: 양수·20% 미만
    assert ((full.loc[:, 12:] > 0) & (full.loc[:, 12:] < 0.2)).all().all()
    # 1년 미만은 공시 최단 만기(1년) 밖 외삽 — 1973년에 −2.9%까지 내려감(README 한계 참고)
    assert (full.loc[:, :11] > -0.05).all().all()

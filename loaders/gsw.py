"""연준 GSW(Gürkaynak·Sack·Wright 2007) 무이표곡선 로더.

원자료: feds200628.csv (data/raw/us/). 파라미터 BETA0~3, TAU1~2는 % 단위.

NSS 무이표금리(연속복리, 만기 n년):
    y(n) = β0 + β1·L(n/τ1) + β2·[L(n/τ1) − e^{−n/τ1}] + β3·[L(n/τ2) − e^{−n/τ2}],
    L(x) = (1 − e^{−x}) / x
1980년 이전은 NS(β3 = 0, TAU2 = −999.99)이며 β3 항을 0으로 둔다.

처리 규칙
- 파라미터가 비어 있는 날(휴장일)은 버린다.
- 월말 표본 = 각 달의 마지막 관측일. 마지막 달은 그 달의 마지막 영업일(월~금) 이전에
  자료가 끝나면 미완성으로 보고 제외한다.
- 공시 SVENY가 없는 만기(그날 곡선 추정에 쓰인 최장 만기를 넘는 구간)는 기본적으로 NaN으로 둔다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PARAMS = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
NS_TAU2_SENTINEL = -999.99
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "us" / "feds200628.csv"


def read_gsw(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """feds200628.csv를 읽는다. 인덱스 Date, 값은 원자료 단위(%) 그대로."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        skip = next(i for i, line in enumerate(fh) if line.startswith("Date,"))
    df = pd.read_csv(path, skiprows=skip, na_values=["NA"], index_col="Date", parse_dates=["Date"])
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("Date가 정렬되어 있지 않거나 중복이 있다")
    missing = [c for c in PARAMS if c not in df.columns]
    if missing:
        raise ValueError(f"파라미터 열이 없다: {missing}")
    return df


def nss_zero(params: pd.DataFrame, maturities_years: np.ndarray) -> np.ndarray:
    """NSS 무이표금리(%, 연속복리). 반환 shape = (날짜 수, 만기 수)."""
    n = np.asarray(maturities_years, dtype=float)[None, :]
    if np.any(n <= 0):
        raise ValueError("만기는 양수여야 한다")
    b0, b1, b2, b3, t1, t2 = (params[c].to_numpy(dtype=float)[:, None] for c in PARAMS)
    ns_only = t2 == NS_TAU2_SENTINEL
    if np.any(ns_only & (b3 != 0)):
        raise ValueError("TAU2가 −999.99인데 BETA3가 0이 아니다")
    x1 = n / t1
    l1 = -np.expm1(-x1) / x1
    t2_safe = np.where(ns_only, 1.0, t2)
    x2 = n / t2_safe
    l2 = -np.expm1(-x2) / x2
    term3 = np.where(ns_only, 0.0, b3 * (l2 - np.exp(-x2)))
    return b0 + b1 * l1 + b2 * (l1 - np.exp(-x1)) + term3


def published_max_maturity(df: pd.DataFrame) -> pd.Series:
    """날짜별 공시 SVENY가 있는 최장 만기(년). 없으면 0."""
    cols = [f"SVENY{k:02d}" for k in range(1, 31)]
    avail = df[cols].notna().to_numpy()
    # 공시 만기는 1년부터 연속(중간 결측 없음)이므로 개수 = 최장 만기
    return pd.Series(avail.sum(axis=1), index=df.index, name="max_maturity_years")


def month_end_sample(df: pd.DataFrame) -> pd.DataFrame:
    """파라미터가 있는 날 중 각 달의 마지막 관측일. 미완성 마지막 달은 제외."""
    valid = df.dropna(subset=PARAMS)
    last = valid.groupby(valid.index.to_period("M")).tail(1)
    final = last.index[-1]
    if final < final + pd.offsets.BMonthEnd(0):
        last = last.iloc[:-1]
    return last


def zero_curve_monthly(
    df: pd.DataFrame,
    max_months: int = 120,
    mask_beyond_published: bool = True,
) -> pd.DataFrame:
    """월말 1~max_months개월 연속복리 무이표금리(소수).

    Args:
        df: read_gsw 결과.
        max_months: 최장 만기(개월).
        mask_beyond_published: 공시 최장 만기를 넘는 만기는 NaN으로 둔다.

    Returns:
        인덱스 = 월말 관측일, 열 = 만기(개월, 1..max_months).
    """
    me = month_end_sample(df)
    months = np.arange(1, max_months + 1)
    z = nss_zero(me, months / 12.0) / 100.0
    out = pd.DataFrame(z, index=me.index, columns=pd.Index(months, name="months"))
    if mask_beyond_published:
        mx = published_max_maturity(me).to_numpy()[:, None]
        out = out.where(months[None, :] <= mx * 12)
    return out


def zero_curve_daily(df: pd.DataFrame, max_months: int = 120) -> pd.DataFrame:
    """일별(파라미터가 있는 날) 1~max_months개월 연속복리 무이표금리(소수), 마스킹 없음."""
    valid = df.dropna(subset=PARAMS)
    months = np.arange(1, max_months + 1)
    z = nss_zero(valid, months / 12.0) / 100.0
    return pd.DataFrame(z, index=valid.index, columns=pd.Index(months, name="months"))


def zero_rate_function(df: pd.DataFrame, day: pd.Timestamp | str):
    """해당일 NSS 무이표금리 함수 t(년) → 금리(소수, 연속복리)."""
    row = df.loc[[pd.Timestamp(day)], PARAMS]
    if row.isna().any(axis=None):
        raise ValueError(f"{day}: 파라미터 결측")

    def zero(t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return nss_zero(row, np.maximum(t, 1e-8))[0] / 100.0

    return zero

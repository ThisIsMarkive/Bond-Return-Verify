"""뉴욕연은 ACM 기간프리미엄 파일 파서.

원자료: ACMTermPremium.xls (data/raw/us/), 시트 'ACM Monthly', 'ACM Daily'.
열: ACMYxx(적합금리), ACMTPxx(기간프리미엄), ACMRNYxx(위험중립금리), xx = 1~10년, % 단위.
반환값은 소수 단위다.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "us" / "ACMTermPremium.xls"
SHEETS = {"monthly": "ACM Monthly", "daily": "ACM Daily"}
KINDS = {"ACMY": "yield", "ACMTP": "term_premium", "ACMRNY": "risk_neutral"}
_COL = re.compile(r"^(ACMY|ACMTP|ACMRNY)(\d{2})$")


def read_acm(path: str | Path = DEFAULT_PATH, freq: Literal["monthly", "daily"] = "monthly") -> pd.DataFrame:
    """ACM 시계열(소수). 열은 MultiIndex (kind, maturity_years).

    kind ∈ {yield, term_premium, risk_neutral}, maturity_years ∈ 1..10.
    """
    raw = pd.read_excel(path, sheet_name=SHEETS[freq])
    if "DATE" not in raw.columns:
        raise ValueError("DATE 열이 없다")
    idx = pd.to_datetime(raw["DATE"], format="%d-%b-%Y")
    cols, keep = [], []
    for c in raw.columns:
        m = _COL.match(str(c))
        if m:
            cols.append((KINDS[m.group(1)], int(m.group(2))))
            keep.append(c)
    out = raw[keep].astype(float) / 100.0
    out.index = pd.DatetimeIndex(idx, name="date")
    out.columns = pd.MultiIndex.from_tuples(cols, names=["kind", "maturity_years"])
    out = out.sort_index(axis=1)
    if not out.index.is_monotonic_increasing or out.index.has_duplicates:
        raise ValueError("날짜가 정렬되어 있지 않거나 중복이 있다")
    return out


def term_premium(acm: pd.DataFrame, maturity_years: int = 10) -> pd.Series:
    """만기별 기간프리미엄(소수)."""
    return acm[("term_premium", maturity_years)].rename(f"acm_tp_{maturity_years}y")

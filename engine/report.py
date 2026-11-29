"""출력 변환: 소수 → bp·%."""

from __future__ import annotations

import pandas as pd

BP_COLS = {
    "carry": "캐리(bp)",
    "rolldown": "롤다운(bp)",
    "rate_change": "금리변화(bp)",
    "total": "총수익(bp)",
    "excess": "현금대비(bp)",
}


def to_bp_table(df: pd.DataFrame) -> pd.DataFrame:
    """decompose_table 결과를 bp 표로 바꾼다(보유기간 수익률, 연환산 아님)."""
    out = df[["scenario", "bond", "shock_bp"]].rename(
        columns={"scenario": "시나리오", "bond": "채권", "shock_bp": "충격(bp)"}
    )
    for k, v in BP_COLS.items():
        out[v] = df[k] * 1e4
    return out


def pct(x: float, digits: int = 3) -> str:
    """소수 → '3.250%'."""
    return f"{x * 100:.{digits}f}%"

"""두 기간프리미엄 시계열 대조 지표."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Comparison:
    """a − b 대조 결과(bp)."""

    n: int
    start: pd.Timestamp
    end: pd.Timestamp
    corr: float
    rmse_bp: float
    mean_diff_bp: float
    max_abs_diff_bp: float
    max_diff_date: pd.Timestamp
    corr_diff1: float  # 월간 변화 상관

    def line(self, label: str) -> str:
        return (
            f"{label}: n={self.n} ({self.start:%Y-%m}~{self.end:%Y-%m}) 상관 {self.corr:.3f}, "
            f"변화 상관 {self.corr_diff1:.3f}, RMSE {self.rmse_bp:.1f}bp, 평균차 {self.mean_diff_bp:+.1f}bp, "
            f"최대 괴리 {self.max_abs_diff_bp:.1f}bp ({self.max_diff_date:%Y-%m})"
        )


def compare(a: pd.Series, b: pd.Series) -> Comparison:
    """공통 날짜에서 a(소수)와 b(소수)를 대조한다."""
    df = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(df) < 3:
        raise ValueError("공통 관측치가 부족하다")
    x, y = df.iloc[:, 0], df.iloc[:, 1]
    d = (x - y) * 1e4
    i = d.abs().idxmax()
    return Comparison(
        n=len(df),
        start=df.index[0],
        end=df.index[-1],
        corr=float(np.corrcoef(x, y)[0, 1]),
        rmse_bp=float(np.sqrt(np.mean(d**2))),
        mean_diff_bp=float(d.mean()),
        max_abs_diff_bp=float(d.abs().max()),
        max_diff_date=i,
        corr_diff1=float(np.corrcoef(x.diff().dropna(), y.diff().dropna())[0, 1]),
    )

"""수익률곡선 보간 인터페이스. MVP는 선형 보간."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Callable, Protocol, Sequence

import numpy as np

if TYPE_CHECKING:
    from .bond import FixedRateBond


class YieldCurve(Protocol):
    """잔존만기(연) → 수익률(소수)."""

    def rate(self, t: float) -> float: ...


class LinearCurve:
    """(만기, 금리) 점 사이 선형 보간, 양끝은 flat 외삽."""

    def __init__(self, tenors: Sequence[float], rates: Sequence[float]) -> None:
        t = np.asarray(tenors, dtype=float)
        r = np.asarray(rates, dtype=float)
        if t.ndim != 1 or t.shape != r.shape or len(t) < 1:
            raise ValueError("tenors와 rates는 같은 길이의 1차원 배열이어야 한다")
        if np.any(np.diff(t) <= 0):
            raise ValueError("tenors는 엄격히 증가해야 한다")
        self.tenors = t
        self.rates = r

    def rate(self, t: float) -> float:
        return float(np.interp(t, self.tenors, self.rates))


ZeroFn = Callable[[np.ndarray], np.ndarray]


def price_from_zero(bond: "FixedRateBond", settle: date, zero: ZeroFn, basis: float = 365.25) -> float:
    """연속복리 무이표곡선으로 할인한 dirty 가격. 시간은 (지급일 − 결제일)/basis 년."""
    cfs = bond.cashflows_after(settle)
    if not cfs:
        return 0.0
    t = np.array([(d - settle).days / basis for d, _ in cfs])
    a = np.array([x for _, x in cfs])
    return float(np.sum(a * np.exp(-zero(t) * t)))


def par_yield(zero: ZeroFn, tenor_years: float, frequency: int = 2) -> float:
    """무이표곡선에서 정규 이표 일정(이표일 결제) 파 수익률: f(1 − d_n) / Σ d_k."""
    n = max(int(round(tenor_years * frequency)), 1)
    t = np.arange(1, n + 1) / frequency
    d = np.exp(-zero(t) * t)
    return float(frequency * (1 - d[-1]) / d.sum())


def par_curve(zero: ZeroFn, tenors: Sequence[float], frequency: int = 2) -> LinearCurve:
    """파 수익률 곡선(선형 보간). 롤다운 계산용."""
    return LinearCurve(tenors, [par_yield(zero, t, frequency) for t in tenors])

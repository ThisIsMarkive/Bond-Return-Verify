"""수정듀레이션·컨벡서티(해석식, dirty 가격 기준).

P = Σ CF_k v^{t_k},  v = 1/(1+y/f),  t_k = 이표기간 단위 할인 지수
    수정듀레이션 = Σ t_k CF_k v^{t_k+1} / (f P)
    컨벡서티     = Σ t_k (t_k+1) CF_k v^{t_k+2} / (f² P)
"""

from __future__ import annotations

from datetime import date

from .bond import FixedRateBond


def modified_duration(bond: FixedRateBond, y: float, settle: date) -> float:
    """수정듀레이션(연). −(1/P) dP/dy."""
    f = bond.convention.frequency
    v = 1.0 / (1.0 + y / f)
    pts = bond.period_times(settle)
    p = sum(a * v**t for t, a in pts)
    return sum(t * a * v ** (t + 1) for t, a in pts) / (f * p)


def convexity(bond: FixedRateBond, y: float, settle: date) -> float:
    """컨벡서티(연²). (1/P) d²P/dy²."""
    f = bond.convention.frequency
    v = 1.0 / (1.0 + y / f)
    pts = bond.period_times(settle)
    p = sum(a * v**t for t, a in pts)
    return sum(t * (t + 1) * a * v ** (t + 2) for t, a in pts) / (f * f * p)

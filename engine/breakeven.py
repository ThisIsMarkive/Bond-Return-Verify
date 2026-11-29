"""손익분기 충격(bp): 총수익이 같아지는 수익률 충격을 brentq로 찾는다."""

from __future__ import annotations

from datetime import date
from typing import Callable

from scipy.optimize import brentq

from .bond import FixedRateBond
from .decompose import cash_return, total_return
from .curve import YieldCurve


class NoBreakevenError(ValueError):
    """탐색 구간 안에 손익분기 해가 없다."""


def _solve_bp(f: Callable[[float], float], bracket_bp: tuple[float, float]) -> float:
    lo, hi = bracket_bp
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        raise NoBreakevenError(f"구간 [{lo}, {hi}]bp에서 부호 변화가 없다 (f={flo:.3e}, {fhi:.3e})")
    return brentq(f, lo, hi, xtol=1e-12, rtol=1e-15, maxiter=500)


def breakeven_relative(
    short: FixedRateBond,
    y_short: float,
    long: FixedRateBond,
    y_long: float,
    settle: date,
    horizon: date,
    curve: YieldCurve,
    short_shock_bp: float = 0.0,
    bracket_bp: tuple[float, float] = (-500.0, 500.0),
) -> float:
    """단기물 충격을 고정했을 때 두 채권 총수익이 같아지는 장기물 충격(bp).

    장기물 충격이 이 값보다 크면(금리 더 상승) 단기물이 유리하다.
    """
    r_short = total_return(short, y_short, settle, horizon, curve, short_shock_bp / 1e4)
    return _solve_bp(
        lambda s: total_return(long, y_long, settle, horizon, curve, s / 1e4) - r_short, bracket_bp
    )


def breakeven_vs_cash(
    bond: FixedRateBond,
    y0: float,
    settle: date,
    horizon: date,
    curve: YieldCurve,
    cash_rate: float,
    bracket_bp: tuple[float, float] = (-500.0, 500.0),
) -> float:
    """채권 총수익이 현금 대안과 같아지는 충격(bp)."""
    cash = cash_return(cash_rate, settle, horizon, bond.convention.money_market_basis)
    return _solve_bp(lambda s: total_return(bond, y0, settle, horizon, curve, s / 1e4) - cash, bracket_bp)

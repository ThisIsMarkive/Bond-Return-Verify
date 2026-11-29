"""보유기간 수익 분해: 캐리 → 롤다운 → 금리변화.

기호(가격은 모두 dirty, 액면 100 기준)
    P0      = P(y0, settle)                       매입가격
    C       = settle < 지급일 ≤ horizon 현금흐름 합(재투자 없음)
    T, T'   = 오늘·종료 시점 잔존만기(연)
    y_roll  = y0 + [curve(T') − curve(T)]         곡선 대비 스프레드 유지
    y_h     = y_roll + Δ                           Δ = 시나리오 충격

    캐리      = [C + P(y0, h)      − P0] / P0
    롤다운    = [P(y_roll, h)      − P(y0, h)] / P0
    금리변화  = [P(y_h, h)         − P(y_roll, h)] / P0
    총수익    = [C + P(y_h, h)     − P0] / P0  (세 항의 합)

만기가 보유기간 안에 도래하면 종료 가격은 0이고 롤다운·금리변화는 0이다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Mapping, Sequence

import pandas as pd

from .bond import FixedRateBond
from .curve import YieldCurve
from .scenario import Scenario


@dataclass(frozen=True)
class Decomposition:
    """분해 결과. 수익률 항목은 보유기간 수익률(소수, 연환산 아님)."""

    carry: float
    rolldown: float
    rate_change: float
    total: float
    cash: float
    excess: float
    coupons: float
    p_buy: float
    p_sell: float
    y_roll: float
    y_end: float


def cash_return(rate: float, settle: date, horizon: date, basis: int) -> float:
    """현금 대안 보유기간 수익률(단리)."""
    return rate * (horizon - settle).days / basis


def decompose(
    bond: FixedRateBond,
    y0: float,
    settle: date,
    horizon: date,
    curve: YieldCurve,
    shock: float,
    cash_rate: float,
) -> Decomposition:
    """단일 채권·단일 충격(소수)의 보유수익 분해."""
    if horizon <= settle:
        raise ValueError("horizon은 settle 이후여야 한다")
    p0 = bond.dirty_price(y0, settle)
    coupons = sum(a for _, a in bond.cashflows_between(settle, horizon))
    if horizon >= bond.maturity:
        y_roll = y_end = float("nan")
        p_carry = p_roll = p_end = 0.0
    else:
        t0 = bond.time_to_maturity(settle)
        t1 = bond.time_to_maturity(horizon)
        y_roll = y0 + (curve.rate(t1) - curve.rate(t0))
        y_end = y_roll + shock
        p_carry = bond.dirty_price(y0, horizon)
        p_roll = bond.dirty_price(y_roll, horizon)
        p_end = bond.dirty_price(y_end, horizon)
    carry = (coupons + p_carry - p0) / p0
    roll = (p_roll - p_carry) / p0
    rate = (p_end - p_roll) / p0
    total = (coupons + p_end - p0) / p0
    cash = cash_return(cash_rate, settle, horizon, bond.convention.money_market_basis)
    return Decomposition(carry, roll, rate, total, cash, total - cash, coupons, p0, p_end, y_roll, y_end)


def total_return(
    bond: FixedRateBond, y0: float, settle: date, horizon: date, curve: YieldCurve, shock: float
) -> float:
    """총수익만 반환(손익분기 탐색용)."""
    return decompose(bond, y0, settle, horizon, curve, shock, 0.0).total


def decompose_table(
    bonds: Sequence[FixedRateBond],
    yields: Mapping[str, float],
    settle: date,
    horizon: date,
    curve: YieldCurve,
    scenarios: Sequence[Scenario],
    cash_rate: float,
) -> pd.DataFrame:
    """시나리오 × 채권 분해표(소수). 출력 변환은 report 모듈에서 한다."""
    rows = []
    for sc in scenarios:
        for b in bonds:
            d = decompose(b, yields[b.name], settle, horizon, curve, sc.shock(b.name), cash_rate)
            rows.append({"scenario": sc.name, "bond": b.name, "shock_bp": sc.shocks_bp[b.name], **asdict(d)})
    return pd.DataFrame(rows)

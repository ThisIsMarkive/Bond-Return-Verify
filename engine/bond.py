"""고정금리 이표채: 현금흐름, 수익률↔가격(dirty/clean), 경과이자.

가격식(복리 부분기간, Street/ICMA):
    dirty = Σ_k CF_k · v^(w + k - 1),   v = 1 / (1 + y/f)
    w = (다음 이표일 − 결제일) / (다음 이표일 − 직전 이표일)
결제일 당일 지급되는 현금흐름은 이미 지급된 것으로 보고 제외한다.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date

from scipy.optimize import brentq

from .conventions import KR_DEFAULT, PricingConvention


def add_months(d: date, months: int) -> date:
    """d에 months개월을 더한다. 해당 월에 같은 일이 없으면 말일로 맞춘다."""
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    day = min(d.day, calendar.monthrange(y, m)[1])
    return date(y, m, day)


@dataclass(frozen=True)
class FixedRateBond:
    """고정금리 이표채.

    Attributes:
        name: 식별자(시나리오 충격의 키로 쓰인다).
        issue_date: 발행일(이자 계산 시작일). 정규 이표일이어야 한다.
        maturity: 만기일.
        coupon: 표면금리(소수).
        face: 액면(기본 100).
        convention: 가격 관례.
    """

    name: str
    issue_date: date
    maturity: date
    coupon: float
    face: float = 100.0
    convention: PricingConvention = field(default=KR_DEFAULT)

    def __post_init__(self) -> None:
        if self.maturity <= self.issue_date:
            raise ValueError("만기가 발행일보다 빠르다")
        if self.issue_date not in self.schedule():
            raise ValueError(
                f"{self.name}: 발행일 {self.issue_date}이 정규 이표일이 아니다(MVP는 정규 기간만 지원)"
            )

    @property
    def months_per_period(self) -> int:
        return 12 // self.convention.frequency

    @property
    def coupon_amount(self) -> float:
        """1회 이표 금액."""
        return self.face * self.coupon / self.convention.frequency

    def schedule(self) -> list[date]:
        """만기에서 역산한 이표일 목록(발행일 이전 직전 이표일 포함, 오름차순)."""
        dates: list[date] = []
        k = 0
        while True:
            d = add_months(self.maturity, -k * self.months_per_period)
            dates.append(d)
            if d <= self.issue_date:
                break
            k += 1
        return sorted(dates)

    def _period(self, d: date) -> tuple[date, date]:
        """d가 속한 이표기간 (직전 이표일 ≤ d < 다음 이표일)."""
        if not (self.issue_date <= d < self.maturity):
            raise ValueError(f"{self.name}: {d}는 발행일~만기 전 구간 밖이다")
        sched = self.schedule()
        for prev, nxt in zip(sched[:-1], sched[1:]):
            if prev <= d < nxt:
                return prev, nxt
        raise AssertionError("unreachable")

    def cashflows_after(self, d: date) -> list[tuple[date, float]]:
        """d 이후(d 당일 제외) 지급되는 (지급일, 금액). 만기일에는 이표+원금."""
        out = []
        for c in self.schedule():
            if c <= d or c <= self.issue_date:
                continue
            amt = self.coupon_amount + (self.face if c == self.maturity else 0.0)
            out.append((c, amt))
        return out

    def cashflows_between(self, start: date, end: date) -> list[tuple[date, float]]:
        """start < 지급일 ≤ end 인 현금흐름."""
        return [(c, a) for c, a in self.cashflows_after(start) if c <= end]

    def accrued(self, settle: date) -> float:
        """경과이자(ACT/ACT ICMA)."""
        if settle >= self.maturity:
            return 0.0
        prev, nxt = self._period(settle)
        return self.coupon_amount * (settle - prev).days / (nxt - prev).days

    def period_times(self, settle: date) -> list[tuple[float, float]]:
        """(이표기간 단위 할인 지수 t_k = w + k − 1, 현금흐름) 목록."""
        if settle >= self.maturity:
            return []
        prev, nxt = self._period(settle)
        w = (nxt - settle).days / (nxt - prev).days
        return [(w + k, a) for k, (_, a) in enumerate(self.cashflows_after(settle))]

    def dirty_price(self, y: float, settle: date) -> float:
        """수익률 y(소수, 연 f회 복리)에서 dirty 가격. 만기 이후는 0."""
        f = self.convention.frequency
        base = 1.0 + y / f
        if base <= 0:
            raise ValueError(f"수익률이 너무 낮다: {y}")
        return sum(a * base ** (-t) for t, a in self.period_times(settle))

    def clean_price(self, y: float, settle: date) -> float:
        """clean 가격 = dirty − 경과이자."""
        return self.dirty_price(y, settle) - self.accrued(settle)

    def yield_from_price(self, price: float, settle: date, clean: bool = True) -> float:
        """가격에서 수익률을 역산한다(brentq, 구간 −50%~+100%)."""
        if settle >= self.maturity:
            raise ValueError("만기 이후에는 수익률을 정의할 수 없다")
        target = price + (self.accrued(settle) if clean else 0.0)
        return brentq(lambda y: self.dirty_price(y, settle) - target, -0.5, 1.0, xtol=1e-15, rtol=1e-15, maxiter=500)

    def time_to_maturity(self, d: date) -> float:
        """잔존만기(연, ACT/365F). 곡선 조회용."""
        return max((self.maturity - d).days, 0) / self.convention.curve_basis

"""가격·일수 관례 설정.

엔진은 국가 중립적으로 설계한다(D-003). 시장별 관례 차이는 이 설정으로 분리한다.

MVP 지원 범위
- 이표: 정규 이표기간(발행일이 만기에서 역산한 이표일과 일치), 영업일 조정 없음.
- 경과이자: ACT/ACT ICMA (경과일수 / 해당 이표기간 일수 × 이표).
- 부분기간 할인: 복리(Street/ICMA), 즉 (1 + y/f)^-(w + k).
  국내 민평식 단리 부분기간(다음 이표일까지 단리)은 T-05에서 추가한다.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PricingConvention:
    """채권 가격 관례.

    Attributes:
        frequency: 연 이표 횟수(기본 2).
        money_market_basis: 현금 대안 단리 일수 기준(한국 365, 미국 360).
        curve_basis: 곡선 조회용 잔존만기 연환산 일수 기준(ACT/365F).
    """

    frequency: int = 2
    money_market_basis: int = 365
    curve_basis: float = 365.0

    def __post_init__(self) -> None:
        if self.frequency not in (1, 2, 4, 12):
            raise ValueError(f"지원하지 않는 이표 횟수: {self.frequency}")
        if self.money_market_basis not in (360, 365):
            raise ValueError(f"지원하지 않는 현금 일수 기준: {self.money_market_basis}")


KR_DEFAULT = PricingConvention(frequency=2, money_market_basis=365)
US_DEFAULT = PricingConvention(frequency=2, money_market_basis=360)

"""기간프리미엄(TP) 변화 → 채권별 금리 충격 시나리오.

가정: 보유기간 동안 기대 단기금리 경로(위험중립 금리)는 그대로이고 TP만 움직인다.
채권 충격 = 해당 만기 TP 변화(bp). 만기는 보유 시작 시점 잔존만기에 가장 가까운 정수 개월을 쓴다.
"""

from __future__ import annotations

from typing import Mapping

import pandas as pd

from engine.scenario import Scenario


def tp_change_shocks(
    tp_now: pd.Series, tp_ref: pd.Series, bond_months: Mapping[str, int], fraction: float = 1.0
) -> dict[str, float]:
    """TP가 tp_ref 쪽으로 fraction만큼 움직일 때 채권별 충격(bp).

    fraction = 1이면 tp_ref 수준으로 완전 되돌림, −1이면 같은 폭만큼 반대 방향(변화 지속).

    Args:
        tp_now: 현재 만기별 TP(소수), 인덱스 = 개월.
        tp_ref: 기준 시점 만기별 TP(소수).
        bond_months: 채권 이름 → 만기(개월).
    """
    return {b: float((tp_ref[m] - tp_now[m]) * fraction * 1e4) for b, m in bond_months.items()}


def tp_scenarios(
    tp_now: pd.Series, tp_ref: pd.Series, bond_months: Mapping[str, int], ref_label: str
) -> list[Scenario]:
    """TP 되돌림(100%, 50%)과 변화 지속(같은 폭 추가) 시나리오."""
    return [
        Scenario(f"TP {ref_label} 수준 되돌림", tp_change_shocks(tp_now, tp_ref, bond_months, 1.0)),
        Scenario(f"TP 50% 되돌림", tp_change_shocks(tp_now, tp_ref, bond_months, 0.5)),
        Scenario(f"TP 같은 폭 추가 상승", tp_change_shocks(tp_now, tp_ref, bond_months, -1.0)),
    ]

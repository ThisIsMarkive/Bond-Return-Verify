"""금리 시나리오: 채권 이름별 충격(bp)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class Scenario:
    """채권 이름 → 수익률 충격(bp). 보유 종료 시점 수익률에 더해진다."""

    name: str
    shocks_bp: Mapping[str, float]

    def shock(self, bond_name: str) -> float:
        """해당 채권 충격(소수). 정의되지 않은 채권이면 KeyError."""
        if bond_name not in self.shocks_bp:
            raise KeyError(f"시나리오 '{self.name}'에 '{bond_name}' 충격이 없다")
        return self.shocks_bp[bond_name] / 1e4


def parallel(name: str, bond_names: Sequence[str], bp: float) -> Scenario:
    """전 채권 동일 충격."""
    return Scenario(name, {n: bp for n in bond_names})


def default_scenarios(bond_names: Sequence[str], long_name: str) -> list[Scenario]:
    """기본 세트: 유지, 전 구간 +25bp, 전 구간 −25bp, 장기물만 +25bp."""
    if long_name not in bond_names:
        raise KeyError(long_name)
    return [
        parallel("유지", bond_names, 0.0),
        parallel("전 구간 +25bp", bond_names, 25.0),
        parallel("전 구간 -25bp", bond_names, -25.0),
        Scenario(f"{long_name}만 +25bp", {n: (25.0 if n == long_name else 0.0) for n in bond_names}),
    ]


def load_scenarios(items: Sequence[Mapping[str, Any]]) -> list[Scenario]:
    """사용자 정의 시나리오 목록 [{name, shocks_bp: {채권: bp}}]."""
    return [Scenario(str(it["name"]), {str(k): float(v) for k, v in it["shocks_bp"].items()}) for it in items]

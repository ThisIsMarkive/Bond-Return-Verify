"""합성 입력으로 시나리오별 보유수익 분해표와 손익분기를 출력한다.

실행: python -m examples.run_sample [입력 YAML 경로]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

from engine.bond import FixedRateBond, add_months
from engine.breakeven import breakeven_relative, breakeven_vs_cash
from engine.conventions import PricingConvention
from engine.curve import LinearCurve
from engine.decompose import decompose_table
from engine.report import pct, to_bp_table
from engine.risk import convexity, modified_duration
from engine.scenario import default_scenarios, load_scenarios

DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "sample_inputs.yaml"


def main(path: Path = DEFAULT_INPUT) -> None:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    conv = PricingConvention(**cfg.get("convention", {}))
    settle = cfg["settle"]
    horizon = add_months(settle, int(cfg.get("horizon_months", 3)))
    bonds = [
        FixedRateBond(b["name"], b["issue_date"], b["maturity"], float(b["coupon"]), convention=conv)
        for b in cfg["bonds"]
    ]
    by_name = {b.name: b for b in bonds}
    yields = {b["name"]: float(b["yield"]) for b in cfg["bonds"]}
    curve = LinearCurve(cfg["curve"]["tenors"], cfg["curve"]["rates"])
    cash = float(cfg["cash_rate"])
    short, long = by_name[cfg["short"]], by_name[cfg["long"]]
    names = [b.name for b in bonds]
    scenarios = default_scenarios(names, long.name) + load_scenarios(cfg.get("custom_scenarios", []))

    print(f"기준일 {settle}, 종료일 {horizon} ({(horizon - settle).days}일), 현금 {pct(cash, 2)}  [합성 입력]")
    for b in bonds:
        y = yields[b.name]
        print(
            f"  {b.name}: 표면 {pct(b.coupon, 2)}, 만기 {b.maturity}, 수익률 {pct(y, 2)}, "
            f"clean {b.clean_price(y, settle):.4f}, 수정듀레이션 {modified_duration(b, y, settle):.3f}, "
            f"컨벡서티 {convexity(b, y, settle):.2f}"
        )
    print()
    df = decompose_table(bonds, yields, settle, horizon, curve, scenarios, cash)
    with pd.option_context("display.unicode.east_asian_width", True, "display.width", 200):
        print(to_bp_table(df).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\n(보유기간 수익률, 연환산 아님)")

    be = breakeven_relative(short, yields[short.name], long, yields[long.name], settle, horizon, curve, 0.0)
    print(f"\n손익분기: {short.name} 금리 유지 시, {long.name} 금리 변화 {be:+.1f}bp 초과 → {short.name} 유리")
    for b in bonds:
        bc = breakeven_vs_cash(b, yields[b.name], settle, horizon, curve, cash)
        print(f"          {b.name} 금리 변화 {bc:+.1f}bp 초과 → 현금 유리")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_INPUT)

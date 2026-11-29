"""미국 전 과정 시연: ACM 기간프리미엄 변화 → 시나리오 → 미 국채 3년·10년 보유수익·손익분기.

실행: python -m examples.us_demo   (data/raw/us/ 원자료 필요)

구성
- 기준일: GSW 일별 최신일. 보유 3개월.
- 채권: 기준일 직전 11/15 발행 가정의 3년·10년 지표물(표면금리 = 파 수익률을 1/8%로 내림, 국채 입찰 관례).
  매입수익률은 GSW 무이표곡선 할인 가격에서 역산.
- 롤다운 곡선: GSW 파 수익률(0.5~30년, 0.25년 간격 선형 보간).
- 현금: GSW 3개월 무이표금리를 ACT/360 단리로 환산(1년 미만은 GSW 외삽 구간 — 한계).
- TP: 직접 구현 ACM(월별 추정, K=5)을 일별 곡선에 적용. 뉴욕연은 공식치는 참고로 병기.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from acm.model import estimate_acm
from acm.scenarios import tp_scenarios
from engine.bond import FixedRateBond, add_months
from engine.breakeven import breakeven_relative, breakeven_vs_cash
from engine.conventions import US_DEFAULT
from engine.curve import par_curve, par_yield, price_from_zero
from engine.decompose import decompose_table
from engine.report import to_bp_table
from engine.risk import modified_duration
from engine.scenario import default_scenarios
from loaders.acm_nyfed import read_acm
from loaders.gsw import read_gsw, zero_curve_daily, zero_curve_monthly, zero_rate_function


@dataclass(frozen=True)
class DemoResult:
    settle: date
    horizon: date
    bonds: list[FixedRateBond]
    yields: dict[str, float]
    cash_rate: float
    tp: pd.DataFrame  # 행: 지금/기준, 열: 채권, 값: 소수
    table: pd.DataFrame
    be_relative_bp: float
    be_cash_bp: dict[str, float]
    be_by_scenario_bp: dict[str, float]  # 시나리오의 3년 충격 고정 시 10년 손익분기


def _treasury(name: str, years: int, settle: date, zero) -> FixedRateBond:
    issue = date(settle.year, 11, 15) if settle >= date(settle.year, 11, 15) else date(settle.year, 5, 15)
    par = par_yield(zero, years)
    cpn = np.floor(par * 100 * 8) / 8 / 100
    return FixedRateBond(name, issue, add_months(issue, 12 * years), float(cpn), convention=US_DEFAULT)


def run(lookback_months: int = 12, horizon_months: int = 3) -> DemoResult:
    gsw = read_gsw()
    daily = zero_curve_daily(gsw)
    settle_ts = daily.index[-1]
    settle = settle_ts.date()
    horizon = add_months(settle, horizon_months)
    zero = zero_rate_function(gsw, settle_ts)

    bonds = [_treasury("UST3Y", 3, settle, zero), _treasury("UST10Y", 10, settle, zero)]
    months = {"UST3Y": 36, "UST10Y": 120}
    yields = {
        b.name: b.yield_from_price(price_from_zero(b, settle, zero), settle, clean=False) for b in bonds
    }
    curve = par_curve(zero, np.arange(0.5, 30.01, 0.25))
    days = (horizon - settle).days
    cash = float((np.exp(zero(days / 365.25)[0] * days / 365.25) - 1) * 360 / days)

    model = estimate_acm(zero_curve_monthly(gsw, mask_beyond_published=False))
    ref_ts = daily.index[daily.index <= settle_ts - pd.DateOffset(months=lookback_months)][-1]
    _, _, tp_daily = model.evaluate(daily.loc[[ref_ts, settle_ts]])
    tp_now, tp_ref = tp_daily.loc[settle_ts], tp_daily.loc[ref_ts]
    tp = pd.DataFrame(
        {b: [tp_now[m], tp_ref[m]] for b, m in months.items()}, index=["now", f"{ref_ts:%Y-%m-%d}"]
    )

    names = [b.name for b in bonds]
    scs = default_scenarios(names, "UST10Y") + tp_scenarios(tp_now, tp_ref, months, f"{ref_ts:%Y-%m}")
    table = decompose_table(bonds, yields, settle, horizon, curve, scs, cash)
    be = breakeven_relative(bonds[0], yields["UST3Y"], bonds[1], yields["UST10Y"], settle, horizon, curve, 0.0)
    be_cash = {b.name: breakeven_vs_cash(b, yields[b.name], settle, horizon, curve, cash) for b in bonds}
    be_sc = {
        sc.name: breakeven_relative(
            bonds[0], yields["UST3Y"], bonds[1], yields["UST10Y"], settle, horizon, curve, sc.shocks_bp["UST3Y"]
        )
        for sc in scs
        if sc.name.startswith("TP")
    }
    return DemoResult(settle, horizon, bonds, yields, cash, tp, table, be, be_cash, be_sc)


def main() -> None:
    r = run()
    print(f"기준일 {r.settle}, 종료일 {r.horizon}, 현금(3개월, ACT/360) {r.cash_rate * 100:.3f}%")
    for b in r.bonds:
        y = r.yields[b.name]
        print(
            f"  {b.name}: 표면 {b.coupon * 100:.3f}%, 만기 {b.maturity}, 수익률 {y * 100:.3f}%, "
            f"수정듀레이션 {modified_duration(b, y, r.settle):.2f}"
        )

    ref = r.tp.index[1]
    nyf = read_acm(freq="daily")
    print(f"\n기간프리미엄(직접 구현 ACM, 괄호는 뉴욕연은 공식)")
    for name, col in (("UST3Y", 3), ("UST10Y", 10)):
        def off(ts):
            s = nyf[("term_premium", col)]
            return s[s.index <= ts].iloc[-1] * 1e4

        now_ts, ref_ts = pd.Timestamp(r.settle), pd.Timestamp(ref)
        print(
            f"  {name}: {ref} {r.tp.loc[ref, name] * 1e4:6.1f}bp ({off(ref_ts):.1f}) → "
            f"{r.settle} {r.tp.loc['now', name] * 1e4:6.1f}bp ({off(now_ts):.1f}), "
            f"변화 {(r.tp.loc['now', name] - r.tp.loc[ref, name]) * 1e4:+.1f}bp"
        )

    print()
    with pd.option_context("display.unicode.east_asian_width", True, "display.width", 200):
        print(to_bp_table(r.table).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("(보유기간 수익률, 연환산 아님)")

    print(f"\n손익분기: UST3Y 금리 유지 시, UST10Y 금리 변화 {r.be_relative_bp:+.1f}bp 초과 → UST3Y 유리")
    for k, v in r.be_cash_bp.items():
        print(f"          {k} 금리 변화 {v:+.1f}bp 초과 → 현금 유리")

    t = r.table.set_index(["scenario", "bond"])
    print("\nTP 시나리오 판단 (3개월 총수익, 기대금리 경로 고정)")
    for sc in dict.fromkeys(r.table.scenario):
        if not sc.startswith("TP"):
            continue
        r3, r10 = t.loc[(sc, "UST3Y"), "total"] * 1e4, t.loc[(sc, "UST10Y"), "total"] * 1e4
        win = "UST10Y" if r10 > r3 else "UST3Y"
        s3, s10 = t.loc[(sc, "UST3Y"), "shock_bp"], t.loc[(sc, "UST10Y"), "shock_bp"]
        be = r.be_by_scenario_bp[sc]
        print(
            f"  {sc}: 충격 3Y {s3:+.1f} / 10Y {s10:+.1f}bp → 총수익 3Y {r3:.1f}, 10Y {r10:.1f}bp → {win} 유리"
            f"\n      (3Y {s3:+.1f}bp 고정 시 10Y 손익분기 {be:+.1f}bp, 여유 {be - s10:+.1f}bp)"
        )


if __name__ == "__main__":
    main()

"""미국 원자료 로드 요약: GSW 월말 무이표곡선과 뉴욕연은 ACM.

실행: python -m examples.us_data   (data/raw/us/에 원자료 필요)
"""

from __future__ import annotations

from loaders.acm_nyfed import read_acm, term_premium
from loaders.gsw import read_gsw, zero_curve_monthly


def main() -> None:
    gsw = read_gsw()
    z = zero_curve_monthly(gsw)
    acm = read_acm(freq="monthly")
    print(f"GSW 일별 {len(gsw):,}행 ({gsw.index[0].date()} ~ {gsw.index[-1].date()})")
    print(f"월말 무이표 패널 {z.shape[0]}개월 × {z.shape[1]}만기, 1~120개월 전부 있는 첫 달 {z.dropna().index[0].date()}")
    print(f"ACM 월별 {len(acm)}개월 ({acm.index[0].date()} ~ {acm.index[-1].date()})\n")
    last = z.index[-1]
    acm_last = acm.index[acm.index.to_period("M") == last.to_period("M")][0]
    print(f"{last.date()} 무이표금리(연속복리)   vs  ACM {acm_last.date()} 적합금리·기간프리미엄")
    for y in (1, 2, 5, 10):
        print(
            f"  {y:>2}년  GSW {z.loc[last, 12 * y] * 100:6.3f}%   "
            f"ACM 적합 {acm.loc[acm_last, ('yield', y)] * 100:6.3f}%  TP {acm.loc[acm_last, ('term_premium', y)] * 1e4:7.1f}bp"
        )
    tp = term_premium(acm, 10)
    print(f"\n10년 TP 최근 12개월 변화 {(tp.iloc[-1] - tp.iloc[-13]) * 1e4:+.1f}bp, 현재 {tp.iloc[-1] * 1e4:.1f}bp")


if __name__ == "__main__":
    main()

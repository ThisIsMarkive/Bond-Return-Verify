"""ACM 직접 구현 → 뉴욕연은 공식 10년 기간프리미엄 대조 + 민감도.

실행: python -m examples.acm_compare   (data/raw/us/ 원자료 필요)
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from acm.compare import compare
from acm.model import _yields_from, estimate_acm
from loaders.acm_nyfed import read_acm, term_premium
from loaders.gsw import read_gsw, zero_curve_monthly


def _tp10_fixed_params(z, end: str):
    """end까지 추정한 파라미터를 전 기간 요인에 적용한 10년 TP."""
    r = estimate_acm(z.loc[:end])
    pcm = list(r.loadings.index)
    X = (z[pcm] - z.loc[:end, pcm].mean()).to_numpy() @ r.loadings.to_numpy()
    return (_yields_from(r.A, r.B, X, z.columns, z.index) - _yields_from(r.A_rn, r.B_rn, X, z.columns, z.index))[120]


def main() -> None:
    z = zero_curve_monthly(read_gsw(), mask_beyond_published=False)
    nyf = read_acm()
    tp_nyf = term_premium(nyf, 10)
    base = estimate_acm(z)
    print("기본 설정: K=5, 주성분 3~120개월, 초과수익 6·12·…·114·119개월, 표본 1961-06~2026-10 (월말)")
    print(f"  설명력 {base.explained.sum():.6f}, max|eig Φ| {base.max_eig_p:.4f}, max|eig Φ−λ1| {base.max_eig_q:.4f}")
    pe = base.pricing_error_bp()
    print(f"  가격오차 RMSE 전체 {np.sqrt((pe**2).mean().mean()):.2f}bp, 10년 {np.sqrt((pe[120] ** 2).mean()):.2f}bp\n")
    print(compare(base.term_premium[120], tp_nyf).line("TP10 직접 vs 뉴욕연은"))
    print(compare(base.fitted[120], nyf[("yield", 10)]).line("적합10 직접 vs 뉴욕연은"))
    print(compare(base.risk_neutral[120], nyf[("risk_neutral", 10)]).line("위험중립10 직접 vs 뉴욕연은"))
    last = z.index[-1]
    print(f"\n{last:%Y-%m} TP10: 직접 {base.term_premium[120].iloc[-1] * 1e4:.1f}bp, 뉴욕연은 {tp_nyf.iloc[-1] * 1e4:.1f}bp")

    try:
        import pyacm
    except ImportError:
        print("\npyacm 미설치 → pyacm 대조 생략")
    else:
        rx_m = sorted(set(range(6, 120, 6)) | {119})
        zc = z.copy()
        zc.index = zc.index + pd.offsets.MonthEnd(0)
        ref = pyacm.NominalACM(curve=zc, n_factors=5, selected_maturities=[m + 1 for m in rx_m]).tp[120]
        ref.index = z.index
        compat = estimate_acm(z, rx_maturities=rx_m, pyacm_compat=True).term_premium[120]
        print("\n[pyacm 2.1 대조] (같은 곡선·요인 수·회귀 만기)")
        print("  " + compare(base.term_premium[120], ref).line("TP10 직접 vs pyacm"))
        print("  " + compare(ref, tp_nyf).line("TP10 pyacm vs 뉴욕연은"))
        print(f"  pyacm_compat=True vs pyacm 최대 차이 {(compat - ref).abs().max() * 1e4:.2e}bp")
        print(f"  {last:%Y-%m} TP10 pyacm {ref.iloc[-1] * 1e4:.1f}bp")

    print("\n[민감도] 요인 수")
    for k in (3, 4, 5, 6):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = estimate_acm(z, n_factors=k)
        flag = " (비정상 동학 경고)" if w else ""
        print("  " + compare(r.term_premium[120], tp_nyf).line(f"K={k}") + flag)

    print("\n[민감도] 표본 시작")
    for start in ("1971-08", "1990-01"):
        r = estimate_acm(z.loc[start:])
        print("  " + compare(r.term_premium[120], tp_nyf).line(f"{start}~"))

    print("\n[민감도] 추정 종료 시점(파라미터 고정 → 전 기간 적용)")
    for end in ("2011-12", "2019-12", "2023-12"):
        print("  " + compare(_tp10_fixed_params(z, end), tp_nyf).line(f"~{end}"))


if __name__ == "__main__":
    main()

"""README용 그림 2장 생성.

실행: python -m examples.make_figures   (data/raw/us/ 원자료 필요)
출력: docs/figures/tp10_vs_nyfed.png, docs/figures/us_demo_returns.png

그림 라벨은 글꼴 의존을 피하려고 영문으로 쓴다.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"

_LABELS = [
    (r"^유지$", "Unchanged"),
    (r"^전 구간 ([+-]\d+)bp$", r"All \1bp"),
    (r"^(\S+)만 ([+-]\d+)bp$", r"\1 only \2bp"),
    (r"^TP (\d{4}-\d{2}) 수준 되돌림$", r"TP back to \1"),
    (r"^TP 50% 되돌림$", "TP 50% reversal"),
    (r"^TP 같은 폭 추가 상승$", "TP rises again"),
]


def scenario_label(name: str) -> str:
    """한글 시나리오 이름 → 영문 라벨. 규칙이 없으면 원문 유지."""
    for pat, rep in _LABELS:
        if re.match(pat, name):
            return re.sub(pat, rep, name)
    return name


def plot_tp10(direct: pd.Series, official: pd.Series, path: Path) -> Path:
    """직접 구현 vs 뉴욕연은 10년 기간프리미엄(소수 입력, bp 표시)."""
    both = pd.concat({"direct": direct, "official": official}, axis=1).dropna() * 1e4
    chg_corr = both.diff().corr().iloc[0, 1]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(both.index, both["official"], lw=1.4, color="#1f6f4a", label="NY Fed official ACM")
    ax.plot(both.index, both["direct"], lw=1.0, color="#c0392b", alpha=0.85, label="This implementation")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("10y term premium (bp)")
    ax.set_title(f"10-year term premium, monthly  (corr. of monthly changes = {chg_corr:.3f})", fontsize=10)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_returns(table: pd.DataFrame, settle: str, path: Path) -> Path:
    """시나리오별 채권 3개월 총수익(bp) 막대. table은 decompose_table 결과(소수)."""
    t = table.assign(label=table["scenario"].map(scenario_label), total_bp=table["total"] * 1e4)
    wide = t.pivot(index="label", columns="bond", values="total_bp").reindex(
        list(dict.fromkeys(t["label"]))
    )
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = ["#7fb89a", "#1f6f4a", "#c9a227", "#8e8e8e"]
    wide.plot.barh(ax=ax, color=colors[: wide.shape[1]], width=0.75)
    ax.invert_yaxis()
    tp_rows = [i for i, lab in enumerate(wide.index) if lab.startswith("TP")]
    if tp_rows:
        ax.axhspan(min(tp_rows) - 0.5, max(tp_rows) + 0.5, color="#c9a227", alpha=0.12, lw=0, zorder=0)
        ax.text(
            0.99, (min(tp_rows) - 0.4), "ACM term-premium scenarios", transform=ax.get_yaxis_transform(),
            ha="right", va="top", fontsize=8, color="#8a6d00",
        )
    ax.axvline(0, color="grey", lw=0.6)
    ax.set_xlabel("3-month holding return (bp, not annualized)")
    ax.set_ylabel("")
    ax.set_title(f"US Treasury 3y vs 10y, 3-month holding return by scenario  (as of {settle})", fontsize=10)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    from acm.model import estimate_acm
    from examples import us_demo
    from loaders.acm_nyfed import read_acm, term_premium
    from loaders.gsw import read_gsw, zero_curve_monthly

    z = zero_curve_monthly(read_gsw(), mask_beyond_published=False)
    direct = estimate_acm(z).term_premium[120]
    official = term_premium(read_acm(), 10)
    p1 = plot_tp10(direct, official, OUT / "tp10_vs_nyfed.png")

    r = us_demo.run()
    p2 = plot_returns(r.table, f"{r.settle}", OUT / "us_demo_returns.png")
    print(p1, p2, sep="\n")


if __name__ == "__main__":
    main()

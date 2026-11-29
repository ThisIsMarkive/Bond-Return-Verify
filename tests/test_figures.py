"""그림 함수: 합성 입력으로 파일 생성과 라벨 변환만 확인한다(원자료 불필요)."""

import numpy as np
import pandas as pd

from examples.make_figures import plot_returns, plot_tp10, scenario_label


def test_scenario_label():
    assert scenario_label("유지") == "Unchanged"
    assert scenario_label("전 구간 +25bp") == "All +25bp"
    assert scenario_label("UST10Y만 +25bp") == "UST10Y only +25bp"
    assert scenario_label("TP 2025-11 수준 되돌림") == "TP back to 2025-11"
    assert scenario_label("기타") == "기타"


def test_plots_write_files(tmp_path):
    idx = pd.date_range("2000-01-31", periods=60, freq="ME")
    s = pd.Series(np.linspace(0.01, 0.005, 60), index=idx)
    assert plot_tp10(s, s + 0.0015, tmp_path / "a.png").stat().st_size > 0

    table = pd.DataFrame(
        {
            "scenario": ["유지", "유지", "전 구간 +25bp", "전 구간 +25bp"],
            "bond": ["UST3Y", "UST10Y"] * 2,
            "total": [0.009, 0.010, 0.003, -0.010],
        }
    )
    assert plot_returns(table, "2026-11-20", tmp_path / "b.png").stat().st_size > 0

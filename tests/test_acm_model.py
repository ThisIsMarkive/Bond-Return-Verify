"""ACM 직접 구현 검증.

1) 시뮬레이션: 알려진 아핀 모형(K=3)에서 수익률을 생성해 추정 → 가격오차·기간프리미엄 복원.
2) 구조: 재귀 초기값, TP 항등식, 위험중립(λ=0) 일치.
3) 실데이터(원자료 없으면 skip): 뉴욕연은 공식치와 회귀 수준 대조.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from acm.compare import compare
from acm.model import affine_coefficients, estimate_acm, excess_returns


def _simulate(T: int = 6000, seed: int = 0):
    rng = np.random.default_rng(seed)
    K, N = 3, 120
    phi = np.diag([0.98, 0.92, 0.80])
    s = np.array([0.012, 0.010, 0.008]) / 12 * np.sqrt(1 - np.diag(phi) ** 2)
    sigma = np.diag(s**2)
    mu = np.zeros(K)
    delta0, delta1 = 0.04 / 12, np.array([1.0, 0.5, -0.3])
    lambda1 = np.array([[-0.015, 0.0, 0.0], [0.01, 0.03, 0.0], [0.0, 0.0, 0.05]])
    lambda0 = np.array([-2e-5, 1e-5, 0.0])
    X = np.zeros((T + 1, K))
    for t in range(T):
        X[t + 1] = mu + phi @ X[t] + rng.normal(size=K) * s
    A, B = affine_coefficients(N, mu, phi, sigma, 0.0, delta0, delta1, lambda0, lambda1)
    Ar, Br = affine_coefficients(N, mu, phi, sigma, 0.0, delta0, delta1, np.zeros(K), np.zeros((K, K)))
    n = np.arange(1, N + 1)
    cols = pd.Index(n)
    idx = pd.date_range("1500-01-31", periods=T + 1, freq="ME")
    y = pd.DataFrame(-(A + X @ B.T) * 12 / n, index=idx, columns=cols)
    rn = pd.DataFrame(-(Ar + X @ Br.T) * 12 / n, index=idx, columns=cols)
    truth = dict(phi=phi, phi_q=phi - lambda1)
    return y, y - rn, truth


@pytest.fixture(scope="module")
def sim():
    y, tp_true, truth = _simulate()
    return y, tp_true, estimate_acm(y, n_factors=3), truth


def test_sim_pricing(sim):
    y, _, r, _ = sim
    assert r.sigma2 < 1e-20  # 가격오차 없는 모형 → 초과수익 회귀 잔차 0
    # 남는 가격오차는 볼록성 항의 Σ̂ − Σ 차이뿐(시간 불변, 0.01bp 미만)
    pe = r.pricing_error_bp()
    assert np.abs(pe.to_numpy()).max() < 0.01
    assert pe.std().max() < 1e-8


def test_sim_q_dynamics_exact(sim):
    """위험중립 동학 Φ* = Φ − λ1 은 단면에서 정확히 식별된다(회전 불변: 고유값 비교)."""
    _, _, r, truth = sim
    est = np.sort(np.linalg.eigvals(r.phi - r.lambda1).real)
    true = np.sort(np.linalg.eigvals(truth["phi_q"]).real)
    np.testing.assert_allclose(est, true, atol=1e-8)


def test_sim_term_premium_recovered(sim):
    """TP 오차는 실물측도 VAR(Φ̂) 표본오차에서만 온다."""
    _, tp_true, r, truth = sim
    np.testing.assert_allclose(
        np.sort(np.linalg.eigvals(r.phi).real), np.sort(np.diag(truth["phi"])), atol=0.02
    )
    c = compare(r.term_premium[120], tp_true[120])
    assert c.corr > 0.999
    assert c.rmse_bp < 15.0


def test_sim_rotation_invariance(sim):
    """주성분 추출 만기를 바꿔도(요인 회전) 적합금리·TP는 같다."""
    y, _, r, _ = sim
    r2 = estimate_acm(y, n_factors=3, pc_maturities=range(12, 121, 12))
    assert np.abs((r.term_premium - r2.term_premium).to_numpy()).max() < 1e-10


def test_structure(sim):
    _, _, r, _ = sim
    np.testing.assert_allclose(r.A[0], -r.delta0)
    np.testing.assert_allclose(r.B[0], -r.delta1)
    np.testing.assert_allclose(r.A_rn[0], r.A[0])
    assert np.abs((r.fitted - r.risk_neutral - r.term_premium).to_numpy()).max() == 0.0
    assert np.abs(r.term_premium[1].to_numpy()).max() < 1e-15  # 1개월물 TP = 0


def test_excess_return_definition():
    cols = pd.Index([1, 2, 3])
    y = pd.DataFrame([[0.03, 0.036, 0.04], [0.024, 0.03, 0.036]], columns=cols)
    rx = excess_returns(y, [1, 2])
    # rx^{(1)} = ln P_{t+1}^{(1)} − ln P_t^{(2)} − r_t
    assert rx[0, 0] == pytest.approx(-0.024 / 12 + 2 * 0.036 / 12 - 0.03 / 12, abs=1e-16)
    assert rx[1, 0] == pytest.approx(-2 * 0.030 / 12 + 3 * 0.04 / 12 - 0.03 / 12, abs=1e-16)


def test_input_validation(sim):
    y, _, _, _ = sim
    with pytest.raises(ValueError):
        estimate_acm(y.drop(columns=[5]))
    bad = y.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        estimate_acm(bad)


RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "us"
raw = pytest.mark.skipif(
    not (RAW / "feds200628.csv").exists() or not (RAW / "ACMTermPremium.xls").exists(), reason="원자료 없음"
)


@raw
def test_against_nyfed_regression():
    """회귀 수준 대조(직접 구현 기본 설정, 1961-06~). 수준 차이 원인은 README 참고."""
    from loaders.acm_nyfed import read_acm, term_premium
    from loaders.gsw import read_gsw, zero_curve_monthly

    z = zero_curve_monthly(read_gsw(), mask_beyond_published=False)
    nyf = read_acm()
    r = estimate_acm(z)
    tp = compare(r.term_premium[120], term_premium(nyf, 10))
    fit = compare(r.fitted[120], nyf[("yield", 10)])
    assert tp.n == 785
    assert tp.corr > 0.999 and tp.corr_diff1 > 0.99
    assert tp.rmse_bp < 25
    assert fit.rmse_bp < 2


@raw
def test_explosive_warning_short_end_pcs():
    """1~2개월(GSW 외삽 구간)을 주성분에 넣으면 Q 동학이 폭발 → 경고."""
    from loaders.gsw import read_gsw, zero_curve_monthly

    z = zero_curve_monthly(read_gsw(), mask_beyond_published=False)
    assert estimate_acm(z).max_eig_q < 1.0
    with pytest.warns(RuntimeWarning, match="비정상 동학"):
        r = estimate_acm(z, pc_maturities=range(1, 121))
    assert r.max_eig_q > 1.0


@raw
def test_against_pyacm():
    """pyacm 2.1 대조: 기본 설정 차이는 VAR 절편 처리뿐 → pyacm_compat=True면 일치."""
    pyacm = pytest.importorskip("pyacm")
    from loaders.gsw import read_gsw, zero_curve_monthly

    z = zero_curve_monthly(read_gsw(), mask_beyond_published=False)
    rx_m = sorted(set(range(6, 120, 6)) | {119})
    zc = z.copy()
    zc.index = zc.index + pd.offsets.MonthEnd(0)  # pyacm은 달력 월말 인덱스로 리샘플
    ref = pyacm.NominalACM(curve=zc, n_factors=5, selected_maturities=[m + 1 for m in rx_m]).tp[120]
    ref.index = z.index

    compat = estimate_acm(z, rx_maturities=rx_m, pyacm_compat=True).term_premium[120]
    assert (compat - ref).abs().max() * 1e4 < 0.01

    base = compare(estimate_acm(z, rx_maturities=rx_m).term_premium[120], ref)
    assert base.corr > 0.9999 and base.rmse_bp < 6

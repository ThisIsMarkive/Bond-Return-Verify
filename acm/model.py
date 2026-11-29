"""ACM 3단계 회귀 추정과 만기별 금리·기간프리미엄 재귀 계산.

Adrian, Crump & Moench (2013), "Pricing the Term Structure with Linear Regressions",
JFE 110(1). 표기는 논문을 따른다. 시간 단위는 월, 금리는 연율 소수(연속복리 로그수익률).

절차
1. 요인 X_t: 만기 pc_maturities 수익률(평균 제거)의 주성분 K개(분산 1로 표준화).
2. VAR(1): X_{t+1} = μ + Φ X_t + v_{t+1},  Σ = V V' / T.
3. 초과수익: rx_{t+1}^{(n−1)} = ln P_{t+1}^{(n−1)} − ln P_t^{(n)} − r_t,  ln P_t^{(n)} = −(n/12) y_t^{(n)},
   r_t = y_t^{(1)} / 12. n−1 ∈ rx_maturities.
   회귀 rx = a ι' + β' V + c X_− + E,  σ² = tr(E E') / (N T).
4. 위험가격: λ1 = (β β')^{-1} β c,  λ0 = (β β')^{-1} β (a + ½(B* vec Σ + σ² ι)),
   B* 의 i행 = vec(β_i β_i')'.
5. 단기금리 r_t = δ0 + δ1' X_t (OLS).
6. 재귀(ln P^{(n)} = A_n + B_n' X_t):
   A_1 = −δ0, B_1 = −δ1,
   A_n = A_{n−1} + B_{n−1}'(μ − λ0) + ½(B_{n−1}' Σ B_{n−1} + σ²) − δ0,
   B_n' = B_{n−1}'(Φ − λ1) − δ1'.
   위험중립은 λ0 = 0, λ1 = 0.  y^{(n)} = −(A_n + B_n' X_t) · 12 / n,  TP = 적합 − 위험중립.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ACMResult:
    """ACM 추정 결과. 금리 DataFrame은 인덱스 = 날짜, 열 = 만기(개월), 연율 소수."""

    factors: pd.DataFrame
    loadings: pd.DataFrame
    explained: pd.Series
    mu: np.ndarray
    phi: np.ndarray
    sigma: np.ndarray
    beta: np.ndarray
    a: np.ndarray
    c: np.ndarray
    sigma2: float
    lambda0: np.ndarray
    lambda1: np.ndarray
    delta0: float
    delta1: np.ndarray
    A: np.ndarray
    B: np.ndarray
    A_rn: np.ndarray
    B_rn: np.ndarray
    fitted: pd.DataFrame
    risk_neutral: pd.DataFrame
    term_premium: pd.DataFrame
    observed: pd.DataFrame
    pc_mean: pd.Series

    @property
    def max_eig_p(self) -> float:
        """실물측도 VAR Φ의 최대 고유값 절댓값."""
        return float(np.abs(np.linalg.eigvals(self.phi)).max())

    @property
    def max_eig_q(self) -> float:
        """위험중립 Φ − λ1의 최대 고유값 절댓값. 1 이상이면 장기 재귀가 발산한다."""
        return float(np.abs(np.linalg.eigvals(self.phi - self.lambda1)).max())

    def evaluate(self, yields: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """추정 파라미터를 새 곡선(예: 일별)에 적용한다. 뉴욕연은 일별 시계열과 같은 방식.

        Args:
            yields: 열이 1..N개월인 무이표금리(소수). 추정에 쓴 곡선과 같은 만기 구성.

        Returns:
            (적합금리, 위험중립금리, 기간프리미엄)
        """
        pcm = list(self.loadings.index)
        X = (yields[pcm] - self.pc_mean).to_numpy() @ self.loadings.to_numpy()
        cols = self.observed.columns
        fit = _yields_from(self.A, self.B, X, cols, yields.index)
        rn = _yields_from(self.A_rn, self.B_rn, X, cols, yields.index)
        return fit, rn, fit - rn

    def pricing_error_bp(self) -> pd.DataFrame:
        """관측 − 적합 금리(bp)."""
        return (self.observed - self.fitted) * 1e4


def principal_components(
    yields: pd.DataFrame, n_factors: int, maturities: Sequence[int]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """평균 제거 수익률의 주성분(분산 1 표준화, 적재 평균 양수 부호).

    Returns:
        (factors T×K, loadings N×K [표준화 반영, factors = (Y − 평균) @ loadings], 설명력)
    """
    y = yields[list(maturities)].to_numpy()
    yc = y - y.mean(axis=0)
    _, s, vt = np.linalg.svd(yc, full_matrices=False)
    w = vt[:n_factors].T
    f = yc @ w
    sd = f.std(axis=0, ddof=1)
    sign = np.sign(w.mean(axis=0))
    sign[sign == 0] = 1.0
    w = w * sign / sd
    f = yc @ w
    names = [f"PC{i + 1}" for i in range(n_factors)]
    expl = s**2 / np.sum(s**2)
    return (
        pd.DataFrame(f, index=yields.index, columns=names),
        pd.DataFrame(w, index=list(maturities), columns=names),
        pd.Series(expl[:n_factors], index=names, name="explained"),
    )


def excess_returns(yields: pd.DataFrame, holding_maturities: Sequence[int]) -> np.ndarray:
    """1개월 보유 로그 초과수익 rx_{t+1}^{(n−1)}, 반환 shape (N, T).

    holding_maturities = n − 1 (보유 종료 시점 잔존만기). n ≤ 최장 만기여야 한다.
    """
    cols = yields.columns
    lp = -yields.to_numpy() * (cols.to_numpy() / 12.0)[None, :]
    pos = {m: i for i, m in enumerate(cols)}
    r = yields[1].to_numpy() / 12.0
    rows = []
    for m in holding_maturities:
        if m + 1 not in pos or m not in pos:
            raise ValueError(f"초과수익에 {m}, {m + 1}개월 수익률이 필요하다")
        rows.append(lp[1:, pos[m]] - lp[:-1, pos[m + 1]] - r[:-1])
    return np.vstack(rows)


def _ols(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """y (n×T) = coef (n×k) @ x (k×T) 최소제곱."""
    return np.linalg.lstsq(x.T, y.T, rcond=None)[0].T


def affine_coefficients(
    n_max: int,
    mu: np.ndarray,
    phi: np.ndarray,
    sigma: np.ndarray,
    sigma2: float,
    delta0: float,
    delta1: np.ndarray,
    lambda0: np.ndarray,
    lambda1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """ln P^{(n)} = A_n + B_n' X 계수, n = 1..n_max (배열 인덱스 n−1)."""
    k = len(mu)
    A = np.zeros(n_max)
    B = np.zeros((n_max, k))
    A[0], B[0] = -delta0, -delta1
    m_star, p_star = mu - lambda0, phi - lambda1
    for n in range(1, n_max):
        b = B[n - 1]
        A[n] = A[n - 1] + b @ m_star + 0.5 * (b @ sigma @ b + sigma2) - delta0
        B[n] = b @ p_star - delta1
    return A, B


def _yields_from(A: np.ndarray, B: np.ndarray, X: np.ndarray, cols: pd.Index, index: pd.Index) -> pd.DataFrame:
    n = np.arange(1, len(A) + 1)
    y = -(A[None, :] + X @ B.T) * 12.0 / n[None, :]
    return pd.DataFrame(y, index=index, columns=cols)[cols]


def estimate_acm(
    yields: pd.DataFrame,
    n_factors: int = 5,
    pc_maturities: Sequence[int] | None = None,
    rx_maturities: Sequence[int] | None = None,
    pyacm_compat: bool = False,
) -> ACMResult:
    """ACM 추정.

    Args:
        yields: 월별 무이표금리(연율 소수, 연속복리). 열 = 1..N개월 연속 정수, 결측 없음.
        n_factors: 주성분 수 K.
        pc_maturities: 주성분 추출 만기(기본 3..N).
        rx_maturities: 초과수익 회귀의 보유 종료 만기 n−1 (기본 6, 12, …, N−6 및 N−1).
        pyacm_compat: True면 pyacm 2.1의 VAR 처리를 재현한다(대조용). Φ는 절편 포함 OLS로 구하되
            μ = 0으로 두고 v = X_{t+1} − Φ X_t(평균 포함), Σ = cov(v)(평균 제거, T−1),
            σ² = var(E 전체). 기본(False)은 논문대로 μ 추정, Σ = V V'/T, σ² = tr(EE')/(NT).
    """
    cols = yields.columns
    nmax = int(cols.max())
    if list(cols) != list(range(1, nmax + 1)):
        raise ValueError("열은 1..N개월 연속 정수여야 한다")
    if yields.isna().any().any():
        raise ValueError("결측이 있다(표본 기간을 줄이거나 결측을 채워야 한다)")
    pc_m = list(pc_maturities) if pc_maturities is not None else list(range(3, nmax + 1))
    rx_m = list(rx_maturities) if rx_maturities is not None else sorted(set(range(6, nmax, 6)) | {nmax - 1})

    factors, loadings, explained = principal_components(yields, n_factors, pc_m)
    X = factors.to_numpy().T  # K×(T+1)
    T = X.shape[1] - 1
    K = n_factors

    # 2. VAR(1)
    Z = np.vstack([np.ones(T), X[:, :-1]])
    coef = _ols(X[:, 1:], Z)
    mu, phi = coef[:, 0], coef[:, 1:]
    if pyacm_compat:
        mu = np.zeros(K)
        V = X[:, 1:] - phi @ X[:, :-1]
        sigma = np.cov(V)
    else:
        V = X[:, 1:] - coef @ Z
        sigma = V @ V.T / T

    # 3. 초과수익 회귀
    RX = excess_returns(yields, rx_m)  # N×T
    N = RX.shape[0]
    W = np.vstack([np.ones(T), V, X[:, :-1]])
    abc = _ols(RX, W)
    a, beta_t, c = abc[:, 0], abc[:, 1 : 1 + K], abc[:, 1 + K :]
    E = RX - abc @ W
    sigma2 = float(np.var(E)) if pyacm_compat else float(np.trace(E @ E.T) / (N * T))
    beta = beta_t.T  # K×N

    # 4. 위험가격
    b_star = np.vstack([np.outer(beta[:, i], beta[:, i]).ravel() for i in range(N)])  # N×K²
    bb_inv = np.linalg.inv(beta @ beta.T)
    lambda1 = bb_inv @ beta @ c
    lambda0 = bb_inv @ beta @ (a + 0.5 * (b_star @ sigma.ravel() + sigma2))

    # 5. 단기금리
    r = yields[1].to_numpy() / 12.0
    d = _ols(r[None, :], np.vstack([np.ones(T + 1), X]))[0]
    delta0, delta1 = float(d[0]), d[1:]

    # 6. 재귀
    A, B = affine_coefficients(nmax, mu, phi, sigma, sigma2, delta0, delta1, lambda0, lambda1)
    A_rn, B_rn = affine_coefficients(nmax, mu, phi, sigma, sigma2, delta0, delta1, np.zeros(K), np.zeros((K, K)))
    Xt = X.T
    fitted = _yields_from(A, B, Xt, cols, yields.index)
    rn = _yields_from(A_rn, B_rn, Xt, cols, yields.index)
    res = ACMResult(
        factors, loadings, explained, mu, phi, sigma, beta, a, c, sigma2, lambda0, lambda1,
        delta0, delta1, A, B, A_rn, B_rn, fitted, rn, fitted - rn, yields,
        yields[pc_m].mean(),
    )
    if res.max_eig_q >= 1.0 or res.max_eig_p >= 1.0:
        warnings.warn(
            f"비정상 동학: max|eig Φ|={res.max_eig_p:.4f}, max|eig Φ−λ1|={res.max_eig_q:.4f}. "
            "장기 금리·TP가 발산할 수 있다(주성분 만기·요인 수를 점검).",
            RuntimeWarning,
            stacklevel=2,
        )
    return res

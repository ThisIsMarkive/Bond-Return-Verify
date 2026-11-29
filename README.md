# Bond-Return-Verify

[English](README.en.md) · 한국어

국채 만기 선택을 검산 가능한 숫자로 바꾸는 Python 분석 엔진.

> 3년물과 10년물 국채를 3개월 보유할 때 어느 쪽이 유리한가?
> 금리가 몇 bp 움직이면 판단이 뒤집히는가?
> 그 금리 시나리오의 근거는 무엇인가?

이 질문에 두 가지 도구로 답함.
1. **보유수익 분해**: 3개월 수익을 캐리·롤다운·금리변화로 나누고, 판단이 바뀌는 금리 수준(손익분기)을 역산.
2. **ACM 기간프리미엄 분해**: 장기금리를 기대 단기금리와 기간프리미엄으로 나누고, 그 결과로 금리 시나리오 설정.

## 결과 예시: 미국 국채 (2026-11-20 기준)

![10년 기간프리미엄: 직접 구현 vs 뉴욕연은](docs/figures/tp10_vs_nyfed.png)

- ACM을 직접 구현해 뉴욕연은 공식 추정치와 대조. 10년 기간프리미엄의 **월간 변화 상관 0.998**. 수준은 공식치보다 16bp가량 낮으며, 원인은 분석 중.

![시나리오별 3개월 보유수익](docs/figures/us_demo_returns.png)

- 지난 12개월 동안 기간프리미엄은 3년 +13.0bp, 10년 +9.7bp 상승.
  - 이 상승분이 **되돌려지면** 10년물이 유리(3개월 총수익 200.7bp 대 150.3bp).
  - **같은 폭이 더 오르면** 3년물이 유리(84.5bp 대 52.7bp).
- 금리가 그대로일 때, 10년 금리가 3년 금리보다 **1.2bp 넘게 더 오르면** 3년물이 유리.

시나리오는 기대 단기금리 경로를 고정하고 기간프리미엄만 움직인 결과. 채권은 곡선에서 만든 가상 지표물이며, 세금·거래비용은 반영하지 않음.

## 구성
| 부분 | 내용 | 상태 |
|---|---|---|
| `engine/` | 이표채 가격·경과이자, 보유수익 분해, 손익분기, 듀레이션·컨벡서티 | 검증 완료 |
| `loaders/` | 연준 GSW 무이표곡선(월말 1~120개월), 뉴욕연은 ACM 파일 | 검증 완료 |
| `acm/` | ACM 3단계 회귀 직접 구현, 공식치·`pyacm` 대조, 기간프리미엄 시나리오 | 검증 완료 (움직임 일치, 수준 차이 분석 중) |
| `examples/` | 합성 입력 예제, 미국 전 과정 시연, 그림 생성 | — |
| 한국 국고채 적용 | 지표종목 실데이터, 국내 가격 관례 | 진행 중 |

## 실행
```bash
pip install -r requirements.txt
python -m pytest -q                  # 원자료가 없으면 원자료 테스트는 skip
python -m examples.run_sample        # 합성 입력으로 분해표·손익분기 출력
```

미국 데이터 예제는 원자료 두 개를 `data/raw/us/`에 두어야 실행됨.
- 연준 [`feds200628.csv`](https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv)
- 뉴욕연은 [ACM Term Premium](https://www.newyorkfed.org/research/data_indicators/term-premia-tabs) `ACMTermPremium.xls`

```bash
python -m examples.acm_compare       # ACM 추정 → 뉴욕연은 대조·민감도
python -m examples.us_demo           # 기간프리미엄 시나리오 → 3년·10년 보유수익·손익분기
python -m examples.make_figures      # 위 그림 2장
```

## 방법
**보유수익 분해** (가격은 dirty, 매입가 P₀ 대비 보유기간 수익률)

| 항목 | 의미 |
|---|---|
| 캐리 | 매입수익률이 유지될 때 이표와 시간 경과로 얻는 수익 |
| 롤다운 | 잔존만기가 짧아진 지점의 금리를 오늘 곡선에서 읽어 재평가한 추가 수익 |
| 금리변화 | 시나리오 충격을 준 뒤의 추가 가격손익 |
| 총수익 | 세 항목의 합. 별도로 (이표 + 매도가 − 매입가) / 매입가와 대조 |

순서를 고정해 캐리와 롤다운의 중복 계산을 방지. 분해 구조는 Morgan Stanley·PIMCO의 자본시장 전망 방식을 참고.

**ACM** (Adrian·Crump·Moench, 2013): 무이표금리 주성분 → VAR(1) → 1개월 초과수익 회귀 → 위험가격 추정 → 만기별 적합금리·위험중립금리·기간프리미엄.

## 검증 요약
| 항목 | 결과 |
|---|---|
| 채권 가격 | 손계산 예제 1e-12, QuantLib `FixedRateBond` 1e-8 이내 |
| 분해 합계 | 직접 계산한 총수익과 1e-10 이내 |
| 듀레이션·컨벡서티 | ±1bp 재평가와 상대오차 1e-6 / 1e-4 이내 |
| GSW 곡선 재계산 | 공시 금리 383,222칸 중 99.96%가 반올림 오차 이내 |
| ACM 시뮬레이션 | 알려진 모형에서 생성한 자료로 위험중립 동학 복원 |
| ACM vs `pyacm` | 차이 4.8bp. 원인(VAR 절편 처리)을 찾아 같은 처리 시 8.6e-11bp 이내로 일치 |
| ACM vs 뉴욕연은 (10년, 785개월) | 적합금리 RMSE 0.9bp. 기간프리미엄 월간 변화 상관 0.998, 수준 RMSE 17.3bp |

전체 정의·가정·민감도·차이 원인 분석은 [`docs/DETAILS.md`](docs/DETAILS.md) 참고.

## 한계
- 미국 1년 미만 금리는 GSW 곡선의 외삽값.
- 가격 관례는 연 2회 복리(ICMA). 국내 민평식 관례는 한국 적용과 함께 구현 예정.
- ACM 파라미터는 전체 표본으로 한 번 추정. 매월 다시 추정하는 실시간 방식은 아님.
- 기간프리미엄 수준은 공식치와 차이가 있어, 시나리오에는 수준이 아니라 변화를 사용.

## 참고
- Morgan Stanley Wealth Management GIC, *Annual Update of GIC Capital Market Assumptions* (2025-03-27), p.12 Exhibit 19
- PIMCO, *Capital Market Assumptions* (2024-10), p.9
- Adrian, Crump & Moench (2013), *Pricing the Term Structure with Linear Regressions*, Journal of Financial Economics
- Gürkaynak, Sack & Wright (2007), *The U.S. Treasury Yield Curve: 1961 to the Present*
- 뉴욕연은, Treasury Term Premia

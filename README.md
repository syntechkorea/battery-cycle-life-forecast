<div align="center">

# ESS Battery Cycle Life Prediction

**초기 100사이클 데이터만으로 리튬이온 배터리 수명(80% EOL)을 조기 예측하고, 배치 간 일반화 한계를 정량 진단한 프로젝트**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-MIT--Stanford_(Nature_Energy_2019)-0F766E?style=flat-square)](https://data.matr.io/1/)
[![Task](https://img.shields.io/badge/Task-Regression_(MAPE)-4F46E5?style=flat-square)](#-성능-결과)

[핵심 결과](#-핵심-결과-요약) · [파이프라인](#-파이프라인-개요) · [EDA](#-eda-핵심-인사이트) · [모델링](#-모델링-및-검증-설계) · [오류 분석](#-오류-분석-cross-batch-shift) · [실행 방법](#-환경-설정-및-재현)

</div>

---

## 핵심 결과 요약

> **목적**: 배터리를 **처음 100사이클만** 돌려 보고, 방전 용량이 80%에 도달하는 시점(`cycle_life`)을 사전 예측합니다.  
> **검증 원칙**: 학습 배치(`Batch 1`)에서 **프로토콜 단위 중첩 교차검증**으로만 모델을 선택하고, 실험 시기가 다른 외부 배치(`Batch 2`, `Batch 3`)에서 **단 한 번 평가**해 배치 간 일반화 한계와 원인을 정량적으로 밝혔습니다.

| 평가 구간 | 셀 수 | MAPE (%) | 원논문(9.1%) 대비 | 핵심 해석 |
| :--- | :---: | :---: | :---: | :--- |
| **Train (Batch 1 Nested CV)** | 29셀 (16 프로토콜) | **9.27%** | +0.17%p | `Ridge (α=0.01)` + `dQ_log_var` 단독 |
| **Valid (Batch 1 Hold-out)** | 7셀 (4 프로토콜) | **8.47%** | −0.63%p | 동일 배치 내 미관측 프로토콜 일반화 확인 |
| **Test (Batch 3, newstructure)** | 44셀 | **12.22%** | +3.12%p | 학습 범위 내(27셀) **9.28%**, 범위 상단 외삽(17셀) 16.88% |
| **Test (Batch 2, 혼합 구조)** | 39셀 | **29.60%** | +20.50%p | 학습 범위 하단 기존 구조 30셀이 **전체 절대오차의 ~88%** 차지 |

<p align="center">
  <img src="results/figures/M1_pred_vs_actual.png" alt="예측 vs 실제 수명 (Batch 2 & Batch 3)" width="96%" />
  <br />
  <sub><b>M1. 예측 vs 실제 수명</b> — Batch 3는 대각선(y=x)에 밀집하지만, Batch 2의 기존 구조 30셀(392–514 사이클)은 학습 범위(534–1,054) 아래에 위치해 일관된 과대예측 편향을 보입니다.</sub>
</p>

---

## 파이프라인 개요

```mermaid
flowchart LR
    A["Raw .mat (HDF5)<br/>Batch 1 · 2 · 3"] --> B["품질 플래그 & 제외 규칙<br/>src/preprocess.py"]
    B --> C["초기 100사이클 피처<br/>dQ_log_var (src/features.py)"]
    C --> D["프로토콜 단위 중첩 CV<br/>Ridge α=0.01 (src/train.py)"]
    D --> E["외부 배치 단회 평가<br/>Batch 2 (39) · Batch 3 (44)"]
    E --> F["오류 & 분포 이동 진단<br/>M1~M3 · 민감도 분석"]
```

### 데이터셋 및 태스크 정의

- **데이터셋**: MIT-Stanford Battery Dataset ([Severson et al., *Nature Energy* 2019](https://doi.org/10.1038/s41560-019-0356-8))
- **학습 데이터**: `Batch 1` (2017-05-12) — 46셀 중 **36셀** 사용 *(용량 80% 미도달 검열 10셀 제외)*
- **평가 데이터**: `Batch 2` (2018-02-20) — 47셀 중 **39셀** 사용 *(`cycle_life` NaN 8셀 제외)*
- **추가 평가**: `Batch 3` (2018-04-12) — 46셀 중 **44셀** 사용 *(`cycle_life` NaN 2셀 제외)*
- **회귀 타깃 및 지표**: $y = \log_{10}(\text{cycle\_life})$ 로 학습 후 $\hat{y}_{\text{cycle}} = 10^{\hat{y}}$ 로 복원해 **MAPE (%)** 산출 *(기준 목표: 원논문 9.1%)*

---

## EDA 핵심 인사이트

> 전체 탐색 과정은 [`notebooks/01_EDA.ipynb`](notebooks/01_EDA.ipynb)와 [`results/eda_insights.md`](results/eda_insights.md)에 정리되어 있습니다.

<p align="center">
  <img src="results/figures/Q3_2_logvar_vs_life.png" alt="log10 Var(ΔQ) vs 수명" width="84%" />
  <br />
  <sub><b>Q3-2. log10 Var(ΔQ) vs 수명</b> — 초기 100사이클에서 방전 용량 자체는 거의 줄지 않지만, ΔQ(V) 곡선의 분산(<code>dQ_log_var</code>)은 세 배치 모두에서 수명과 일관된 강한 음의 상관을 보입니다 (Batch1 −0.844 / Batch2 −0.918 / Batch3 −0.762).</sub>
</p>

| 분석 항목 | 핵심 관찰 | 모델링 반영 결정 |
| :--- | :--- | :--- |
| **Cycle Life 분포** | 중앙값 `772.5 / 472 / 1,005.5`, 단수명(<500) `0% / 71.8% / 0%`. 통합 왜도 `1.04 → log10 후 0.03`. Batch 2는 기존 구조(392–514)와 `newstructure`(777–1,186) 두 군집으로 분리 | 타깃을 `log10(cycle_life)`로 변환하고 배치 간 일반화를 핵심 리스크로 설정 |
| **열화 곡선 & Knee** | Knee point는 수명의 75–80% 지점(이후 감소 ~10배 가속). 초기 100사이클 용량 변화는 `+1.4–2.4 mAh`로 미미하며 수명과의 ρ는 `+0.42 / −0.10 / −0.14` | 초기 용량 추세는 신호 부족, Knee는 미래 정보 누수 → **둘 다 피처 제외** |
| **ΔQ(V) 곡선 분석** | `ΔQ(V) = Q₁₀₀(V) − Q₁₀(V)`의 분산 로그(`dQ_log_var`)와 log 수명의 Pearson r = **−0.844 / −0.918 / −0.762** *(단, Batch 2 군집 내부 r은 −0.38 / −0.27)* | 용량 감소 전에도 곡선 형태에 수명 신호가 존재하며 세 배치에서 방향 일치 → **핵심 피처 채택** |
| **충전 속도 (C-rate)** | Batch 1 프로토콜별 평균 수명은 `1,074–546`이나 실측 C-rate vs 수명 ρ가 `−0.42 / +0.54 / −0.21`로 부호 반전. Batch 3 프로토콜은 Batch 1과 0/44 겹침 | 프로토콜 one-hot 금지, **프로토콜 단위 Group 분할** 적용 |
| **데이터 품질 & 중복** | ΔQ 계열 간 r `0.98–1.00`, `chargetime`과 `avgC_0to80_meas` r `−0.99`. Batch 2 `c41–c46`은 IR 전 구간 0. `max ΔQ > +2 mAh` 돌출 셀(Batch 2 4셀, Batch 3 8셀) 발견 | 신뢰 불가 정답·IR·중복 피처 제거. ΔQ 돌출 셀은 평가에 포함하고 별도 민감도 분석 수행 |

<details>
<summary><b>추가 EDA 시각화 펼치기 (Q1 · Q2 · Q3 · Q4 · Q5)</b></summary>
<br />
<table>
  <tr>
    <td><img src="results/figures/Q1_1_cycle_life_hist.png" alt="배치별 수명 분포" /><br /><sub>Q1-1. 배치별 Cycle Life 분포</sub></td>
    <td><img src="results/figures/Q2_1_capacity_fade.png" alt="열화 곡선" /><br /><sub>Q2-1. 방전 용량 열화 곡선</sub></td>
  </tr>
  <tr>
    <td><img src="results/figures/Q3_1_deltaQ_curves.png" alt="ΔQ(V) 곡선" /><br /><sub>Q3-1. ΔQ(V) = Q₁₀₀(V) − Q₁₀(V) 곡선</sub></td>
    <td><img src="results/figures/Q5_2_simpson_check.png" alt="심슨 역설 점검" /><br /><sub>Q5-2. 배치 간 심슨 역설(Simpson's Paradox) 점검</sub></td>
  </tr>
</table>
</details>

---

## 모델링 및 검증 설계

### 1. 피처 엔지니어링 (Leakage-Free)

모든 피처는 **cycle 100 이하** 데이터로만 계산합니다 (`cycle_life`, `n_cycles`, `knee` 절대 미사용).

| 구분 | 피처 | 정의 | 실험 결과 |
| :---: | :--- | :--- | :--- |
| **핵심** | `dQ_log_var` | $\log_{10} \text{Var}(Q_{100}(V) - Q_{10}(V))$ | **최종 채택** |
| 보조 | `avgC_0to80_meas` | cycle 10 실측 평균 충전 속도 (SOC 0→80%) | Batch 1 CV 악화 → 탈락 |
| 후보 | `Tavg_mean_2_100` | cycle 2–100 평균 온도 (배치별 r: `−0.16 / +0.39 / −0.01`) | Batch 1 CV 악화 → 탈락 |

- **제외 피처**: 절대 용량(`QD_c2`, 원값 `Qdlin` — 배치 혼합 시 가짜 상관), `IR` (Batch 2 일부 0), 배치별 부호 반전 피처(`QD` 추세, `dQ_skew/kurt`, `chargetime`), `dQ_log_var` 중복 피처, 프로토콜 one-hot, 정답 누수 피처(`n_cycles`, `knee`).
- *(투명성 메모)* 피처 후보는 DAY 1에서 세 배치의 상관을 함께 검토해 구성했으므로 Batch 2 MAPE는 다소 낙관적일 수 있습니다.

### 2. 모델 선택 및 누수 방지 검증

- **후보 모델**: `Dummy` (기준선), `ElasticNet`, `Ridge`, `RandomForest` — 모두 `StandardScaler + Model` Pipeline 적용
- **최종 모델**: **`Ridge (α = 0.01)` + `dQ_log_var` 단독**
  - Batch 1 중첩 CV MAPE만으로 선택: **Ridge 9.27%** < ElasticNet 9.34% < RandomForest 10.06% < Dummy 14.72%
  - 보조 피처(`avgC_0to80_meas`, `Tavg_mean_2_100`) 추가 시 세 모델 모두 CV MAPE 악화 (`9.27% → 9.85% / 9.79%`) — 전체 표: [`results/model_comparison.csv`](results/model_comparison.csv)
- **검증 설계**:
  - **Valid**: Batch 1(36셀)에서 프로토콜 단위 Hold-out (`GroupShuffleSplit`, seed 42 → **7셀 / 4프로토콜**)
  - **Train (CV)**: 나머지 **29셀 / 16프로토콜**에서 중첩 `GroupKFold` *(Outer 4-fold 평가, Inner 3-fold 하이퍼파라미터 탐색; 스케일러는 각 fold train에만 fit)*
  - **Test**: `Batch 2`(39셀)와 `Batch 3`(44셀)는 모델 확정 후 **단 1회** 평가

<p align="center">
  <img src="results/figures/M3_ablation.png" alt="모델 및 피처 단계별 비교" width="84%" />
  <br />
  <sub><b>M3. 모델 × 피처 단계 Ablation</b> — 단일 피처 <code>dQ_log_var</code> + 정규화 선형모델(Ridge)이 가장 낮은 CV 오차와 외삽 안정성을 보입니다.</sub>
</p>

---

## 성능 결과

> **Gap 규칙**: `Gap = 뒤 항목 MAPE − 앞 항목 MAPE` (단위: `%p`, `+`는 오차 증가) · 원본 표: [`results/model_performance.md`](results/model_performance.md)

### 표준 평가 (Batch 1 → Batch 2)

| 구분 | MAPE (%) | 비고 |
| :--- | :---: | :--- |
| **Train (Batch 1 CV)** | **9.27** | 프로토콜 GroupKFold 4-fold 평균 (중첩 CV) |
| **Valid (Batch 1 Hold-out)** | **8.47** | 프로토콜 단위 hold-out 7셀 / 4프로토콜 |
| **Test (Batch 2)** | **29.60** | 39셀 (ΔQ 양수 돌출 셀 포함) |
| **Gap (Train − Valid)** | −0.80 | `Valid − Train` *(Valid 7셀 표본이 작아 과적합 단정 유보; LOPO CV 범위 1.56%–26.35%)* |
| **Gap (Valid − Test)** | +21.14 | `Test − Valid` — **배치 간 일반화 저하 확인** |
| **Gap (Target − Test)** | +20.50 | `Test − 9.1%` *(원논문 목표 9.1% 미달성)* |

### Batch 3 추가 검증 및 민감도

| 평가 항목 | MAPE (%) | 비고 |
| :--- | :---: | :--- |
| **Test (Batch 3)** | **12.22** | 44셀 전체 (`Gap vs Target`: `+3.12%p`, `Gap vs Batch 2`: `−17.39%p`) |
| **ΔQ 돌출 셀 제외 시 (민감도)** | Batch 2: `30.74` / Batch 3: `10.77` | 각각 4셀 / 8셀 제외 ([`results/sensitivity_protrusion.csv`](results/sensitivity_protrusion.csv)) — Batch 2 오차의 주원인 아님 |

---

## 오류 분석 (Cross-Batch Shift)

학습 29셀의 수명 범위는 **534–1,054 사이클**입니다.

<p align="center">
  <img src="results/figures/M2_error_by_cell.png" alt="셀별 예측 오차 분석" width="96%" />
  <br />
  <sub><b>M2. 셀별 상대 오차 분석</b> — Batch 2 기존 구조 30셀이 전부 양(+)의 방향(과대예측)으로 치우쳐 있습니다.</sub>
</p>

### Batch 2 구간별 오차 분해 (39셀, 전체 MAPE 29.60%)

| 셀 무리 | 셀 수 | 실제 수명 범위 | MAPE (%) | 오차 방향 |
| :--- | :---: | :---: | :---: | :--- |
| **기존 구조 (학습 범위 아래)** | 30 | 392–514 | **33.88** | **30셀 전부 과대예측** *(전체 절대오차의 ~88%)* |
| `newstructure` (학습 범위 안) | 7 | 777–1,029 | 18.01 | 7셀 중 6셀 과대예측 |
| `newstructure` (학습 범위 위) | 2 | 1,140–1,186 | 6.07 | 2셀 모두 과소예측 |

### 핵심 진단

1. **오차 집중 구간**: Batch 2 최대 오차 5셀(`b2c6`, `b2c15`, `b2c18`, `b2c2`, `b2c19`, `+44% ~ +66%`)이 모두 학습 최솟값(534) 아래의 기존 구조 무리에 속합니다. 이 무리 내부에서 `dQ_log_var`와 log 수명의 상관도 `−0.81 → −0.375`로 급감합니다.
2. **Batch 3 일관성**: `newstructure`로만 구성된 Batch 3(44셀)은 학습 범위 내 27셀에서 **MAPE 9.28%**로 원논문(9.1%)에 근접하며, 오차의 대부분은 학습 범위 상단(1,642–1,935) 외삽 17셀(`16.88%`, 13셀 과소예측)에서 발생합니다.
3. **체계적 편향 확인 *(진단 전용)***: Batch 2 정답 기준으로 단일 상수 log 오프셋만 보정해도 MAPE가 `~10.2%`까지 감소합니다. 즉, Batch 2 오차의 상당 부분은 무작위 분산이 아니라 **배치 간 단방향 편향(batch shift)**입니다 *(정답을 사용한 진단 수치이며 모델 성능이 아님)*.

### 원인 가설 및 향후 개선 방향 *(누수 방지를 위해 본 실험에는 미적용)*

- **원인 가설**: ① 셀 구조·시험 시기 변화에 따른 `ΔQ`–수명 관계 이동, ② 검열 셀(Batch 1 10셀) 제외로 인한 학습 범위 협소화 및 외삽, ③ 상관 약화 시 학습 평균으로의 회귀(Regression to the Mean).
- **개선 방향**: 배치/셀 구조 메타정보 반영 또는 소수 캘리브레이션 셀 기반 보정, 검열 셀을 살리는 **생존분석(Survival Analysis)** 타깃 도입, 더 넓은 수명 스펙트럼의 학습 데이터 확보.

---

## ESS 도메인 해석 및 실배포 고려사항

- **의사결정 가치**: 초기 100사이클만으로 단수명 셀을 **조기 선별**하고 **교체 시점을 사전 계획**할 수 있습니다. ESS에서 배터리 교체 비용은 CAPEX의 30–40%(1 MWh 기준 셀 교체만 `$30,000–$80,000`)에 달하므로 조기 예측 정확도가 곧 운영 비용 절감으로 직결됩니다.
- **실배포 시 필수 보완 요소**:
  - **OOD(Out-of-Distribution) 경고**: 입력 `dQ_log_var` 및 셀 조건이 학습 범위를 벗어나면 예측 신뢰도 저하를 경고
  - **불확실성 구간(Prediction Interval)**: 점 예측 대신 상·하한 구간 제공
  - **현장 운영 데이터 재학습**: 실험실 고정 급속충전 프로토콜에서 실제 ESS 운전 프로파일로의 도메인 적응

---

## 저장소 구조

```text
├── data/
│   └── README.md                        # 원본 .mat 다운로드(data.matr.io) 및 캐시 생성 안내
├── notebooks/
│   ├── 01_EDA.ipynb                     # 데이터 로드, 제외 규칙, Q1~Q5 탐색 분석
│   ├── 02_feature_engineering.ipynb     # 피처 생성, 제외 근거, 데이터 누수 점검
│   └── 03_modeling.ipynb                # 프로토콜 Group 분할, 모델 비교, 최종 평가, 오류 분석
├── src/
│   ├── load_data.py                     # .mat(HDF5) → data/cache/b1~b3.pkl
│   ├── preprocess.py                    # 셀 품질 플래그 → data/cache/cell_flags.csv
│   ├── features.py                      # 초기 100사이클 피처 표 및 제외 규칙
│   ├── train.py                         # 중첩 GroupKFold 학습 및 Batch 2/3 평가 파이프라인
│   ├── eda_utils.py                     # ΔQ(V), 실측 충전 전류 계산 유틸리티
│   └── plots.py                         # 모델링 시각화 M1~M3 생성
├── results/
│   ├── model_performance.csv (.md)      # 표준 성능 표
│   ├── model_comparison.csv             # 모델 × 피처 단계 비교표
│   ├── sensitivity_protrusion.csv       # ΔQ 돌출 셀 민감도 분석
│   ├── predictions_*.csv                # Hold-out / Batch 2 / Batch 3 셀별 예측 결과
│   └── figures/                         # EDA(Q1~Q5) 및 모델링(M1~M3) 그래프 (.png)
├── requirements.txt
└── README.md
```

---

## 환경 설정 및 재현

```bash
git clone https://github.com/syntechkorea/battery-cycle-life-forecast.git
cd battery-cycle-life-forecast
pip install -r requirements.txt

# 1) data/README.md 안내에 따라 data.matr.io에서 원본 .mat 파일 3개를 data/에 배치
# 2) 캐시 및 셀 품질 플래그 생성 (프로젝트 루트 기준)
python -m src.load_data      # → data/cache/b1~b3.pkl
python -m src.preprocess     # → data/cache/cell_flags.csv

# 3) 학습·평가 실행 → results/ 에 성능 표·예측 CSV·그림 자동 저장
python -m src.train
```

---

## 참고문헌 & 작성자

- **Paper**: Severson, K. A. et al. (2019). *Data-driven prediction of battery cycle life before capacity degradation.* **Nature Energy**, 4, 383–391.
- **Author**: **구태우** ([@syntechkorea](https://github.com/syntechkorea)) — EDA, 피처 엔지니어링, 누수 방지 검증 설계, 모델 개발 및 Cross-Batch 오류 분석

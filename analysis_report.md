# Give Me Some Credit (`SeriousDlqin2yrs`) 불균형 신용평가 종합 분석 보고서

## 1. 이 연구가 풀려는 문제 (연구 개요)
- **데이터셋**: `givemesomecredit.csv` (150,000명 고객 × 9개 정보)
- **맞춰야 할 정답 (`SeriousDlqin2yrs`)**: 앞으로 2년 안에 90일 이상 심각하게 돈을 연체할지 여부
  - 돈을 잘 갚는 정상 고객(`0`): **139,974명 (93.316%)**
  - 크게 연체한 고객(`1`): **10,026명 (6.684%)**
  - **쏠림 정도(불균형 비율, IR)**: **13.9611 대 1** (정상 고객이 연체자보다 약 14배 많음)
- **왜 어렵나요?**: 정상 고객이 93.3%나 되기 때문에 AI가 공부 없이 "전부 정상"이라고만 답해도 정확도가 93.3% 나옵니다. 하지만 은행은 6.7%의 연체자를 놓치면 큰 손실을 입으므로, 정확한 연체자 구별 능력이 필요합니다.
- **참고 논문 기준점**:
  - **NOTE** (*Nature Scientific Reports*, 2024): 오토인코더(`NSA`) + 생성 AI(`cWGAN-GP`)로 균형 데이터에서 Random Forest AUROC `0.9837` 달성
  - **NATE** (*PLOS ONE*, 2024): `SMOTE` 오버샘플링(50:50) + Gradient Boosting으로 AUROC `0.9649`, MCC `0.8104`, F1 `0.9072` 달성

![Class Imbalance & PCA](figures/fig01_class_imbalance_and_pca.png)

---

## 1.5 전체 프로젝트 진행 흐름 (7단계 파이프라인 및 설계 이유)
본 프로젝트는 **데이터 오류 탐지 → 무누수 전처리 → 딥러닝 잠재특성·생성형 오버샘플링 → 논문/실전 이중 검증 → 통계·XAI 검증 → 발표·배포 패키징** 순서로 체계화했습니다.

```
[Step 1] 데이터 포렌식 (step1_eda_and_forensics.py)
   └─▶ 결측 0개 착시 규명(6638/6746 대체소득, DebtRatio 단위 혼재, 60일+ 은닉 연체, 96/98 코드)
[Step 2] 전처리·피처 공학 Ablation (step2_preprocessing_and_fe.py)
   └─▶ P0(원본) ~ P5(19개 도메인 피처) 5-Fold 무누수 비교로 전처리 효과 정량화
[Step 3] 잠재특성 추출 & 생성형 AI (step3_latent_and_cwgan.py)
   └─▶ NSA·VAE 학습 및 cWGAN-GP (150 에포크 + log1p + 정수 반올림)로 연체자 129,948명 합성
[Step 4] NATE·NOTE·V-NOTE+ 및 실전 홀드아웃 검증 (step4_nate_note_benchmarks.py)
   └─▶ 프로토콜 A(논문 1:1 균형 CV) + 프로토콜 B(진짜 고객 3만 명 무누수 Holdout & 컷오프 보정)
[Step 5] 비모수 통계 검정 & 설명가능 AI (step5_xai_and_statistics.py)
   └─▶ Friedman χ² 순위 검정 + Monte-Carlo Shapley 전역/국소 워터폴 + PDP 비선형 곡선
[Step 6] 시각화 한글화 & 발표·보고서 자동화 (step6_generate_pptx_and_html.py)
   └─▶ 12개 차트 맑은 고딕 한글화 + 15슬라이드 PPTX / HTML5 덱 / 종합 보고서 생성
[Step 7] 실무 배포용 joblib 패키징 (step7_export_models_joblib.py)
   └─▶ 전처리기·NSA/VAE·단일 모델 6종·Stacking 앙상블 번들 `.joblib` 내보내기 및 재로드 추론 검증
```

---

## 2. 데이터 속 숨겨진 특이 분포 4가지: 관측 사실 vs 도메인 추정
원자료에 명시적 결측치(`NaN`)는 `0개`지만, 분포 점검 결과 아래와 같은 **특이 패턴이 관측**되었으며 그 발생 경위와 의미를 도메인 관점에서 **추정·해석**하여 피처에 반영했습니다.

1. **`MonthlyIncome`(월소득) 특정 값 집중**:
   - **[관측]** `MonthlyIncome == 6638`: **16,634명** (`21~67세`, 평균 `45.35세`, 연체율 **8.29%**) / `MonthlyIncome == 6746`: **13,103명** (`33~109세`, 평균 `70.34세`, 연체율 **2.21%**).
   - **[추정]** 총 29,737명의 원자료 작성 과정에서 연령대별 평균·대표 대체값이 사전에 입력된 경위로 추정합니다.
2. **`DebtRatio`(부채비율) 고값 구간**:
   - **[관측]** 집중 소득 및 `0`원 구간 중 `DebtRatio > 100`인 경우가 **24,380건** 관측됩니다(`6638` 그룹 중앙값 `1467.0`).
   - **[추정]** 비율이 아니라 매월 내는 **실제 월 부채 금액**이 기록된 것으로 해석해 비율 단위로 환산 추정(`True_DebtRatio_Est`)했습니다.
3. **`CombinedDefaulted=1 & PastDue_30-59=0` 플래그 조합**:
   - **[관측]** 단기·과거 연체 모두 0군(119,637명): **2.73%** / 30~59일 단기 연체군(23,982명): **20.79%** / `CD=1 & PD30=0` 조합(6,381명): **27.85%** (무연체 대비 10.2배).
   - **[추정]** 30~59일 단기 연체는 없으나 통합 과거 연체 플래그(`CD=1`)가 켜진 것은 **60~89일 또는 90일+ 장기 연체 이력이 통합 플래그에 반영된 신호**로 해석했습니다.
4. **신용조회 특수 코드(`96/98`) & 한도소진율(`RevUtil`) 구간별 연체율**:
   - **[관측]** `PastDue_30-59 ∈ {96, 98}`(269명) 연체율 **54.65%**, `RevUtil 1~2`(2,950명) **40.10%**, `RevUtil > 10`(241명) **7.05%** 관측.

![Data Forensics](figures/fig02_data_forensics_anomalies.png)
![Correlations and Distributions](figures/fig03_correlation_and_distributions.png)

---

## 2.5 사용한 기능(전처리·피처·샘플러)과 비교 모델군 선정 이유

### ① 전처리·피처 공학 파이프라인 (`P0 ~ P5`) 및 변환 후 총 19개 입력 피처 (`common.py`)
- **`P0_Raw` → `P1_Standard` → `P2_Robust` → `P3_Quantile_YeoJohnson`**: 스케일링 기법(표준화 vs 중앙값·IQR vs 분위수 정규 변환)에 따른 모델 반응 차이를 확인하기 위해 배치했습니다. `LR`의 AUROC는 `0.7241(원자료) → 0.8026(표준화) → 0.8485(P5)`(PR-AUC `0.1728 → 0.3359`)로 크게 올랐으나, `HistGB`는 `0.8556(원자료) → 0.8561(P5)`로 변화가 작았습니다. 즉 **전처리 개선 폭은 모델 패밀리마다 다르며, 모든 모델에 일반화하거나 19개 입력 각각의 독립 기여로 해석할 수 없습니다.**
- **`P5_FullFeatureEng` (변환 후 총 19개 입력 변수)**: 기존 8개 입력에 19개를 추가한 것이 아니라, **원자료 8개 입력을 정제·플래그화·결합해 새로 구성한 총 19개 입력**입니다.

| 순번 | 피처명 (`P5` 입력) | 한글 의미 | 원본 출처 | 전처리·변환 수식 (`common.py`) | 설계 근거 (관측 사실 vs 도메인 추정 구분) |
|---:|---|---|---|---|---|
| 1 | `RevUtil_Clipped` | 카드 한도소진율(상한) | `RevUtil` | `clip(RevUtil, 0.0, 1.5)` | 1.5(150%) 초과 극단값 절단으로 선형 왜곡 완화 |
| 2 | `Log1p_RevUtil` | 로그 한도소진율 | `RevUtil` | `log1p(clip(RevUtil, 0.0, 10.0))` | 원자료 왜도(`97.8`)를 완만하게 압축 |
| 3 | `Is_RevUtil_Over1` | 한도 100% 초과 여부 | `RevUtil` | `(RevUtil > 1.0).astype(float)` | [관측] `1~2` 구간의 높은 연체율(`40.10%`) 경계 분리 |
| 4 | `RevUtil_Anomaly_GT10` | 한도소진율 고값 플래그 | `RevUtil` | `(RevUtil > 10.0).astype(float)` | [관측] `>10` 구간(241명) 연체율(`7.05%`) 반전 현상 분리 |
| 5 | `Age` | 신청자 나이(보정) | `age` | `clip(age, 18.0, 100.0)` | 비현실적 하한/상한 클리핑(원자료 0세·고령 이상값 대응) |
| 6 | `PastDue_30_59_Clean` | 30~59일 연체 횟수(정제) | `PastDue_30-59` | `96·98 → 13.0` 치환 | [추정] 특수 코드를 최대 연체 상한 `13`으로 치환해 선형 왜곡 차단 |
| 7 | `Is_BureauCode_96_98` | 특수값 `96/98` 여부 | `PastDue_30-59` | `isin([96, 98]).astype(float)` | [관측] `96/98` 코드(269명)의 `54.65%` 고위험 정보 보존 |
| 8 | `CombinedDefaulted` | 과거 연체 이력 플래그 | `CombinedDefaulted` | 원자료 이진(`0/1`) 그대로 사용 | 타겟과 가장 높은 스피어만 상관(`+0.314`)의 핵심 이력 |
| 9 | `CombinedCreditLoans` | 보유 대출·신용카드 유무 | `CombinedCreditLoans` | 원자료 이진(`0/1`) 그대로 사용 | 여신 거래 보유 여부 이진 지표 |
| 10 | `SevereDelinq_60plus_Only` | 단기 0·과거연체 1 조합 | `CD`, `PastDue_30-59` | `((CD == 1) & (PD30 == 0))` | [관측] 6,381명 `27.85%` 연체율 / [추정] 60일+ 장기 연체 신호 |
| 11 | `Delinq_Intensity_Score` | 종합 연체 강도 점수 | `CD`, `PD30`, `Severe60` | `CD + log1p(PD30정제) + 2*Severe60` | 단기 빈도 + 과거/심각 이력을 가중 합산한 누적 강도 점수 |
| 12 | `True_DebtRatio_Est` | 추정 부채비율 | `DebtRatio`, `MonthlyIncome` | `Inc∈(6638, 6746, 0) & DR>5`면 `DR/max(Inc,1)`, 외 `clip(DR,0,10)` | [관측] 집중·0소득군 `DR>100` / [추정] 달러 부채를 추정 비율로 환산 |
| 13 | `Log1p_DebtRatio` | 로그 원자료 부채비율 | `DebtRatio` | `log1p(max(DebtRatio, 0.0))` | 원자료 크기 정보(왜도 `95.2`)를 로그 스케일로 함께 보존 |
| 14 | `Log1p_MonthlyIncome` | 로그 월소득 | `MonthlyIncome` | `log1p(max(MonthlyIncome, 0.0))` | 고소득 꼬리 분포(왜도 `127.6`) 압축 |
| 15 | `Is_Income_Imputed` | 월소득 집중값 플래그 | `MonthlyIncome` | `((Inc == 6638) | (Inc == 6746))` | [관측] 29,737명 특정값 집중 / [추정] 사전 대체 입력군 분리 |
| 16 | `Income_Per_Capita` | 1인당 가구 소득(로그) | `MonthlyIncome`, `Dependents` | `log1p(max(Inc,0) / (1 + clip(Dep,0,10)))` | 부양가족 수를 반영한 실질 가처분 여력 추정 |
| 17 | `Dependents_Clean` | 부양가족 수(정제) | `NumberOfDependents` | `clip(Dependents, 0.0, 10.0)` | 극단 부양가족 수(`max 20`)를 `10` 상한으로 절단 |
| 18 | `High_Util_x_Delinq` | 한도×연체 결합 위험 | `RevUtil_Clipped`, `CD`, `Severe60` | `RevUtil_Clipped * (CD + 0.5*Severe60)` | 높은 한도소진과 연체 이력이 동시에 겹치는 상호작용항 |
| 19 | `Young_High_Util` | 청년층 고한도 소진 | `RevUtil_Clipped`, `age` | `(max(0, 45 - age) / 25) * RevUtil_Clipped` | 45세 미만 상대 저연령층의 고한도 소진 위험 반영 |

### ② 잠재 특성 추출기 4종 선정 이유 (`step3_latent_and_cwgan.py`)
| 추출 기법 | 구조 및 작동 원리 | 비교 실험군 선정 이유 |
|---|---|---|
| **`PCA`** | 직선(선형) 직교 투영 2차원 축약 | 고전적 선형 기준선 (비선형 신용 패턴 포착 한계 대조용) |
| **`rSVD`** | 무작위 특이값 분해 (`Randomized SVD`, `n_iter=7`) | NOTE 논문의 고속 선형 차원축소 비교군 재현 |
| **`NSA`** | `19→64→24→2` 비모수 적층 오토인코더 (`LayerNorm+GELU`) | NOTE 논문 핵심 모듈 — 비선형 고정점 잠재 위험 점수(`en1`, `en2`) 추출 |
| **`VAE`** | `19→64→24→μ,logσ²(2)` 변분 오토인코더 (`β≤0.08 KL`) | NOTE 논문 향후과제(Future Work) 구현 — 확률적 잠재구름(`z1`, `z2`)으로 `NSA` 보완 |

### ③ 불균형 해결 전략(샘플러 10종) 선정 이유 (`samplers.py`, `step4`)
- **기준선 및 비용민감 학습**: `None (Original)`(현실 14:1 분포 보존), `ClassWeight_Balanced`(데이터 변형 없이 소수 클래스 오분류 패널티 가중 — 실무 표준 기준선).
- **언더샘플링(속도 vs 정보손실 비교)**: `RUS (1:1)`(무작위 제거 기준선), `NearMiss-1 (1:1)`(NATE 논문 고속 방식 — 소수 클래스와 가까운 정상인만 남기는 전략의 실전 부작용 검증용).
- **전통적 k-NN 기반 오버샘플링**: `SMOTE (1:1)`, `SMOTE (1:3 Modest)`(과적합 완화 비율 비교), `Borderline-SMOTE`(경계선 DANGER 샘플만 집중 보간), `ADASYN`(어려운 소수 샘플 가중 보간), `SMOTE+Tomek`(생성 후 경계 노이즈 제거).
- **심층 생성 모델**: `cWGAN-GP / V-NOTE+`(조건부 Wasserstein GAN + Gradient Penalty + Auxiliary Classifier — 클래스 중첩을 피하면서 다변수 결합 분포·이산형·이진형 동시 생성).

### ④ 분류 모델군(11개 단일 모델 + 2개 앙상블) 선정 이유 (`models.py`, `step4`)
선행 논문(NATE·NOTE)의 **모든 대표 패러다임**을 망라하면서 대용량(최대 28만 건) 학습 속도와 실무 적정성을 검증하도록 구성했습니다:
1. **선형·모수 모델군 (`LR`, `LDA`, `NB`)**:
   - `LR`(로지스틱 회귀): 금융권 스코어카드의 표준 해석 기준선 (전처리·피처 공학의 선형 분리력 향상 폭 측정).
   - `LDA` / `NB`(가우시안 나이브 베이즈): 정규분포·독립성 가정 기반 모수 모델이 비정규·이산형 신용 데이터에서 겪는 한계 대조용.
2. **거리·단일 비선형 모델군 (`KNN`, `DT`)**:
   - `KNN`(k-최근접 이웃, `k=25`): SMOTE와 동일한 '유클리드 거리' 가정이 고차원·중첩 신용 데이터에서 갖는 차원의 저주 확인.
   - `DT`(단일 결정트리): 불균형에서 분산이 큰(`0.6939`) 단일 트리가 앙상블(`0.85+`, `0.989`)을 통해 어떻게 극적으로 안정화되는지 비교.
3. **배깅(Bagging) 트리 앙상블 (`RF`, `ET`)**:
   - `RF`(Random Forest) & `ET`(ExtraTrees): NOTE 논문의 최고 성과 모델군(RF `0.9837`) 직접 재현 및 무작위 분할(`ET`)의 분산 감소 효과 비교.
4. **부스팅(Boosting) 트리 앙상블 (`GB`, `HistGB`)**:
   - `GB`(Gradient Boosting): NATE 논문의 최고 성과 모델(`0.9649`) 재현 및 높은 PR-AUC/정밀도 확인.
   - `HistGB`(Histogram Gradient Boosting): `GB`의 느린 연산(`39~90초`)을 히스토그램 빈(Bin) 분할로 **1~5초대로 수십 배 단축**하면서도 AUROC 최고 성능(`0.9897`)을 내는 실무 핵심 후보.
5. **딥러닝 및 이기종 앙상블 (`DeepMLP`, `SoftVoting`, `StackingEnsemble`)**:
   - `DeepMLP`(`_DeepTabNet` ResNet형 PyTorch MLP, CUDA 학습): 정형 데이터에서 딥러닝이 트리 모델 대비 갖는 장단점 확인 및 메타 앙상블 다양성 확보.
   - `SoftVoting`(프로토콜 A: RF 25% + ET 25% + HistGB 35% + DeepMLP 15%) & `StackingEnsemble`(프로토콜 B: 5종 기반 모델 예측확률을 Meta-LR로 최적 결합 — 실전 테스트 **AUROC `0.8600` 1위**).

---

## 3. 데이터 청소 및 새 힌트(피처 엔지니어링) 비교 (5-Fold 무누수 CV)
데이터를 아무것도 손대지 않은 상태(`P0_Raw`)부터 함정을 정리하고 19개 힌트를 추가한 상태(`P5_FullFeatureEng`)까지 6단계를 공정하게 비교했습니다. 그 결과 기본 직선 모델(`LR`)의 점수가 `0.7241` → **`0.8485`**로 크게 올랐고, `HistGB`가 **`0.8561`**을 기록했습니다.

| Pipeline | NumFeatures | Model | AUROC_OOF | PR_AUC | KS | F1_Opt | MCC_Opt | Runtime_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0_Raw | 8 | LR | 0.7241 | 0.1728 | 0.3265 | 0.2379 | 0.1752 | 11.0700 |
| P0_Raw | 8 | RF | 0.8553 | 0.3492 | 0.5611 | 0.4136 | 0.3695 | 4.0100 |
| P0_Raw | 8 | GB | 0.8555 | 0.3435 | 0.5614 | 0.4144 | 0.3709 | 66.0000 |
| P0_Raw | 8 | HistGB | 0.8556 | 0.3447 | 0.5620 | 0.4145 | 0.3715 | 1.6700 |
| P1_Standard | 8 | LR | 0.8026 | 0.2451 | 0.5062 | 0.3475 | 0.3110 | 1.7100 |
| P1_Standard | 8 | RF | 0.8554 | 0.3492 | 0.5598 | 0.4136 | 0.3708 | 4.3900 |
| P1_Standard | 8 | GB | 0.8549 | 0.3455 | 0.5608 | 0.4136 | 0.3706 | 69.9700 |
| P1_Standard | 8 | HistGB | 0.8553 | 0.3441 | 0.5603 | 0.4141 | 0.3705 | 1.8100 |
| P2_Robust | 8 | LR | 0.7960 | 0.2351 | 0.4840 | 0.3350 | 0.2947 | 34.1900 |
| P2_Robust | 8 | RF | 0.8552 | 0.3491 | 0.5600 | 0.4130 | 0.3689 | 4.6900 |
| P2_Robust | 8 | GB | 0.8557 | 0.3450 | 0.5617 | 0.4140 | 0.3704 | 72.7100 |
| P2_Robust | 8 | HistGB | 0.8556 | 0.3447 | 0.5620 | 0.4145 | 0.3715 | 1.3300 |
| P3_Quantile_YeoJohnson | 8 | LR | 0.8307 | 0.3015 | 0.5258 | 0.3938 | 0.3500 | 2.5700 |
| P3_Quantile_YeoJohnson | 8 | RF | 0.8552 | 0.3489 | 0.5607 | 0.4136 | 0.3695 | 4.6700 |
| P3_Quantile_YeoJohnson | 8 | GB | 0.8557 | 0.3448 | 0.5620 | 0.4141 | 0.3706 | 84.8300 |
| P3_Quantile_YeoJohnson | 8 | HistGB | 0.8556 | 0.3447 | 0.5620 | 0.4145 | 0.3715 | 1.8300 |
| P4_DomainCleaned | 15 | LR | 0.8463 | 0.3244 | 0.5415 | 0.4026 | 0.3581 | 1.7200 |
| P4_DomainCleaned | 15 | RF | 0.8557 | 0.3502 | 0.5616 | 0.4138 | 0.3708 | 4.8700 |
| P4_DomainCleaned | 15 | GB | 0.8559 | 0.3452 | 0.5630 | 0.4144 | 0.3709 | 99.8300 |
| P4_DomainCleaned | 15 | HistGB | 0.8561 | 0.3455 | 0.5621 | 0.4149 | 0.3730 | 1.4900 |
| P5_FullFeatureEng | 19 | LR | 0.8485 | 0.3359 | 0.5465 | 0.4097 | 0.3665 | 8.1200 |
| P5_FullFeatureEng | 19 | RF | 0.8556 | 0.3482 | 0.5613 | 0.4108 | 0.3662 | 9.7200 |
| P5_FullFeatureEng | 19 | GB | 0.8552 | 0.3455 | 0.5618 | 0.4133 | 0.3712 | 153.4000 |
| P5_FullFeatureEng | 19 | HistGB | 0.8561 | 0.3453 | 0.5624 | 0.4138 | 0.3708 | 1.6300 |

![Preprocessing Ablation](figures/fig04_preprocessing_fe_ablation.png)

---

## 4. `NSA`, `V-NOTE+`, `cWGAN-GP` 심층 분석 & 에포크·유사도 범위 구분

### 4.1 `NSA` vs `V-NOTE+` 아키텍처 및 생성 분포 품질 실험 (`Step 3`, `150 에포크`)
- **`NSA` (`NonParametricStackedAutoencoder`)**: `입력(19) → 64 → 24 → 잠재(2) → 24 → 64 → 복원(19)` 대칭 적층 구조(`LayerNorm + GELU`)로 비선형 종합 위험 패턴 `en1, en2`를 추출합니다.
- **`V-NOTE+`**: `P5(총 19개 변환 입력)` + `NSA(고정점 en1, en2)` + `VAE(확률분포 z1, z2)`를 결합한 23차원 표현입니다.
- **생성 분포 품질 실험 (`Step 3` 설정 = `150 에포크 + log1p + np.round`)**:
  - 비평자 전체 분포 거리(`Critic W1`): `0.1853` (`60 ep`) → **`0.1148` (`150 ep`)**
  - `PD30` 1D-Wasserstein 거리: `0.1504` → **`0.1067`**
  - **주의(설정 구분)**: `150 에포크 + 정수 반올림`은 **생성 품질 검증(`Step 3`, `fig05~06`)의 설정**입니다. 반면 `Step 4` 분류 벤치마크의 **`V-NOTE+ CV`는 `48 에포크`**, **홀드아웃 `cWGAN`은 `45 에포크`** 설정으로 학습되었으며, 생성 품질 개선을 홀드아웃 확률 개선이나 금융 규제 통과의 직접 증거로 쓸 수 없습니다.

| feature | real_mean | syn_mean | real_std | syn_std | wasserstein_1d |
| --- | --- | --- | --- | --- | --- |
| RevUtil | 0.7070 | 0.7069 | 0.3916 | 0.3867 | 0.0129 |
| Age | 45.9265 | 47.6024 | 12.9152 | 12.6959 | 1.7078 |
| PastDue_30_59 | 1.1430 | 1.1216 | 1.9757 | 1.8530 | 0.1067 |
| DebtRatio_Log | 1.3564 | 1.4094 | 2.4210 | 2.4562 | 0.0721 |
| MonthlyIncome_Log | 8.4027 | 8.4142 | 0.9844 | 0.9662 | 0.0356 |
| Dependents | 0.9313 | 0.9226 | 1.2149 | 1.2305 | 0.0359 |
| en1 | 0.3113 | 0.3066 | 0.7361 | 0.7327 | 0.0136 |
| en2 | -0.3323 | -0.3233 | 0.5631 | 0.5486 | 0.0153 |
| CombinedDefaulted | 0.6744 | 0.6686 | 0.4686 | 0.4707 | 0.0058 |
| CombinedCreditLoans | 0.6530 | 0.6520 | 0.4760 | 0.4764 | 0.0010 |

![cWGAN Convergence](figures/fig05_cwgan_training_convergence.png)
![Real vs Synthetic](figures/fig06_real_vs_synthetic_distributions.png)

### 4.2 오버샘플링 분포 유사도가 홀드아웃 분류 성능에 미치는 실제 영향
1. **`SMOTE 1:1` 대비 `cWGAN`의 홀드아웃 방어 효과**:
   - 원본 비율 홀드아웃(3만 명)에서 `HistGB + SMOTE 1:1`은 **AUROC `0.8498` / PR-AUC `0.3317` / KS `0.5562` / Brier `0.10616`**으로 증강 없음(`AUROC 0.8594`, `Brier 0.05095`) 대비 모든 지표가 하락했습니다.
   - 반면 `HistGB + cWGAN (45ep)`은 **AUROC `0.8596` / Brier `0.05131`**로 증강 없음과 동등한 수준을 유지했으나, PR-AUC(`0.3455`)는 증강 없음(`0.3524`)이나 `GB`(`0.3580`)를 넘지 못했습니다.
2. **트리 모델에서의 수렴 후 포화**:
   - 트리 기반 모델은 `PD30 >= 0.5` 같은 임계 분할을 사용하므로, 일단 GAN이 수렴한 이후에는 에포크를 더 늘리거나 정수로 반올림해도 홀드아웃 분류 AUROC가 추가 상승하지 않습니다.

---

## 5. 프로토콜 A (합성 표본 포함 균형 CV) 결과 — 조건 및 한계 명시

> [!WARNING]
> **프로토콜 A 평가 조건의 한계**: 프로토콜 A(`step4_nate_note_benchmarks.py`)는 전체 150,000명 데이터로 잠재변수(`PCA`/`rSVD`/`NSA`/`VAE`)와 합성 표본을 먼저 생성한 뒤 `K-Fold CV`를 수행합니다. 즉 **검증 폴드 원자료가 잠재변수·생성 과정에 관여하고 검증 폴드 안에도 합성 표본이 포함**됩니다. 따라서 아래 **`0.9897`은 해당 균형 CV 조건에서의 AUROC**이며, 이를 '정확도 99%'나 '동일 조건 선행 논문 기록 경신'으로 해석할 수 없습니다.

### 5.1 원본 데이터(14 대 1) 그대로 학습한 10개 모델 성적
| Model | Accuracy | AUROC | PR_AUC | MCC | F1 | Runtime_sec |
| --- | --- | --- | --- | --- | --- | --- |
| LR | 0.9341 | 0.8463 | 0.3244 | 0.1863 | 0.1331 | 0.9800 |
| LDA | 0.9269 | 0.8419 | 0.3191 | 0.2869 | 0.3118 | 0.3000 |
| NB | 0.9163 | 0.8205 | 0.2824 | 0.2988 | 0.3430 | 0.1000 |
| KNN | 0.9327 | 0.7973 | 0.2768 | 0.2170 | 0.1917 | 41.5300 |
| DT | 0.9135 | 0.6976 | 0.2051 | 0.1853 | 0.2251 | 2.3200 |
| RF | 0.9339 | 0.8450 | 0.3341 | 0.2146 | 0.1758 | 7.4400 |
| ET | 0.9343 | 0.8521 | 0.3416 | 0.1940 | 0.1403 | 3.5500 |
| GB | 0.9342 | 0.8558 | 0.3438 | 0.2110 | 0.1665 | 19.0200 |
| HistGB | 0.9343 | 0.8561 | 0.3469 | 0.1974 | 0.1456 | 1.6700 |
| DeepMLP | 0.9343 | 0.8556 | 0.3450 | 0.2072 | 0.1594 | 35.5100 |

### 5.2 정상 줄이기(`NearMiss`) vs 연체자 늘리기(`SMOTE`) 비율별 비교
| Sampler | MinorityPct | IR | Model | AUROC | MCC | F1 | Runtime_sec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NearMiss | 7% (Original) | 13.9600 | LR | 0.8463 | 0.1863 | 0.1331 | 1.4000 |
| NearMiss | 7% (Original) | 13.9600 | RF | 0.8450 | 0.2146 | 0.1758 | 7.5800 |
| NearMiss | 7% (Original) | 13.9600 | ET | 0.8521 | 0.1940 | 0.1403 | 3.7300 |
| NearMiss | 7% (Original) | 13.9600 | GB | 0.8558 | 0.2110 | 0.1665 | 16.5600 |
| NearMiss | 7% (Original) | 13.9600 | HistGB | 0.8561 | 0.1974 | 0.1456 | 1.8100 |
| NearMiss | 7% (Original) | 13.9600 | DeepMLP | 0.8556 | 0.2072 | 0.1594 | 35.8600 |
| SMOTE | 7% (Original) | 13.9600 | LR | 0.8463 | 0.1863 | 0.1331 | 1.4000 |
| SMOTE | 7% (Original) | 13.9600 | RF | 0.8450 | 0.2146 | 0.1758 | 7.5800 |
| SMOTE | 7% (Original) | 13.9600 | ET | 0.8521 | 0.1940 | 0.1403 | 3.7300 |
| SMOTE | 7% (Original) | 13.9600 | GB | 0.8558 | 0.2110 | 0.1665 | 16.5600 |
| SMOTE | 7% (Original) | 13.9600 | HistGB | 0.8561 | 0.1974 | 0.1456 | 1.8100 |
| SMOTE | 7% (Original) | 13.9600 | DeepMLP | 0.8556 | 0.2072 | 0.1594 | 35.8600 |
| NearMiss | 24% | 3.1200 | LR | 0.8932 | 0.5902 | 0.6753 | 3.6900 |
| NearMiss | 24% | 3.1200 | RF | 0.9236 | 0.6833 | 0.7488 | 2.7400 |
| NearMiss | 24% | 3.1200 | ET | 0.9260 | 0.6828 | 0.7451 | 1.6900 |
| NearMiss | 24% | 3.1200 | GB | 0.9288 | 0.6842 | 0.7455 | 4.3400 |
| NearMiss | 24% | 3.1200 | HistGB | 0.9303 | 0.6957 | 0.7544 | 1.6300 |
| NearMiss | 24% | 3.1200 | DeepMLP | 0.9285 | 0.6907 | 0.7456 | 10.2000 |
| SMOTE | 24% | 3.1200 | LR | 0.8478 | 0.4899 | 0.5900 | 1.8000 |
| SMOTE | 24% | 3.1200 | RF | 0.9260 | 0.6310 | 0.7081 | 9.9700 |
| SMOTE | 24% | 3.1200 | ET | 0.8908 | 0.5583 | 0.6459 | 4.6500 |
| SMOTE | 24% | 3.1200 | GB | 0.8813 | 0.5454 | 0.6356 | 21.2900 |
| SMOTE | 24% | 3.1200 | HistGB | 0.9142 | 0.6404 | 0.7132 | 5.0300 |
| SMOTE | 24% | 3.1200 | DeepMLP | 0.8651 | 0.5203 | 0.6176 | 42.9500 |
| NearMiss | 50% | 1.0000 | LR | 0.8962 | 0.6417 | 0.8159 | 0.1800 |
| NearMiss | 50% | 1.0000 | RF | 0.9384 | 0.7357 | 0.8639 | 1.9000 |
| NearMiss | 50% | 1.0000 | ET | 0.9417 | 0.7370 | 0.8636 | 1.3300 |
| NearMiss | 50% | 1.0000 | GB | 0.9424 | 0.7345 | 0.8619 | 2.2000 |
| NearMiss | 50% | 1.0000 | HistGB | 0.9436 | 0.7437 | 0.8651 | 1.4600 |
| NearMiss | 50% | 1.0000 | DeepMLP | 0.9396 | 0.7305 | 0.8563 | 4.6300 |
| SMOTE | 50% | 1.0000 | LR | 0.8472 | 0.5426 | 0.7701 | 2.2400 |
| SMOTE | 50% | 1.0000 | RF | 0.9440 | 0.7409 | 0.8722 | 16.7100 |
| SMOTE | 50% | 1.0000 | ET | 0.8956 | 0.6260 | 0.8133 | 8.0200 |
| SMOTE | 50% | 1.0000 | GB | 0.8872 | 0.6166 | 0.8088 | 36.0100 |
| SMOTE | 50% | 1.0000 | HistGB | 0.9525 | 0.7667 | 0.8807 | 6.3300 |
| SMOTE | 50% | 1.0000 | DeepMLP | 0.8732 | 0.5912 | 0.7974 | 62.9000 |

![NATE Progression](figures/fig07_nate_ir_progression_curves.png)
![Runtime Pareto](figures/fig10_accuracy_vs_runtime_pareto.png)

### 5.3 NOTE · V-NOTE+ 비교 (5-Fold 균형 CV, 프로토콜 A)
| Method | Model | AUROC | MCC | F1 | Runtime_sec |
| --- | --- | --- | --- | --- | --- |
| 1_None_Imbalanced | LR | 0.8450 | 0.1486 | 0.0900 | 0.9300 |
| 1_None_Imbalanced | DT | 0.6939 | 0.1858 | 0.2246 | 1.8400 |
| 1_None_Imbalanced | ET | 0.8524 | 0.1742 | 0.1171 | 3.1500 |
| 1_None_Imbalanced | RF | 0.8441 | 0.2186 | 0.1802 | 6.4100 |
| 1_None_Imbalanced | GB | 0.8564 | 0.2100 | 0.1646 | 15.4900 |
| 1_None_Imbalanced | HistGB | 0.8559 | 0.2006 | 0.1482 | 1.6000 |
| 1_None_Imbalanced | DeepMLP | 0.8550 | 0.1869 | 0.1325 | 33.5200 |
| 1_None_Imbalanced | SoftVoting | 0.8554 | 0.1960 | 0.1388 | 44.8100 |
| 2_SMOTE | LR | 0.8452 | 0.5408 | 0.7688 | 1.1200 |
| 2_SMOTE | DT | 0.9013 | 0.6683 | 0.8363 | 4.0700 |
| 2_SMOTE | ET | 0.9027 | 0.6432 | 0.8224 | 6.0900 |
| 2_SMOTE | RF | 0.9559 | 0.7770 | 0.8904 | 14.8300 |
| 2_SMOTE | GB | 0.8931 | 0.6297 | 0.8152 | 33.1900 |
| 2_SMOTE | HistGB | 0.9495 | 0.7566 | 0.8757 | 5.2700 |
| 2_SMOTE | DeepMLP | 0.8704 | 0.5888 | 0.7971 | 63.3700 |
| 2_SMOTE | SoftVoting | 0.9458 | 0.7478 | 0.8749 | 89.7900 |
| 3_Borderline_SMOTE | LR | 0.9014 | 0.6452 | 0.8233 | 1.0700 |
| 3_Borderline_SMOTE | DT | 0.9293 | 0.7816 | 0.8939 | 4.0900 |
| 3_Borderline_SMOTE | ET | 0.9450 | 0.7592 | 0.8828 | 5.7700 |
| 3_Borderline_SMOTE | RF | 0.9744 | 0.8534 | 0.9281 | 14.4900 |
| 3_Borderline_SMOTE | GB | 0.9332 | 0.7314 | 0.8690 | 32.6800 |
| 3_Borderline_SMOTE | HistGB | 0.9680 | 0.8054 | 0.9038 | 5.3700 |
| 3_Borderline_SMOTE | DeepMLP | 0.9253 | 0.7217 | 0.8653 | 63.0900 |
| 3_Borderline_SMOTE | SoftVoting | 0.9668 | 0.8187 | 0.9114 | 88.9600 |
| 4_ADASYN | LR | 0.9125 | 0.6706 | 0.8354 | 1.0900 |
| 4_ADASYN | DT | 0.9362 | 0.8072 | 0.9060 | 4.2300 |
| 4_ADASYN | ET | 0.9535 | 0.7867 | 0.8956 | 6.1100 |
| 4_ADASYN | RF | 0.9788 | 0.8712 | 0.9367 | 15.2800 |
| 4_ADASYN | GB | 0.9410 | 0.7521 | 0.8787 | 33.0500 |
| 4_ADASYN | HistGB | 0.9714 | 0.8201 | 0.9111 | 5.2900 |
| 4_ADASYN | DeepMLP | 0.9370 | 0.7546 | 0.8809 | 59.1500 |
| 4_ADASYN | SoftVoting | 0.9714 | 0.8374 | 0.9203 | 86.0600 |
| 5_cWGAN_GP_RawClean | LR | 0.8550 | 0.5543 | 0.7751 | 1.9500 |
| 5_cWGAN_GP_RawClean | DT | 0.9747 | 0.9122 | 0.9553 | 3.0200 |
| 5_cWGAN_GP_RawClean | ET | 0.9655 | 0.8107 | 0.9057 | 5.8400 |
| 5_cWGAN_GP_RawClean | RF | 0.9890 | 0.9289 | 0.9630 | 13.9400 |
| 5_cWGAN_GP_RawClean | GB | 0.9895 | 0.9272 | 0.9623 | 39.2700 |
| 5_cWGAN_GP_RawClean | HistGB | 0.9897 | 0.9303 | 0.9633 | 3.8900 |
| 5_cWGAN_GP_RawClean | DeepMLP | 0.9726 | 0.8391 | 0.9169 | 61.8700 |
| 5_cWGAN_GP_RawClean | SoftVoting | 0.9895 | 0.9218 | 0.9603 | 85.7600 |
| 6_PCA_cWGAN | LR | 0.8415 | 0.5133 | 0.7547 | 3.2100 |
| 6_PCA_cWGAN | DT | 0.9738 | 0.9119 | 0.9552 | 4.4400 |
| 6_PCA_cWGAN | ET | 0.9720 | 0.8319 | 0.9162 | 6.9500 |
| 6_PCA_cWGAN | RF | 0.9889 | 0.9291 | 0.9630 | 21.3600 |
| 6_PCA_cWGAN | GB | 0.9895 | 0.9293 | 0.9631 | 57.9700 |
| 6_PCA_cWGAN | HistGB | 0.9896 | 0.9300 | 0.9631 | 3.9800 |
| 6_PCA_cWGAN | DeepMLP | 0.9844 | 0.8873 | 0.9414 | 59.5200 |
| 6_PCA_cWGAN | SoftVoting | 0.9895 | 0.9254 | 0.9617 | 92.0300 |
| 7_rSVD_cWGAN | LR | 0.8575 | 0.5590 | 0.7752 | 4.5800 |
| 7_rSVD_cWGAN | DT | 0.9737 | 0.9117 | 0.9551 | 4.5600 |
| 7_rSVD_cWGAN | ET | 0.9736 | 0.8396 | 0.9202 | 7.0600 |
| 7_rSVD_cWGAN | RF | 0.9890 | 0.9291 | 0.9630 | 22.0200 |
| 7_rSVD_cWGAN | GB | 0.9894 | 0.9292 | 0.9631 | 56.2600 |
| 7_rSVD_cWGAN | HistGB | 0.9896 | 0.9305 | 0.9633 | 4.1400 |
| 7_rSVD_cWGAN | DeepMLP | 0.9882 | 0.9161 | 0.9556 | 62.2300 |
| 7_rSVD_cWGAN | SoftVoting | 0.9895 | 0.9282 | 0.9629 | 95.6800 |
| 8_NOTE_NSA_cWGAN | LR | 0.8530 | 0.5524 | 0.7748 | 2.9400 |
| 8_NOTE_NSA_cWGAN | DT | 0.9745 | 0.9131 | 0.9557 | 4.4000 |
| 8_NOTE_NSA_cWGAN | ET | 0.9762 | 0.8451 | 0.9227 | 6.8700 |
| 8_NOTE_NSA_cWGAN | RF | 0.9889 | 0.9290 | 0.9630 | 21.0400 |
| 8_NOTE_NSA_cWGAN | GB | 0.9895 | 0.9297 | 0.9633 | 56.7300 |
| 8_NOTE_NSA_cWGAN | HistGB | 0.9896 | 0.9301 | 0.9631 | 3.8200 |
| 8_NOTE_NSA_cWGAN | DeepMLP | 0.9869 | 0.9070 | 0.9501 | 60.4000 |
| 8_NOTE_NSA_cWGAN | SoftVoting | 0.9896 | 0.9289 | 0.9631 | 92.3600 |
| 9_VAE_cWGAN | LR | 0.8416 | 0.5365 | 0.7671 | 2.4700 |
| 9_VAE_cWGAN | DT | 0.9742 | 0.9129 | 0.9556 | 4.4500 |
| 9_VAE_cWGAN | ET | 0.9741 | 0.8379 | 0.9191 | 7.0300 |
| 9_VAE_cWGAN | RF | 0.9889 | 0.9294 | 0.9632 | 21.2100 |
| 9_VAE_cWGAN | GB | 0.9895 | 0.9294 | 0.9632 | 56.9500 |
| 9_VAE_cWGAN | HistGB | 0.9896 | 0.9303 | 0.9633 | 4.1100 |
| 9_VAE_cWGAN | DeepMLP | 0.9859 | 0.8986 | 0.9460 | 63.4500 |
| 9_VAE_cWGAN | SoftVoting | 0.9895 | 0.9285 | 0.9630 | 96.0300 |
| 10_Proposed_V_NOTE_Plus | LR | 0.8516 | 0.5508 | 0.7755 | 10.0300 |
| 10_Proposed_V_NOTE_Plus | DT | 0.9752 | 0.9126 | 0.9554 | 9.2800 |
| 10_Proposed_V_NOTE_Plus | ET | 0.9769 | 0.8456 | 0.9231 | 10.6600 |
| 10_Proposed_V_NOTE_Plus | RF | 0.9890 | 0.9295 | 0.9632 | 25.3800 |
| 10_Proposed_V_NOTE_Plus | GB | 0.9895 | 0.9290 | 0.9630 | 67.9800 |
| 10_Proposed_V_NOTE_Plus | HistGB | 0.9897 | 0.9311 | 0.9637 | 5.2600 |
| 10_Proposed_V_NOTE_Plus | DeepMLP | 0.9879 | 0.9143 | 0.9543 | 64.1100 |
| 10_Proposed_V_NOTE_Plus | SoftVoting | 0.9895 | 0.9294 | 0.9633 | 105.6400 |

### 5.4 10번 교차검증(10-Fold CV) 재확인
| Method | Model | AUROC | AUROC_FoldStd | MCC | F1 |
| --- | --- | --- | --- | --- | --- |
| 1_None_Imbalanced | LR | 0.8451 | 0.0048 | 0.1501 | 0.0912 |
| 1_None_Imbalanced | DT | 0.7012 | 0.0100 | 0.1867 | 0.2240 |
| 1_None_Imbalanced | ET | 0.8528 | 0.0051 | 0.1745 | 0.1155 |
| 1_None_Imbalanced | RF | 0.8439 | 0.0053 | 0.2140 | 0.1736 |
| 1_None_Imbalanced | HistGB | 0.8565 | 0.0042 | 0.1987 | 0.1453 |
| 1_None_Imbalanced | SoftVoting | 0.8549 | 0.0048 | 0.1914 | 0.1354 |
| 7_rSVD_cWGAN | LR | 0.8575 | 0.0015 | 0.5589 | 0.7751 |
| 7_rSVD_cWGAN | DT | 0.9749 | 0.0013 | 0.9140 | 0.9561 |
| 7_rSVD_cWGAN | ET | 0.9730 | 0.0008 | 0.8389 | 0.9198 |
| 7_rSVD_cWGAN | RF | 0.9890 | 0.0005 | 0.9291 | 0.9630 |
| 7_rSVD_cWGAN | HistGB | 0.9896 | 0.0004 | 0.9303 | 0.9633 |
| 7_rSVD_cWGAN | SoftVoting | 0.9895 | 0.0006 | 0.9266 | 0.9622 |
| 8_NOTE_NSA_cWGAN | LR | 0.8530 | 0.0018 | 0.5523 | 0.7748 |
| 8_NOTE_NSA_cWGAN | DT | 0.9754 | 0.0012 | 0.9136 | 0.9559 |
| 8_NOTE_NSA_cWGAN | ET | 0.9758 | 0.0007 | 0.8429 | 0.9216 |
| 8_NOTE_NSA_cWGAN | RF | 0.9889 | 0.0004 | 0.9298 | 0.9633 |
| 8_NOTE_NSA_cWGAN | HistGB | 0.9896 | 0.0004 | 0.9303 | 0.9632 |
| 8_NOTE_NSA_cWGAN | SoftVoting | 0.9896 | 0.0005 | 0.9281 | 0.9628 |
| 9_VAE_cWGAN | LR | 0.8416 | 0.0017 | 0.5365 | 0.7671 |
| 9_VAE_cWGAN | DT | 0.9745 | 0.0015 | 0.9132 | 0.9557 |
| 9_VAE_cWGAN | ET | 0.9740 | 0.0007 | 0.8370 | 0.9187 |
| 9_VAE_cWGAN | RF | 0.9889 | 0.0004 | 0.9294 | 0.9632 |
| 9_VAE_cWGAN | HistGB | 0.9896 | 0.0004 | 0.9301 | 0.9632 |
| 9_VAE_cWGAN | SoftVoting | 0.9895 | 0.0005 | 0.9283 | 0.9630 |
| 10_Proposed_V_NOTE_Plus | LR | 0.8516 | 0.0022 | 0.5508 | 0.7755 |
| 10_Proposed_V_NOTE_Plus | DT | 0.9756 | 0.0010 | 0.9117 | 0.9550 |
| 10_Proposed_V_NOTE_Plus | ET | 0.9764 | 0.0005 | 0.8406 | 0.9204 |
| 10_Proposed_V_NOTE_Plus | RF | 0.9891 | 0.0005 | 0.9293 | 0.9631 |
| 10_Proposed_V_NOTE_Plus | HistGB | 0.9897 | 0.0004 | 0.9310 | 0.9637 |
| 10_Proposed_V_NOTE_Plus | SoftVoting | 0.9894 | 0.0005 | 0.9283 | 0.9629 |

![NOTE Comparison](figures/fig08_note_oversampling_and_latent_comparison.png)

---

## 6. 핵심 성과: 원본 비율 30,000명 홀드아웃 평가 (프로토콜 B)
먼저 120,000명(학습)과 30,000명(시험, 실제 연체자 **`2,005명 = 6.683%`**)으로 층화 분할한 뒤, 전처리·잠재특성 추출·샘플링·운영 임계값 결정까지 모두 학습 세트 내부에서만 수행해 시험 세트에 1회 적용했습니다. *(단, 같은 데이터셋 내 무작위 홀드아웃이므로 실제 은행의 미래 고객 성능은 별도의 시계열·외부 검증이 필요합니다.)*

### 6.1 실제 선별 인원수 & DeLong 95% 신뢰구간 분석
- **지표별 최고 모델 구분**:
  - **AUROC 최고**: `Stacking · 증강 없음` (**`0.8600`**)
  - **KS 최고**: `HistGB · 증강 없음` (**`0.5759`**)
  - **PR-AUC & Brier 최고**: `GB · 증강 없음` (**`PR-AUC 0.3580`**, **`Brier 0.05088`**)
  - `HistGB + SMOTE 1:1`: `AUROC 0.8498`, `PR-AUC 0.3317`, `KS 0.5562`, `Brier 0.10616`으로 하락.
- **운영 임계값 적용 시 탐지 건수 (`30,000명` 중 실제 연체자 `2,005명`)**:
  - **`HistGB` (학습 내부 임계값 `0.20`)**: **`2,902명` (`9.7%`)을 고위험으로 선별** → 실제 연체자 **`1,029명` (`51.3%`) 포착**, 오경보 `1,873명`, 기준 미달 `976명`. 선별 집단의 연체율은 **`35.5%` (전체 평균 대비 약 `5.3배`)**.
  - **`Stacking` (학습 내부 임계값 `0.11`)**: `HistGB`보다 연체자 **`+45명` (`1,074명`) 더 포착**, 오경보 **`+214명` (`2,087명`) 증가**.
- **짝지은 AUROC 차이 & 불확실성**: `Stacking` vs `HistGB`의 AUROC 차이는 **`+0.00064` (DeLong 95% 신뢰구간 `[-0.00042, +0.00170]`)**로 `0`을 포함합니다. 이번 단일 분할에서 `Stacking`이 최고점을 기록했으나 추가 이득의 크기는 표본 변동 내에서 불확실하며, 재학습 변동까지 반영하려면 반복 검증이 필요합니다.

### 6.2 모델 비교 (학습 내부 임계값 적용 포함)
| Model | AUROC | PR_AUC | KS | Brier | F1_at_05 | Calib_Threshold | F1_at_Opt | MCC_at_Opt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LR | 0.8528 | 0.3411 | 0.5535 | 0.0514 | 0.1524 | 0.2100 | 0.4177 | 0.3744 |
| LDA | 0.8511 | 0.3400 | 0.5528 | 0.0655 | 0.3805 | 0.2600 | 0.4156 | 0.3722 |
| NB | 0.8400 | 0.2628 | 0.5426 | 0.1239 | 0.3843 | 0.8000 | 0.3869 | 0.3519 |
| KNN | 0.8197 | 0.3084 | 0.5152 | 0.0526 | 0.1790 | 0.1700 | 0.3925 | 0.3510 |
| DT | 0.8405 | 0.3106 | 0.5331 | 0.0529 | 0.1585 | 0.2300 | 0.3909 | 0.3445 |
| RF | 0.8576 | 0.3531 | 0.5679 | 0.0511 | 0.1554 | 0.2000 | 0.4138 | 0.3713 |
| ET | 0.8571 | 0.3489 | 0.5665 | 0.0512 | 0.1325 | 0.1900 | 0.4113 | 0.3696 |
| GB | 0.8587 | 0.3580 | 0.5712 | 0.0509 | 0.1672 | 0.1800 | 0.4207 | 0.3803 |
| HistGB | 0.8594 | 0.3524 | 0.5759 | 0.0509 | 0.1506 | 0.2000 | 0.4194 | 0.3771 |
| DeepMLP | 0.8584 | 0.3464 | 0.5664 | 0.0511 | 0.1525 | 0.2000 | 0.4122 | 0.3694 |
| StackingEnsemble | 0.8600 | 0.3543 | 0.5728 | 0.0522 | 0.2394 | 0.1100 | 0.4158 | 0.3751 |

### 6.3 샘플러 비교 (임계값 무관 지표 기준 — 사후 테스트 최적 임계값 제외)
*(기존 샘플러 비교 행의 `F1@Opt`는 시험 세트 정답 `y_te`로 선택한 사후 최적값이므로 공정 비교에서 제외하고, 임계값 무관 지표인 `AUROC`, `PR_AUC`, `KS`, `Brier`로 비교합니다.)*
| Sampler | Model | AUROC | PR_AUC | KS | Brier |
| --- | --- | --- | --- | --- | --- |
| None (Original) | LR | 0.8529 | 0.3410 | 0.5530 | 0.0514 |
| None (Original) | RF | 0.8570 | 0.3514 | 0.5706 | 0.0511 |
| None (Original) | HistGB | 0.8594 | 0.3524 | 0.5759 | 0.0509 |
| ClassWeight_Balanced | LR | 0.8532 | 0.3388 | 0.5553 | 0.1551 |
| ClassWeight_Balanced | RF | 0.8537 | 0.3466 | 0.5675 | 0.1247 |
| ClassWeight_Balanced | HistGB | 0.8597 | 0.3522 | 0.5755 | 0.1486 |
| RUS (1:1) | LR | 0.8528 | 0.3375 | 0.5565 | 0.1557 |
| RUS (1:1) | RF | 0.8557 | 0.3312 | 0.5683 | 0.1567 |
| RUS (1:1) | HistGB | 0.8577 | 0.3458 | 0.5657 | 0.1557 |
| NearMiss-1 (1:1) | LR | 0.7809 | 0.1694 | 0.4486 | 0.3162 |
| NearMiss-1 (1:1) | RF | 0.7753 | 0.2318 | 0.4282 | 0.4321 |
| NearMiss-1 (1:1) | HistGB | 0.7416 | 0.1796 | 0.3578 | 0.4703 |
| SMOTE (1:1) | LR | 0.8531 | 0.3390 | 0.5550 | 0.1550 |
| SMOTE (1:1) | RF | 0.8436 | 0.3211 | 0.5409 | 0.1259 |
| SMOTE (1:1) | HistGB | 0.8498 | 0.3317 | 0.5562 | 0.1062 |
| SMOTE (1:3 Modest) | LR | 0.8531 | 0.3398 | 0.5554 | 0.0781 |
| SMOTE (1:3 Modest) | RF | 0.8510 | 0.3360 | 0.5593 | 0.0723 |
| SMOTE (1:3 Modest) | HistGB | 0.8510 | 0.3376 | 0.5535 | 0.0677 |
| Borderline-SMOTE | LR | 0.8526 | 0.3333 | 0.5544 | 0.1385 |
| Borderline-SMOTE | RF | 0.8482 | 0.3061 | 0.5560 | 0.1088 |
| Borderline-SMOTE | HistGB | 0.8520 | 0.3099 | 0.5636 | 0.0981 |
| ADASYN | LR | 0.8528 | 0.3384 | 0.5536 | 0.1290 |
| ADASYN | RF | 0.8500 | 0.3210 | 0.5575 | 0.1004 |
| ADASYN | HistGB | 0.8518 | 0.3249 | 0.5565 | 0.0972 |
| SMOTE+Tomek | LR | 0.8531 | 0.3390 | 0.5545 | 0.0983 |
| SMOTE+Tomek | RF | 0.8493 | 0.3306 | 0.5582 | 0.0867 |
| SMOTE+Tomek | HistGB | 0.8510 | 0.3361 | 0.5598 | 0.0778 |
| cWGAN-GP / V-NOTE+ | LR | 0.8515 | 0.3363 | 0.5453 | 0.1534 |
| cWGAN-GP / V-NOTE+ | RF | 0.8583 | 0.3410 | 0.5703 | 0.0518 |
| cWGAN-GP / V-NOTE+ | HistGB | 0.8596 | 0.3455 | 0.5743 | 0.0513 |

![Strict Holdout Curves](figures/fig09_strict_holdout_roc_pr_ks_curves.png)

---

## 7. 통계 검정 (Friedman Test) & 설명용 `HistGB` Shapley 분석
- **Friedman 리샘플링 7종 전체 비교**: $\chi^2 = 39.3214$, $p = 6.1907e-07$ — **여러 재표본화 설정의 전체 비교(Omnibus Test)**에서 차이가 유의함(특정 쌍에서 `V-NOTE+`의 단독 우월성을 검정한 결과로 제시하기는 어려움).
- **Friedman 잠재특성 6종 비교**: $\chi^2 = 6.2143$, **$p = 0.286$ (`p >= 0.05`, 통계적 유의차 없음)**.
- **Shapley XAI 해석 범위 (`step5_xai_and_statistics.py`)**: 아래 Shapley 값 및 PDP는 **설명용으로 별도 학습한 `HistGB` 모델의 예측 기여도**입니다. 이를 **개인의 실제 연체 원인(인과관계)이나 최종 `Stacking` 앙상블의 거절 사유로 일반화할 수 없으며**, 2단계 심사 도입의 실제 손실 감소·심사 시간 절감 효과는 별도 실험으로 검증해야 합니다.

### 설명용 `HistGB`가 크게 반영한 변수 Top 10 (Shapley 기여도)
| feature | mean_abs_shap | mean_shap |
| --- | --- | --- |
| High_Util_x_Delinq | 0.0184 | 0.0000 |
| NSA_en2 | 0.0182 | 0.0008 |
| RevUtil_Clipped | 0.0171 | 0.0015 |
| VAE_z2 | 0.0106 | -0.0001 |
| Age | 0.0072 | 0.0006 |
| True_DebtRatio_Est | 0.0066 | -0.0000 |
| Delinq_Intensity_Score | 0.0064 | 0.0005 |
| NSA_en1 | 0.0035 | -0.0000 |
| Log1p_DebtRatio | 0.0035 | 0.0001 |
| Log1p_MonthlyIncome | 0.0029 | -0.0002 |

![Global SHAP](figures/fig11_xai_global_shap_summary.png)
![Local SHAP & PDP](figures/fig12_xai_local_waterfall_and_pdp.png)

---

## 8. 학습 모델 `joblib` 내보내기 및 실무 추론 가이드 (`models/`)
모든 전처리기, `NSA`/`VAE` 잠재 인코더, 단일 분류기 및 최종 `StackingEnsemble` 번들을 `joblib` 포맷으로 직렬화(`compress=3`)하여 `models/` 디렉토리에 저장했습니다. 파이토치 신경망(`NSA`, `VAE`, `DeepMLP`) 가중치는 CPU `state_dict`로 저장해 GPU 유무와 무관하게 재현 가능합니다.

| 저장 파일 (`models/`) | 포함 구성요소 | 파일 크기 | 보정 임계값 | Holdout AUROC | Holdout F1@Opt |
|---|---|---:|---:|---:|---:|
| `vnote_plus_preprocessor.joblib` | 전처리기 + `NSA`/`VAE` 인코더 (`StandardScaler` + CPU weights) | 48.24 KB | - | - | - |
| `vnote_plus_histgb_classifier.joblib` | `HistGB` | 176.49 KB | 0.20 | 0.8594 | 0.4194 |
| `vnote_plus_histgb_balanced_weight.joblib` | `HistGB_Balanced` | 177.64 KB | 0.75 | 0.8597 | 0.4178 |
| `vnote_plus_random_forest.joblib` | `RF` | 14552.32 KB | 0.20 | 0.8576 | 0.4138 |
| `vnote_plus_extra_trees.joblib` | `ET` | 13976.15 KB | 0.19 | 0.8571 | 0.4113 |
| `vnote_plus_gradient_boosting.joblib` | `GB` | 135.22 KB | 0.18 | 0.8587 | 0.4207 |
| `vnote_plus_logistic_regression.joblib` | `LR` | 1.09 KB | 0.21 | 0.8528 | 0.4177 |
| `vnote_plus_stacking_ensemble_bundle.joblib` | `StackingEnsembleBundle` | 29183.16 KB | 0.11 | 0.8600 | 0.4158 |

### 저장된 모델 로드 및 신규 고객 예측 예시
```python
import joblib, numpy as np, torch
from src.common import apply_full_feature_engineering
from src.step3_latent_and_cwgan import NonParametricStackedAutoencoder, VariationalAutoencoder

bundle = joblib.load("models/vnote_plus_stacking_ensemble_bundle.joblib")
X_p5 = apply_full_feature_engineering(new_customers_df)[bundle["p5_feature_names"]]
X_s = bundle["scaler_p5"].transform(X_p5.values.astype(np.float32)).astype(np.float32)

nsa = NonParametricStackedAutoencoder(bundle["input_dim"], bundle["latent_dim"])
nsa.load_state_dict(bundle["nsa_state_dict"]); nsa.eval()
vae = VariationalAutoencoder(bundle["input_dim"], bundle["latent_dim"])
vae.load_state_dict(bundle["vae_state_dict"]); vae.eval()
with torch.no_grad():
    xt = torch.tensor(X_s, dtype=torch.float32)
    _, z_nsa = nsa(xt)
    mu_vae, _ = vae.encode(xt)
X_aug = np.hstack([X_s, z_nsa.numpy(), mu_vae.numpy()]).astype(np.float32)

hgb = joblib.load("models/vnote_plus_histgb_classifier.joblib")
probs = hgb["model"].predict_proba(X_aug)[:, 1]
alerts = (probs >= hgb["calibrated_threshold"]).astype(int)
```

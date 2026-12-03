# ⚡ Oreum

> **제주 SMP 저가 구간 × EV 배터리 방전 시점 교차 예측 파이프라인**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![pytorch-forecasting](https://img.shields.io/badge/pytorch--forecasting-1.7.0-EE4C2C?style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0-337AB7?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-02569B?style=for-the-badge)
![Optuna](https://img.shields.io/badge/Optuna-4.8.0-4A90D9?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-0.51.0-FF6B6B?style=for-the-badge)

> 📸 **캡처 안내 (작업이 끝나면 이 상자를 지워 주세요)**
>
> 이 README에는 📸 상자가 7개 있습니다. 상자마다 캡처할 위치, 범위, 저장할 파일 이름이 적혀 있습니다. 캡처한 이미지를 `images/` 폴더에 저장한 뒤 상자를 지우고, 바로 아래 줄의 `<!--`와 `-->`를 지우면 이미지가 표시됩니다.

---

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [파이프라인 구조와 알림 규칙](#2-파이프라인-구조와-알림-규칙)
3. [저장소 구성](#3-저장소-구성)
4. [데이터와 전처리](#4-데이터와-전처리)
5. [모델링](#5-모델링)
6. [결과](#6-결과)
7. [구현 포인트](#7-구현-포인트)
8. [기술 스택](#8-기술-스택)
9. [실행 방법](#9-실행-방법)
10. [한계와 향후 과제](#10-한계와-향후-과제)

---

## 1. 프로젝트 개요

Oreum은 **"전기 가격(SMP)이 낮은 시간대와 EV 배터리가 10%까지 떨어지는 시점을 함께 예측해 충전 시점을 알려 준다"** 는 아이디어를 구현한 예측 파이프라인입니다. 세 개의 모델을 하나의 흐름으로 연결했습니다.

| 모델 | 예측 대상 | 방식 | 학습 데이터 |
|------|-----------|------|-------------|
| **Model A** | 제주 전력수요, 향후 24시간 (MW) | Temporal Fusion Transformer | `model_a_data.csv` (실측 데이터) |
| **Model B** | 제주 SMP, 향후 24시간 (원/kWh) | Temporal Fusion Transformer | `model_b_data.csv` (실측 데이터 + 보조 모델 예측값) |
| **Model C** | 배터리 SoC가 10%에 도달할 때까지 남은 시간 (분) | XGBoost + LightGBM 스태킹 (메타 모델: Ridge) | `model_c_data.csv` (**공식으로 생성한 합성 데이터**) |

시나리오 분석 단계에서는 Model A의 전력수요 예측값을 Model B의 `predicted_demand` 입력에 넣어 SMP를 예측합니다. 이 SMP 예측과 Model C의 방전 시간 예측을 비교해 충전 알림 여부를 판정합니다.

### 성능 요약

`integrated_modeling.ipynb`의 실행 결과입니다. 목표 기준은 노트북에 설정된 값입니다.

| 모델 | MAPE | 기타 지표 | 노트북 목표 |
|------|------|-----------|-------------|
| Model A (전력수요) | **2.05%** | RMSE 15.91 MW | MAPE ≤ 5% ✅ |
| Model B (SMP) | **4.28%** | RMSE 6.45 원/kWh | MAPE ≤ 10% ✅ |
| Model C (EV 방전 시간) | **3.25%** | RMSE 3.15분 · MAE 2.17분 · R² 0.9939 | MAPE ≤ 15% ✅ |
| Pipeline A→B | 7.28% | Model B 단독 대비 +3.00%p | — |

> **⚠️ 평가 범위를 함께 확인해 주세요**
> - **Model A·B**의 MAPE·RMSE는 데이터의 마지막 **24시간(2026-03-31 00시\~23시) 한 구간**에서 계산한 값입니다. 이 구간은 학습 중 조기 종료와 체크포인트 선택에도 쓰였습니다. 기간 전체에 대한 검증 결과는 [Sliding Window CV](#6-2-sliding-window-cv)를 참고해 주세요.
> - **Model C**는 정해진 공식으로 만든 합성 데이터를 무작위로 나눈 테스트셋(4,000행)에서 평가했습니다. 높은 R²가 실제 차량 데이터에서의 성능을 뜻하지는 않습니다.

---

## 2. 파이프라인 구조와 알림 규칙

```mermaid
flowchart LR
    A["Model A · TFT<br/>제주 전력수요 24h 예측"] -->|"predicted_demand로 입력"| B["Model B · TFT<br/>제주 SMP 24h 예측"]
    B --> L["SMP 저가 구간 탐지<br/>(80원/kWh 미만)"]
    C["Model C · XGB + LGBM 스태킹<br/>10% SoC 도달까지 남은 시간"] --> D["방전 예상 시각"]
    L --> J{"알림 판정"}
    D --> J
    J -->|"저가 구간과 겹침<br/>또는 60분 이내 방전"| ALERT["🚨 충전 알림"]
    J -->|"그 외"| OK["✅ 정상"]
```

알림 판정은 `check_overlap_and_alert()` 함수가 담당합니다.

| 조건 | 코드 기준 | 설정값 |
|------|-----------|--------|
| SMP 저가 구간 | Model B의 24시간 예측 중 `SMP < SMP_LOW_THRESHOLD`인 연속 시간대 | 80.0 원/kWh |
| 방전 임박 | Model C 예측값 `≤ DISCHARGE_WARN_MIN` | 60분 |
| 교차(overlap) | 방전 예상 시점(시간 단위)이 SMP 저가 구간 안에 있음 | — |
| **알림 발생** | **`alert = overlap or discharge_imminent`** | — |

> 노트북 도입부의 설명에는 알림 조건이 "방전 예상 시각 ∈ SMP 저가 구간"으로 적혀 있습니다. 하지만 실제 코드는 **교차 조건과 방전 임박 조건 중 하나만 충족해도** 알림을 발생시킵니다. 이 README는 코드 동작을 기준으로 설명합니다.

---

## 3. 저장소 구성

```
Oreum/
├── README.md
├── images/                             # README에 쓰이는 이미지 (노트북 출력 그래프 · 캡처)
└── ax_team/
    ├── ax_prepro/                      # 학습 데이터 생성 노트북
    │   ├── model_a_pre.ipynb           # Model A: 기상·달력·전력수요·관광객·생산지수 통합
    │   ├── model_b_pre.ipynb           # Model B: SMP·달력·기상·재생에너지·연료비·유가·환율 통합
    │   └── model_c_pre_gen.ipynb       # Model C: EV 방전 합성 데이터 생성 + 근거 문헌 정리
    │
    ├── ax_data/                        # 최종 학습 데이터
    │   ├── model_a/model_a_data.csv    # 16,056행 × 24열 (cp949 인코딩)
    │   ├── model_b/model_b_data.csv    # 16,056행 × 38열 (UTF-8 BOM)
    │   └── model_c/model_c_data.csv    # 20,000행 × 16열
    │
    └── ax_modeling/
        ├── integrated_modeling.ipynb   # 학습 · 평가 · 시나리오 · XAI 통합 노트북
        ├── tft_a_best.ckpt             # Model A 체크포인트
        ├── tft_b_best.ckpt             # Model B 체크포인트
        ├── stacking_c.pkl              # Model C StackingRegressor
        └── scaler_c.pkl                # Model C RobustScaler (25개 피처)
```

`ax_modeling/`의 모델 파일은 노트북이 저장한 결과물의 이름을 바꿔 올린 것입니다.

| 저장소 파일 | 노트북에서 저장하는 이름 |
|-------------|--------------------------|
| `tft_a_best.ckpt` | `best_model_a-val_loss=6.81.ckpt` (체크포인트 내부의 콜백 기록 기준) |
| `tft_b_best.ckpt` | `best_model_b.ckpt` |
| `stacking_c.pkl` | `model_c_stacking.pkl` |
| `scaler_c.pkl` | `model_c_scaler.pkl` |

> 전처리 노트북이 읽는 **원천(RAW) CSV는 저장소에 포함되어 있지 않습니다.** 저장소에 있는 파일만으로 다시 실행할 수 있는 노트북은 `ax_data/`의 최종 CSV를 쓰는 `integrated_modeling.ipynb`와, 원천 데이터가 필요 없는 `model_c_pre_gen.ipynb`입니다.

---

## 4. 데이터와 전처리

### 4-1. 데이터 개요

| 파일 | 규모 | 기간 | 성격 |
|------|------|------|------|
| `model_a_data.csv` | 16,056행 × 24열 | 2024-06-01 00시 \~ 2026-03-31 23시 (1시간 단위) | 실측 데이터 |
| `model_b_data.csv` | 16,056행 × 38열 | 2024-06-01 00시 \~ 2026-03-31 23시 (1시간 단위) | 실측 데이터 + 보조 모델 예측값 |
| `model_c_data.csv` | 20,000행 × 16열 | 시간 축 없음 | 합성 데이터 |

---

### 4-2. Model A — 전력수요 데이터 (`model_a_pre.ipynb`)

| 구성 요소 | 원천 파일 (노트북 기준) | 처리 내용 |
|-----------|-------------------------|-----------|
| 기상 | `기상데이터_2024/2025/2026` | 제주·고산·성산·서귀포 4개 관측소(지점 184·185·188·189)의 시간별 기온·강수량·풍속·습도·일사·전운량을 사용합니다. 강수량·일사의 결측은 0으로, 기온·습도·풍속의 결측은 선형 보간으로 채운 뒤 날짜·시간별로 4개 관측소 값을 평균합니다. |
| 달력 | `일_정보.csv` | 일 단위 요일·휴일 정보를 24시간으로 늘리고 `hour_sin`·`hour_cos`, `주말_유무`를 추가해 `day_info.csv`로 저장합니다. 이 파일은 Model B에서도 씁니다. |
| 기온편차 | `평기대편1~3.csv` | 4개 관측소의 2000\~2026년 일평균기온을 2000–09년, 2010–19년, 2020–26년 구간별로 월·일 평균한 뒤 다시 평균해 평년기온을 구합니다. `기온편차 = 일평균기온 − 평년기온`입니다. |
| 전력수요 | `시간별 제주전력수요_*.csv` 6개 | 1시\~24시가 가로로 놓인 데이터를 `melt()`로 세로형으로 바꾸고, 24시는 다음 날 0시로 처리합니다. 숫자 변환 중 생긴 결측은 직전 값으로 채웁니다(`ffill`). 이후 `1시간전_수요`, `전일_동시간_수요`, `최근7일_평균_수요`(`shift(1).rolling(168, min_periods=1)`)를 만들고 2024-06-01부터 사용합니다. |
| 관광객 | `제주 일일 관광객 수.csv` | 일별 내국인·외국인 방문객 수를 24시간 축과 cross join합니다. |
| 생산지수 | `제주 생산지수.csv` | 월별 총지수, 광업 및 제조업, 전기업 및 가스업 생산지수를 행과 열을 바꿔 정리한 뒤 시간 단위로 늘립니다(`ffill`). |

6개 중간 산출물을 `날짜`·`시간` 기준으로 inner join해 최종 `model_a_data.csv`(16,056행 × 24열)를 만듭니다.

---

### 4-3. Model B — SMP 데이터 (`model_b_pre.ipynb`)

기준 시간축을 `2024-06-01 00:00 ~ 2026-03-31 23:00`(16,056시간)으로 고정하고, 단계마다 `audit_time_index()`와 `assert_final_timestamp()`로 빠지거나 중복된 timestamp가 없는지 검사합니다.

| 단계 | 생성 피처 | 처리 내용 |
|------|-----------|-----------|
| 1. SMP | `jeju_smp`, `mainland_smp`, `is_negative_smp`, `lag_smp_1h/24h/168h`, `smp_rolling_24h_mean`, `mainland_smp_lag_24h`, `jeju_mainland_gap_lag_24h` | 제주·육지 시간별 SMP를 hour-ending timestamp로 변환합니다. 음수 SMP는 **76시간(0.47%)** 입니다. |
| 2. 달력 | `day_of_week`, `is_weekend`, `is_holiday`, `holiday_type`, `special_day_window/type/offset`, `peak_index` | 특수일(34일) 전후 ±3일 구간과 특수일까지의 거리(offset)를 표시합니다. `peak_index`는 시간대별 고정 가중치(0.20\~1.00)이며, 휴일에는 0.9를 곱합니다. |
| 3. 기상 | `temperature_forecast`, `solar_radiation`, `cloud_cover`, `wind_speed_forecast`, `precipitation_forecast` | Model A와 같은 `기상데이터.csv`의 **관측값**을 이름만 바꿔 씁니다. 이름에 `forecast`가 붙어 있지만 실제 예보 데이터는 아닙니다. |
| 4. 재생에너지 실적 | `actual_solar`, `actual_wind` (중간 산출물) | 지역별 시간별 태양광·풍력 발전량에서 제주 데이터만 뽑습니다. 실적은 2026-01-01 00시까지만 있습니다. |
| 5. 재생에너지 예측 | `forecast_solar`, `forecast_wind` | 실적 대신 보조 모델의 예측값을 씁니다. ([7-2](#7-2-walk-forward-oof-재생에너지-피처) 참고) |
| 6. 연료비 | `lng_price_index`, `fuel_cost_unit` | `연료비용.csv`의 LNG 연료단가(2024년 6월 = 100으로 지수화)와 LNG 연료비단가를 월 단위로 붙입니다(`merge_asof`). |
| 7. 유가·환율 | `oil_price_dubai`, `usd_krw` | 일별 Dubai 유가(결측은 직전 값으로 채움)와 원/달러 환율을 시간 단위로 늘립니다. |
| 8. 병합 | `model_b_data.csv` | `predicted_demand`, `renewable_pen`, `net_load`는 **값 없이(NaN) 열만 만들어 둡니다.** |

> - 최종 CSV에는 `최대전력_금년`, `공급예비력`, `공급예비율` 3개 열도 들어 있지만, 이 열을 만드는 코드는 저장소에 없습니다.
> - `predicted_demand`, `renewable_pen`, `net_load`는 CSV의 16,056행 모두 비어 있고, 학습 노트북에서 0으로 채워집니다. 이로 인한 영향은 [10. 한계와 향후 과제](#10-한계와-향후-과제)에 정리했습니다.

---

### 4-4. Model C — EV 방전 합성 데이터 (`model_c_pre_gen.ipynb`)

실제 차량의 배터리 로그가 없어서, 노트북에 정리한 문헌을 근거로 계수를 정한 공식을 만들고 **20,000행의 합성 데이터**를 생성했습니다(`np.random.seed(42)`).

#### 입력 변수 (난수로 생성)

| 변수 | 범위 | 의미 | 타깃 공식에 사용 |
|------|------|------|:---:|
| `Current_SoC` | 20 \~ 95% | 현재 배터리 잔량 | ✅ |
| `Avg_Energy_Cons` | 4.0 \~ 7.5 | 평소 전비 (km/kWh, 클수록 효율적) | ✅ |
| `Ambient_Temp` | −5 \~ 33°C | 외기온 | ✅ |
| `Route_Elevation` | 0 \~ 800 m | 경로 고도 | ✅ |
| `Speed_Variance` | 5 \~ 40 | 속도 변동성 (운전 성향) | ✅ |
| `Traffic_Index` | 1 \~ 10 | 교통 혼잡도 | ✅ |
| `Precipitation` | 0 / 1 / 5 / 20 (확률 0.7 / 0.15 / 0.1 / 0.05) | 강수량 | ✅ |
| `Battery_SoH` | 85 \~ 100% | 배터리 건강도 | — |
| `Battery_Temp` | 15 \~ 35°C | 배터리 온도 | — |
| `Cumul_Mileage`, `Daily_Dist_Avg`, `Departure_Std`, `Day_of_Week`, `Plug_in_History` | — | 누적 주행거리, 일평균 주행거리, 출발 시간 규칙성, 요일, 충전 습관 지수 | — |

#### 타깃 생성 공식 (`Target_Min_to_10`: SoC 10% 도달까지 남은 시간, 분)

노트북의 `calculate_target_perfect()` 함수입니다. 주석은 짧게 정리해 옮겼습니다.

```python
def calculate_target_perfect(row):
    usable_soc = row['Current_SoC'] - 10

    hvac_load = 0
    if row['Ambient_Temp'] < 5:    hvac_load = 1.5   # 히터
    elif row['Ambient_Temp'] > 28: hvac_load = 0.8   # 에어컨

    rain_factor    = 1.05 if row['Precipitation'] > 5 else 1.0
    traffic_factor = 1.0 + (row['Traffic_Index'] * 0.02)
    temp_factor    = 1.0 if row['Ambient_Temp'] > 15 else 1.0 + (15 - row['Ambient_Temp']) * 0.02
    elev_factor    = 1.0 + (row['Route_Elevation'] / 1000) * 0.5
    speed_factor   = 1.0 + (row['Speed_Variance'] / 100)

    consumption_rate = (10 / row['Avg_Energy_Cons']) * temp_factor * elev_factor \
                       * speed_factor * rain_factor * traffic_factor
    target_min = (usable_soc * 5) / (consumption_rate + hvac_load)

    noise = np.random.uniform(0.95, 1.05)            # ±5% 노이즈
    return round(max(target_min * noise, 5), 1)
```

생성된 타깃은 평균 70.1분, 중앙값 63.4분이고 6.5분에서 259.7분 사이에 분포합니다. 전체의 46.6%가 경보 기준(60분) 이하입니다.

> `Battery_SoH`와 `Battery_Temp`는 데이터에 들어 있지만 타깃 공식에는 쓰이지 않습니다. 따라서 이 두 변수와 타깃 사이에는 의도된 관계가 없습니다.

<details>
<summary><b>계수 설정 근거 (노트북에 정리된 문헌 목록)</b></summary>

| 요인 | 근거 자료 (노트북 기재) | 코드 반영 |
|------|-------------------------|-----------|
| 외기온 | *Heliyon* 10 (2024) — [PMC11648223](https://pmc.ncbi.nlm.nih.gov/articles/PMC11648223/) | `temp_factor`: 15°C보다 1°C 낮아질 때마다 소모율 +2% |
| 운전 습관 | IEEE (2023), *Impact of Driving Behaviour on Energy Consumption* — [10069293](https://ieeexplore.ieee.org/document/10069293/) | `speed_factor = 1 + Speed_Variance/100` |
| 도로 고도 | arXiv:2604.20764 — [링크](https://arxiv.org/html/2604.20764v1) | `elev_factor = 1 + Elevation/1000 × 0.5` |
| 공조(HVAC) | SAE 2021-28-0124, *Balancing of HVAC System Energy Consumption in EVs* — [링크](https://www.sae.org/papers/balancing-hvac-system-energy-consumption-electric-vehicles-2021-28-0124) | `hvac_load`: 5°C 미만 1.5, 28°C 초과 0.8 |
| 강수 | *Scientific Reports* (2022) — [s41598-022-10815-z](https://www.nature.com/articles/s41598-022-10815-z) | `rain_factor`: 강수량이 5를 넘으면 1.05 |
| 교통 혼잡 | *Transportation Research Part D* (2023) — [S136192092300045X](https://www.sciencedirect.com/science/article/pii/S136192092300045X) | `traffic_factor = 1 + Traffic_Index × 0.02` |
| 측정 오차 | *Nature Energy* 4 (2019), *Data-driven prediction of battery cycle life before capacity degradation* — [doi](https://doi.org/10.1038/s41560-019-0356-8) | 최종값에 ±5% 균등 노이즈 |

각 문헌에서 인용한 문구와 수치 해석은 `model_c_pre_gen.ipynb`의 마크다운 셀에 정리되어 있습니다.

</details>

---

## 5. 모델링

모든 학습과 평가는 `integrated_modeling.ipynb` 하나에서 진행합니다.

### 5-1. 공통 설정 (`Config`)

| 항목 | 값 | 항목 | 값 |
|------|----|------|----|
| `SEED` | 42 | `MAX_ENC_LEN` | 168 (과거 7일 참조) |
| `MAX_PRED_LEN` | 24 (24시간 예측) | `BATCH_SIZE` | 32 |
| `MAX_EPOCHS` / `PATIENCE` | 100 / 15 | `N_TRIALS_C` / `EARLY_STOP_C` | 100 / 50 |
| `SMP_LOW_THRESHOLD` | 80.0 원/kWh | `DISCHARGE_WARN_MIN` | 60분 |

### 5-2. Model A · B — Temporal Fusion Transformer

**학습 노트북에서 추가로 만드는 피처**

- **Model A**: `HDD`·`CDD`(기준 18°C), `CDD_sq`, `열대야`(25°C 이상), `폭염`(33°C 이상), `체감온도`, `기온변화_24h`, `기온_72h평균`, `기온_168h평균`, `month_sin`·`month_cos`, `계절`
- **Model B**: `month_sin`·`month_cos`, `lag_smp_48h`, `smp_roll_mean24`, `smp_roll_std24`, `mainland_diff`, `solar_wind_ratio`

**입력 구성**

TFT는 입력을 두 종류로 나눕니다. *알려진(known)* 변수는 예측하려는 미래 24시간의 값도 입력으로 넣고, *미지(unknown)* 변수는 과거 값만 넣습니다.

| | 알려진 범주형 | 알려진 연속형 | 미지 연속형 | 합계 |
|---|---|---|---|---|
| Model A | 4 (요일, 주말, 휴일, 계절) | 20 (시간·월 주기, 기상, 냉난방 지표 등) | 9 (전력수요, 생산지수, 관광객, 과거 수요) | 33 |
| Model B | 6 (요일, 주말, 휴일, 특수일 등) | 18 (`predicted_demand`, 재생에너지 예측, 기상 등) | 20 (SMP와 과거 SMP, 연료비, 유가, 환율, 공급예비력 등) | 44 |

**하이퍼파라미터**

```python
TemporalFusionTransformer.from_dataset(
    ds,
    learning_rate          = 5e-4,
    hidden_size            = 64,
    attention_head_size    = 4,
    dropout                = 0.1,    # Model B: 0.15
    hidden_continuous_size = 32,
    output_size            = 7,      # 7개 분위수
    loss                   = QuantileLoss(),
    reduce_on_plateau_patience = 3,
    weight_decay           = 1e-4,
)
```

- **타깃 정규화**: Model A는 `GroupNormalizer(transformation='softplus')`를, Model B는 음수 SMP가 있어 변환 없는 `GroupNormalizer`를 씁니다.
- **점 예측**: 평가에는 7개 분위수 가운데 중앙값(인덱스 3)을 씁니다.
- **여름 가중 샘플링 (Model A)**: `WeightedRandomSampler`로 6·7·8월에 끝나는 학습 윈도우에 3배 가중치를 줍니다.
- **최종 학습**: 마지막 24시간을 뺀 구간으로 학습하고, 마지막 24시간으로 검증합니다. `EarlyStopping`, `ModelCheckpoint`(val_loss 기준), `StochasticWeightAveraging`(`swa_epoch_start=0.6`), `gradient_clip_val=0.1`을 적용했습니다.

**Sliding Window CV**

시간 순서를 지키도록 직접 구현한 슬라이딩 윈도우로 교차검증합니다. 검증 구간은 항상 학습 구간보다 뒤에 놓입니다.

```python
train_size = 24 * 90   # 학습 90일
gap        = 24        # 학습과 검증 사이 24시간
val_size   = 24 * 14   # 검증 14일
step       = 1000      # 1,000시간씩 이동 → 14개 fold
```

### 5-3. Model C — XGBoost + LightGBM 스태킹

- **피처 25개**: 원본 14개와 파생 11개(`soh_adjusted_capacity`, `soc_temp_interaction`, `traffic_energy_loss`, `aggressive_driving`, `est_total_energy_used`, `temp_efficiency_score`, `raw_discharge_estimate`, `user_avg_dist_ratio`, `is_weekend`, `mock_hour`, `is_rush_hour`)
- **데이터 분할**: 무작위로 학습 12,800행, 검증 3,200행, 테스트 4,000행으로 나누고 `RobustScaler`를 적용합니다.
- **튜닝**: Optuna로 XGBoost와 LightGBM을 각각 100회 탐색합니다. 목표는 검증 RMSE 최소화이고, 탐색 중 조기 종료 기준은 50라운드입니다.

```python
params = {
    'n_estimators':     trial.suggest_int('n_estimators', 100, 500),
    'max_depth':        trial.suggest_int('max_depth', 3, 9),
    'learning_rate':    trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
    'subsample':        trial.suggest_float('subsample', 0.6, 1.0),
    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
}
```

- **앙상블**: 최적 파라미터로 만든 두 모델을 `StackingRegressor(final_estimator=Ridge(alpha=1.0), cv=5)`로 결합합니다.
- **튜닝 결과**: 최적 검증 RMSE는 XGBoost 3.1474분, LightGBM 3.1451분입니다.

> `mock_hour`는 노트북을 실행할 때마다 0\~23 사이의 난수로 새로 만들어지는 값이고, `is_rush_hour`는 이 값에서 파생됩니다. 두 변수 모두 타깃과는 관계가 없습니다.

### 5-4. 시나리오 엔진

| 함수 | 역할 |
|------|------|
| `predict_demand_24h()` | Model A로 24시간 전력수요를 예측합니다. `feature_changes`로 입력값을 더하거나 빼서 시나리오를 만듭니다. |
| `predict_smp_24h()` | Model B로 24시간 SMP를 예측합니다. Model A 결과를 `predicted_demand`에 넣고 `net_load`, `renewable_pen`을 다시 계산합니다. |
| `predict_discharge_time()` | 차량 한 대의 입력으로 파생 피처를 계산한 뒤 Model C로 방전 시간을 예측합니다. (최소 1분) |
| `detect_smp_low_windows()` | SMP 예측에서 80원/kWh 미만인 연속 구간을 찾습니다. |
| `check_overlap_and_alert()` | 교차·방전 임박 여부를 판정하고 결과를 출력합니다. |

이 밖에 Model C 데이터로 운전자 군집 분석(K-Means 3개 군집과 UMAP 시각화)도 합니다. 군집 이름(안전·공격적·장거리 운전자)은 코드에서 군집 번호에 미리 정해 붙인 것입니다.

---

## 6. 결과

### 6-1. 모델 성능

| 항목 | 값 |
|------|----|
| Model A MAPE / RMSE | 2.05% / 15.91 MW |
| Model B MAPE / RMSE | 4.28% / 6.45 원/kWh |
| Model C MAPE / RMSE / MAE / R² | 3.25% / 3.15분 / 2.17분 / 0.9939 |
| Pipeline A→B MAPE | 7.28% |

> 📸 **[캡처 C2] 통합 모델 성능 요약**
> - **위치**: `integrated_modeling.ipynb` → 섹션 6 "통합 모델 평가" → `# ── Model A 평가`로 시작하는 셀의 출력
> - **범위**: "통합 모델 성능 요약" 제목이 있는 `=====` 표 전체 (위쪽 INFO 로그 줄은 제외)
> - **저장**: `images/capture_02_performance_summary.png`

<!-- ![통합 모델 성능 요약](images/capture_02_performance_summary.png) -->

Pipeline A→B는 Model B의 마지막 24시간 입력에서 `predicted_demand`만 Model A의 예측값으로 바꿔 넣고 평가한 결과입니다. 노트북은 Model B 단독 대비 차이(+3.00%p)를 "A 오차 전파 영향"으로 출력합니다. 다만 Model B는 `predicted_demand`가 모두 0인 상태로 학습되었으므로, 이 차이에는 학습 때 보지 못한 값이 입력된 영향도 섞여 있을 수 있습니다.

### 6-2. Sliding Window CV

| | 평균 Val Loss (QuantileLoss) | 표준편차 | 최대 |
|---|---|---|---|
| Model A | 28.73 | 30.88 | 136.28 (Fold 7) |
| Model B | 12.90 | 8.82 | 38.09 (Fold 1) |

<details>
<summary><b>Fold별 손실과 검증 기간</b></summary>

| Fold | 검증 기간 | Model A | Model B |
|:---:|---|---:|---:|
| 0 | 2024-08-31 \~ 09-13 | 14.61 | 7.06 |
| 1 | 2024-10-11 \~ 10-25 | 13.41 | 38.09 |
| 2 | 2024-11-22 \~ 12-06 | 19.54 | 16.88 |
| 3 | 2025-01-03 \~ 01-16 | 28.62 | 7.51 |
| 4 | 2025-02-13 \~ 02-27 | 9.56 | 11.28 |
| 5 | 2025-03-27 \~ 04-10 | 5.63 | 12.66 |
| 6 | 2025-05-08 \~ 05-21 | 30.58 | 8.30 |
| 7 | 2025-06-18 \~ 07-02 | **136.28** | 4.61 |
| 8 | 2025-07-30 \~ 08-13 | 24.90 | 3.57 |
| 9 | 2025-09-10 \~ 09-23 | 26.37 | 10.33 |
| 10 | 2025-10-21 \~ 11-04 | 22.73 | 13.86 |
| 11 | 2025-12-02 \~ 12-16 | 30.37 | 18.64 |
| 12 | 2026-01-13 \~ 01-26 | 11.42 | 5.12 |
| 13 | 2026-02-23 \~ 03-09 | 28.19 | 22.71 |

</details>

Model A는 초여름(2025-06-18 \~ 07-02)을 검증하는 Fold 7에서 손실이 다른 fold보다 훨씬 컸습니다. 여름 가중 샘플링을 적용했는데도 이 구간의 오차는 여전히 큽니다.

### 6-3. 시나리오 시뮬레이션

시나리오는 데이터의 마지막 구간(2026-03-31까지)을 입력으로 씁니다. 출력에 찍힌 시각은 노트북을 실행한 시각(`datetime.now()`)입니다.

| 시나리오 | 입력 변경 | 24h SMP 예측 (원/kWh) | EV 방전까지 | SMP 저가 교차 | 알림 |
|----------|-----------|--------------|-------------|:---:|:---:|
| S1 기준 | 없음 (차량 SoC 68%) | 평균 117.46 / 최저 106.34 | 130.1분 | 없음 | ✅ 없음 |
| S2 재생에너지↑ | 기온·CDD −3, `forecast_solar` +30, `forecast_wind` +20 (차량 SoC 28%) | 평균 119.00 / 최저 108.03 | 27.9분 | 없음 | 🚨 방전 임박 |
| S3 폭염 | 기온·CDD·체감온도 +5 (차량 SoC 45%, 외기온 38°C) | 평균 117.57 / 최고 134.22 | 57.0분 | 없음 | 🚨 방전 임박 |

> 📸 **[캡처 C3] 시나리오 1 교차 분석 출력**
> - **위치**: `integrated_modeling.ipynb` → "시나리오 1: 기준 케이스" 제목 바로 아래 코드 셀의 출력
> - **범위**: "시나리오 1: 기준 케이스 (충전 여유 있음)" 제목부터 "✅ [정상] 방전 여유 있음..." 아래 `━━━` 줄까지
> - **저장**: `images/capture_03_scenario1.png`

<!-- ![시나리오 1 출력](images/capture_03_scenario1.png) -->

> 📸 **[캡처 C4] 시나리오 2 · 3 교차 분석 출력 (2장)**
> - **위치**: "시나리오 2: EV 방전 시점 × SMP 저가 구간 일치" 아래 코드 셀, "시나리오 3: 폭염" 아래 코드 셀의 출력
> - **범위**: 각 셀의 시나리오 제목부터 "🚨 [긴급 알림] ..." 아래 `━━━` 줄까지. "SMP 저가 구간 : 없음"과 "방전-저가 교차 : ❌ 없음" 줄이 꼭 보이게 캡처해 주세요.
> - **저장**: `images/capture_04_scenario2.png`, `images/capture_05_scenario3.png`

<!-- ![시나리오 2 출력](images/capture_04_scenario2.png) -->
<!-- ![시나리오 3 출력](images/capture_05_scenario3.png) -->

**S4 심야 재생에너지 과잉 — 차량 4대 분석**

- 입력 변경: 기온 −1, HDD +1, `forecast_wind` +50, `forecast_solar` −10, `jeju_mainland_gap_lag_24h` −20
- SMP 예측: 평균 113.72 / 최저 102.56 원/kWh

| 차량 | 현재 SoC | 방전까지 | SMP 저가 교차 | 알림 |
|------|---------:|---------:|:---:|:---:|
| EV-001 | 42% | 79.1분 | 없음 | — |
| EV-002 | 22% | 28.1분 | 없음 | 🚨 |
| EV-003 | 55% | 103.0분 | 없음 | — |
| EV-004 | 15% | 18.9분 | 없음 | 🚨 |

> 📸 **[캡처 C5] 시나리오 4 플릿 분석 출력**
> - **위치**: `integrated_modeling.ipynb` → "시나리오 4: 심야 재생에너지 과잉" 아래 코드 셀의 출력
> - **범위**: "[B 심야재생E] SMP: 평균 113.72 ..." 줄부터 "총 4대 중 2대 충전 알림 발생"까지 (EV-001\~EV-004 표 포함)
> - **저장**: `images/capture_06_scenario4_fleet.png`

<!-- ![시나리오 4 플릿 분석](images/capture_06_scenario4_fleet.png) -->

**시나리오 결과 정리**

- 네 시나리오 모두 예측 SMP가 80원/kWh 아래로 내려가지 않아, **SMP 저가 교차 조건은 한 번도 충족되지 않았습니다.** 발생한 알림은 모두 "60분 이내 방전" 조건 때문입니다.
- S2에서는 태양광·풍력 예측값을 늘렸지만, SMP 예측은 기준보다 오히려 조금 높게 나왔습니다.
- S4에서는 SMP 예측이 기준보다 평균 약 3.7원/kWh 낮아졌습니다.

### 6-4. 결과 해석

#### EDA

- **SMP 저가 시간대**: 전체 기간 중 SMP가 80원/kWh 미만인 시간은 1,620시간입니다. 새벽 3\~6시와 낮 13\~14시에 가장 많이 나타납니다.
- **SMP 상관관계**: `jeju_smp`는 `smp_roll_mean24`와 0.56, `peak_index`와 0.35, `공급예비율`과 −0.34의 상관을 보입니다.
- **Model C 피처와 타깃의 상관**: `Current_SoC`(약 0.8)가 가장 높고, `Route_Elevation`과 `Speed_Variance`는 음의 상관을 보입니다.

#### SHAP — Model C (LightGBM 기준, 테스트셋 4,000행)

| 순위 | 변수 | 평균 \|SHAP\| | 방향 |
|:---:|------|---:|------|
| 1 | `Current_SoC` | 약 20 | 높을수록 남은 시간 증가 |
| 2 | `Avg_Energy_Cons` | 약 9 | 전비(km/kWh)가 높을수록 남은 시간 증가 |
| 3 | `soc_temp_interaction` | 약 8 | — |
| 4 | `Ambient_Temp` | 약 7.5 | 기온이 낮을수록 남은 시간 감소 |
| 5 | `soh_adjusted_capacity` | 약 5.5 | — |
| 6 | `Route_Elevation` | 약 5 | 고도가 높을수록 남은 시간 감소 |
| 7 | `traffic_energy_loss` | 약 3 | — |
| 8 | `Speed_Variance` | 약 2.5 | 변동성이 클수록 남은 시간 감소 |

모델이 학습한 방향은 데이터를 만든 공식의 구조와 일치합니다. 공식에 쓰이지 않은 `Battery_Temp`, `Departure_Std` 등은 기여도가 거의 0입니다. `soh_adjusted_capacity`가 기여하는 것은 이 변수가 `Current_SoC × Battery_SoH`로 계산되어 SoC 정보를 담고 있기 때문으로 보입니다.

> 피처 중요도는 계산 방식에 따라 순위가 달라집니다. EDA의 XGBoost 중요도(gain 기준)에서는 `Current_SoC`(약 0.47)가 가장 크지만, 통합 대시보드의 LightGBM 중요도(분할 횟수 기준)에서는 `Ambient_Temp`가 1위입니다.

#### TFT 변수 중요도 — Model A · B

| | Encoder 상위 변수 | Decoder 상위 변수 |
|---|---|---|
| Model A | 전기업 및 가스업 생산지수(약 17%), 외국인방문객수(약 14%) | 체감온도(약 22%), 기온변화_24h·HDD(각 약 12%) |
| Model B | `fuel_cost_unit`(약 11%), `smp_roll_std24`(약 9%), `net_load`(약 8%), `smp_rolling_24h_mean`(약 8%), `usd_krw`(약 7%) | `is_holiday`(약 20%), `temperature_forecast`(약 10%) |

해석할 때는 다음 사항을 함께 봐야 합니다.

- 이 결과는 검증 데이터로더, 즉 **마지막 24시간 한 구간**으로 계산한 값입니다.
- Model A의 attention은 168개 시점 모두 약 0.005952(= 1/168)이고, 시점 간 차이는 10⁻⁸ 수준입니다. 사실상 모든 과거 시점에 같은 가중치를 준 것이어서, 특정 시점에 의미를 두기 어렵습니다.
- 그룹이 `jeju` 하나뿐이라 Static 변수 중요도(`group_id`, `encoder_length`)는 해석할 의미가 크지 않습니다.
- Model B의 `net_load`, `predicted_demand`, `renewable_pen`은 학습 중 값이 항상 0이었습니다. 따라서 이 변수들의 중요도 수치를 실제 영향력으로 해석하면 안 됩니다.

### 6-5. 결과 그래프

모든 그래프는 `integrated_modeling.ipynb`의 실행 출력이며, `images/` 폴더에 들어 있습니다.

<details open>
<summary><b>EDA 대시보드 · 통합 대시보드 · SHAP</b></summary>

**A × B × C 통합 EDA 대시보드**

![통합 EDA 대시보드](images/01_eda_dashboard.png)

**EV 배터리 방전 × SMP 저가 교차 감지 — 통합 대시보드**

![통합 대시보드](images/02_integrated_dashboard.png)

**SHAP Summary / Mean |SHAP| — Model C**

![SHAP 분석](images/03_shap_model_c.png)

</details>

<details>
<summary><b>TFT 해석 — Model A (전력수요)</b></summary>

![Model A Attention](images/04_tft_a_attention.png)
![Model A Static 변수 중요도](images/05_tft_a_static_importance.png)
![Model A Encoder 변수 중요도](images/06_tft_a_encoder_importance.png)
![Model A Decoder 변수 중요도](images/07_tft_a_decoder_importance.png)

</details>

<details>
<summary><b>TFT 해석 — Model B (SMP)</b></summary>

![Model B Attention](images/08_tft_b_attention.png)
![Model B Static 변수 중요도](images/09_tft_b_static_importance.png)
![Model B Encoder 변수 중요도](images/10_tft_b_encoder_importance.png)
![Model B Decoder 변수 중요도](images/11_tft_b_decoder_importance.png)

</details>

<details>
<summary><b>운전자 군집 분석 (K-Means + UMAP)</b></summary>

![운전자 군집 분석](images/12_driver_clustering.png)

군집별 평균 방전 시간은 공격적 운전자 77.6분, 안전 운전자 65.2분, 장거리 운전자 65.8분입니다. 오른쪽 "충전 적기" 히트맵은 시간대별 평균 SMP가 모두 80원/kWh 이상(최저 91.5원/kWh)이라 모든 칸이 0으로 나옵니다.

</details>

<details>
<summary><b>Optuna 수렴 곡선 · CV Fold별 손실</b></summary>

![Optuna 수렴 및 CV 손실](images/13_optuna_cv_curves.png)

</details>

---

## 7. 구현 포인트

### 7-1. 시간축 정합성 관리

- **Hour-ending 변환**: 전력시장 데이터의 1\~24시 표기를 `make_timestamp_hour_ending()`으로 변환해 24시를 다음 날 00시로 처리합니다. Model A 전처리에서도 전력수요 데이터에 같은 규칙(24시 → 다음 날 0시)을 적용했습니다.
- **시간축 자동 검수**: Model B 전처리의 단계별 산출물은 16,056개 timestamp와 정확히 일치하는지, 중복이 없는지를 `assert`로 확인한 뒤 저장됩니다.
- **파일명 정규화**: 한글 파일명의 유니코드 정규화 형식(NFC/NFD)이 달라 파일을 찾지 못하는 일을 막기 위해, `unicodedata.normalize('NFC', ...)`로 이름을 맞춘 뒤 원천 파일을 찾습니다.
- **인코딩·기호 처리**: `utf-8-sig`, `utf-8`, `cp949`, `euc-kr` 순서로 인코딩을 시도해 파일을 읽고, 숫자 열의 쉼표와 특수 대시(`−`)를 정리한 뒤 숫자로 변환합니다.

### 7-2. Walk-Forward OOF 재생에너지 피처

태양광·풍력 발전 **실적**을 SMP 예측 입력으로 그대로 쓰면, 예측 시점에는 알 수 없는 정보가 들어갑니다. 그래서 기상·달력 변수 25개로 발전량을 예측하는 보조 모델(`HistGradientBoostingRegressor`)을 만들고, 그 예측값을 `forecast_solar`, `forecast_wind`로 씁니다.

| 항목 | 내용 |
|------|------|
| 검증 방식 | 확장형 Walk-Forward: 처음 60일로 학습한 뒤, 학습 구간을 넓혀 가며 다음 30일씩 예측해 OOF 예측값을 만듭니다. |
| OOF 성능 | 태양광 R² 0.962 (MAE 6.98) · 풍력 R² 0.170 (MAE 14.63) |
| 야간 보정 | 0\~5시와 22\~23시 중 일사량이 0에 가까운 시간은 태양광 예측을 0으로 고정합니다. |
| 값의 출처 | OOF 예측 12,457시간. OOF를 만들 수 없는 처음 60일(1,440시간)과 실적이 없는 2026-01-01 01시 이후(2,159시간)는 전체 실적으로 학습한 최종 모델의 예측으로 채웁니다. |

> 처음 60일은 그 이후 시점까지 학습한 모델의 예측값으로 채웠기 때문에, 이 구간에 한해서는 미래 정보가 완전히 배제되지 않았습니다. 또한 풍력 예측의 설명력(R² 0.170)은 낮은 편입니다.

> 📸 **[캡처 C7] 재생에너지 보조 모델 OOF 성능표**
> - **위치**: `model_b_pre.ipynb` → 맨 아래 섹션 9 "전체 실행"의 `RUN_ALL` 셀 출력 중간 ("solar folds", "wind folds" 표 다음)
> - **범위**: `target / n / mae / rmse / r2` 표 2행. 가능하면 바로 아래의 "forecast source 분포" 표까지 함께 캡처해 주세요.
> - **저장**: `images/capture_08_renewable_oof.png`

<!-- ![재생에너지 OOF 성능](images/capture_08_renewable_oof.png) -->

### 7-3. 나눗셈 파생 피처의 inf · NaN 처리 (Model B)

```python
df_b['solar_wind_ratio'] = (df_b['forecast_solar'] /
                             (df_b['forecast_wind'] + 1e-8)).clip(upper=100)

for _col in ['predicted_demand', 'net_load', 'renewable_pen']:
    if _col in df_b.columns:
        df_b[_col] = pd.to_numeric(df_b[_col], errors='coerce')
        df_b[_col] = df_b[_col].replace([np.inf, -np.inf], np.nan)
        df_b[_col] = df_b[_col].interpolate(method='linear').bfill().ffill().fillna(0)
```

분모에 `1e-8`을 더해 0으로 나누는 상황을 막고, `inf → NaN → 선형 보간 → bfill/ffill → 0` 순서로 값을 정리합니다. CV fold를 만들 때도 fold마다 학습·검증 구간에 보간을 다시 적용해 구간 경계의 결측을 처리합니다.

### 7-4. 주기 인코딩

시간(0\~23)과 월(1\~12)을 정수 그대로 넣으면 23시와 0시, 12월과 1월이 서로 멀리 떨어진 값이 됩니다. 이를 사인·코사인 쌍으로 바꿔 순환 구조를 반영했습니다.

```python
df['hour_sin']  = np.sin(2 * np.pi * df['datetime'].dt.hour / 24)
df['hour_cos']  = np.cos(2 * np.pi * df['datetime'].dt.hour / 24)
df['month_sin'] = np.sin(2 * np.pi * df['datetime'].dt.month / 12)
df['month_cos'] = np.cos(2 * np.pi * df['datetime'].dt.month / 12)
```

### 7-5. 여름 구간 가중 샘플링 (Model A)

데이터에서 전력수요가 가장 높은 달은 7·8월입니다(월평균 840 MW·897 MW, 최대 1,178.6 MW / 2024-08-05 14시). 이 시기를 더 자주 학습하도록, 학습 윈도우의 끝 시점이 6·7·8월이면 3배 가중치를 줍니다.

```python
sample_end_positions = tr_ds.index['index_end'].values
sample_months = train_df['datetime'].iloc[sample_end_positions].dt.month.values
weights = [3.0 if m in [6, 7, 8] else 1.0 for m in sample_months]

sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
tr_dl = tr_ds.to_dataloader(train=True, batch_size=Config.BATCH_SIZE,
                             num_workers=2, sampler=sampler, shuffle=False)
```

3배라는 배율을 고른 근거나 다른 배율과의 비교 결과는 노트북에 없습니다.

---

## 8. 기술 스택

| 분류 | 사용 도구 |
|------|-----------|
| 언어 · 환경 | Python 3.12.13, Google Colab (NVIDIA Tesla T4, CUDA 12.8) |
| 시계열 딥러닝 | PyTorch, Lightning, pytorch-forecasting (Temporal Fusion Transformer) |
| 트리 모델 · 앙상블 | XGBoost, LightGBM, scikit-learn (`StackingRegressor`, `Ridge`, `HistGradientBoostingRegressor`, `RobustScaler`, `KMeans`) |
| 하이퍼파라미터 탐색 | Optuna |
| 모델 해석 · 시각화 | SHAP, UMAP, matplotlib, seaborn |
| 데이터 처리 | pandas, NumPy |

---

## 9. 실행 방법

### 9-1. 검증된 실행 환경

`integrated_modeling.ipynb`의 환경 확인 셀에 출력된 값입니다.

| 패키지 | 버전 | 패키지 | 버전 |
|--------|------|--------|------|
| Python | 3.12.13 | torch | 2.10.0+cu128 |
| pandas | 2.2.2 | pytorch-forecasting | 1.7.0 |
| numpy | 2.0.2 | pytorch-lightning | 2.6.1 |
| scikit-learn | 1.6.1 | xgboost | 3.2.0 |
| optuna | 4.8.0 | lightgbm | 4.6.0 |
| shap | 0.51.0 | umap-learn | 0.5.12 |
| matplotlib | 3.10.0 | seaborn | 0.13.2 |

> 📸 **[캡처 C1] 재현 환경 확인 출력**
> - **위치**: `integrated_modeling.ipynb` → 섹션 0 "환경 설정"의 세 번째 코드 셀 (`libraries = [...]` 목록이 있는 셀)의 출력
> - **범위**: "[재현 환경 확인 결과]"부터 마지막 `-----` 구분선까지 (파이썬 버전, 운영체제, GPU, 패키지 13개 버전)
> - **저장**: `images/capture_01_environment.png`

<!-- ![재현 환경 확인](images/capture_01_environment.png) -->

### 9-2. 패키지 설치 (노트북 첫 셀)

```bash
!pip install -q pytorch-forecasting pytorch-lightning
!pip install -q xgboost lightgbm shap optuna umap-learn scikit-learn
!apt-get install -y fonts-nanum -q   # 그래프 한글 폰트
```

### 9-3. 데이터 경로

`ax_team/` 폴더를 Google Drive의 `MyDrive/` 아래에 두면 `Config`의 기본 경로와 맞습니다. 다른 위치에 둔다면 `BASE_PATH`만 바꾸면 됩니다.

```python
class Config:
    BASE_PATH = '/content/drive/MyDrive/ax_team/'
    SAVE_PATH = BASE_PATH + 'ax_modeling/'
    PATH_A    = BASE_PATH + 'ax_data/model_a/model_a_data.csv'
    PATH_B    = BASE_PATH + 'ax_data/model_b/model_b_data.csv'
    PATH_C    = BASE_PATH + 'ax_data/model_c/model_c_data.csv'
```

> **주의**: CSV를 찾지 못하면 노트북은 오류 없이 **더미 데이터로 대신 실행**됩니다. 실행 후 `✅ Model A 데이터 로드 성공`(B, C도 같은 형식) 메시지가 출력되는지 꼭 확인해 주세요.

### 9-4. 노트북 실행 순서 (`integrated_modeling.ipynb`)

| 섹션 | 내용 |
|------|------|
| 0 | 환경 설정 (패키지 설치, 임포트, Drive 마운트, `Config`) |
| 1 | 데이터 로드 및 피처 생성 (Model A · B · C) |
| 2 | EDA 대시보드 |
| 3 | TFT 피처 정의 및 검증 |
| 4 | Sliding Window CV → 전체 학습 (Model A · B) |
| 5 | Model C 학습 (Optuna → XGB + LGBM 스태킹) |
| 6 | 통합 평가 (MAPE · RMSE · MAE · R², Pipeline A→B) |
| 7 | 시나리오 1\~4 (SMP 저가 × EV 방전 교차 판정, 차량 4대 분석) |
| 8 | 통합 대시보드 |
| 9 | XAI (SHAP, TFT 변수 중요도) |
| 10 | 운전자 군집 분석 (K-Means + UMAP) |
| 11 | Optuna 수렴 곡선 · CV 손실 시각화 |
| 12 | 최종 요약 |

노트북은 실행할 때마다 모델을 새로 학습합니다. 다시 학습하면 Optuna 탐색과 GPU 연산의 무작위성 때문에 지표가 조금씩 달라질 수 있습니다. 저장소에 있는 학습된 모델을 그대로 쓰려면 노트북과 같은 방식으로 불러오면 됩니다.

```python
import joblib
from pytorch_forecasting import TemporalFusionTransformer

tft_a = TemporalFusionTransformer.load_from_checkpoint('ax_team/ax_modeling/tft_a_best.ckpt')
tft_b = TemporalFusionTransformer.load_from_checkpoint('ax_team/ax_modeling/tft_b_best.ckpt')

stacking_c = joblib.load('ax_team/ax_modeling/stacking_c.pkl')
scaler_c   = joblib.load('ax_team/ax_modeling/scaler_c.pkl')
# Model C 입력은 feature_engineering_c()와 같은 25개 피처를 같은 순서로 만든 뒤 scaler_c로 변환해야 합니다.
```

### 9-5. 전처리 노트북

`model_a_pre.ipynb`와 `model_b_pre.ipynb`는 저장소에 없는 원천 CSV가 있어야 실행됩니다. 노트북마다 쓰는 경로도 다릅니다.

- `model_a_pre.ipynb`, `model_c_pre_gen.ipynb`: `/content/drive/MyDrive/ax_team/ax_data/...`
- `model_b_pre.ipynb`: `/content/drive/MyDrive/Projects/2026_AX_ECOTHON/ax_team/ax_data/model_b/` 아래의 `RAW/`, `전처리/` 폴더

---

## 10. 한계와 향후 과제

### 현재 한계

| 구분 | 내용 |
|------|------|
| **연쇄 구조** | Model B는 `predicted_demand`, `net_load`, `renewable_pen`이 모두 0인 상태로 학습되었습니다. Model A의 예측값은 시나리오와 Pipeline 평가에서만 입력되므로, 학습 단계에는 수요와 가격의 연결이 반영되지 않았습니다. |
| **평가 범위** | Model A·B의 최종 지표는 24시간 한 구간에서 계산되었고, 같은 구간이 체크포인트 선택에도 쓰였습니다. |
| **미래 기상 가정** | Model A의 기상 변수와 Model B의 `*_forecast` 기상 변수는 실제 예보가 아니라 **관측값**입니다. 미래 날씨를 정확히 안다고 가정한 셈이어서, 실제 예보를 쓰면 성능이 낮아질 수 있습니다. |
| **합성 데이터** | Model C는 공식으로 만든 데이터를 같은 방식으로 만든 테스트셋에서 평가했습니다. 실제 차량 데이터에서의 성능은 확인되지 않았습니다. |
| **시나리오 입력 범위** | 일부 시나리오 입력이 학습 데이터의 범위를 벗어납니다. 예: S3의 외기온 38°C(학습 범위 −5\~33°C)와 배터리 온도 39°C(15\~35°C), EV-004의 SoC 15%(20\~95%)와 고도 900m(0\~800m) |
| **알림 로직** | 네 시나리오 모두 SMP 저가 교차가 일어나지 않아, 교차 판정이 실제로 작동하는 사례는 아직 확인되지 않았습니다. 또한 SHAP 기반 자연어 설명(`generate_nlp_explanation_c`)은 `alert` 값만 보고 문구를 고르기 때문에, 교차가 없어도 "방전 시점과 저가 구간이 겹친다"는 문장이 출력됩니다. |
| **CV 불안정성** | Model A의 Fold 7(2025-06-18 \~ 07-02) 손실이 CV 평균의 약 4.7배로, 초여름 구간의 예측이 불안정합니다. |
| **음수 SMP** | 음수 SMP는 76시간(0.47%)으로 드물고, 현재는 `is_negative_smp`를 입력 피처로만 씁니다. 음수 구간을 따로 예측하는 분류 모델은 없습니다. |

> 📸 **[캡처 C6] SHAP 기반 자연어 설명 출력 (EV-004)**
> - **위치**: `integrated_modeling.ipynb` → 섹션 9 "XAI — SHAP 기반 Model C 해석 + TFT Attention"의 첫 코드 셀, SHAP 그래프 아래의 텍스트 출력
> - **범위**: "💡 [AI 통합 설명 시스템]"부터 "🚨 방전 시점과 저가 구간이 겹치므로..."까지 (그래프는 제외)
> - **저장**: `images/capture_07_nlp_explanation.png`

<!-- ![자연어 설명 출력](images/capture_07_nlp_explanation.png) -->

### 향후 과제

1. **연쇄 학습 구조 보완** — Model A의 OOF 예측값으로 `predicted_demand`를 채워 Model B를 다시 학습하고, `net_load`와 `renewable_pen`도 같은 방식으로 계산합니다.
2. **검증 체계 강화** — 학습에 쓰지 않은 기간을 테스트 구간으로 따로 두고, 24시간 한 구간이 아닌 여러 구간에 걸친 지표를 보고합니다.
3. **예보 데이터 적용** — 관측값 대신 실제 기상 예보를 입력해 운영 환경과 같은 조건에서 평가합니다.
4. **실차 데이터 확보** — 실제 EV 충방전 로그로 Model C를 다시 학습하고, 합성 데이터에 쓴 계수를 검증합니다.
5. **불확실성 전달** — Model A의 분위수 예측을 Model B에 넘겨, SMP 예측을 구간 형태로 제공합니다.
6. **교차 판정 검증** — SMP 저가 구간이 실제로 나타나는 시간대(새벽·낮)로 시나리오를 구성해 교차 알림 로직을 확인하고, 알림 문구가 실제 발생 원인에 맞게 출력되도록 고칩니다.

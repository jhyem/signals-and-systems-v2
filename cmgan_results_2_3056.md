# CMGAN 음성 잡음 제거 실험 결과

## 1. 목적

본 문서는 딥러닝 기반 음성 잡음 제거 챌린지에서 팀 공통 Baseline(`MaskCNN`) 대비 성능 향상을 위해 직접 학습한 **CMGAN (`cmgan_40m_best.pt`)** 모델의 설정과 Validation 평가 결과를 기록한다.

팀 공통 Baseline을 기준으로 모델 아키텍처, 입력 복소 스펙트럼 표현, 손실 함수, 에너지 기반 세그먼트 샘플링 및 시간예산 학습 전략을 적용하여 달성한 최종 성능을 정리한다.

## 2. 데이터셋

| 항목 | 내용 |
| ----- | ----- |
| 샘플링 주파수 | 16,000 Hz |
| 음성 길이 (검증용) | 3초 (전체 길이 추론) |
| 음성 길이 (학습용 크롭) | 2초 (`CUT_LEN = 32,000`, 에너지 필터링 랜덤 크롭 `MIN_SEG_ENERGY = 1e-5`) |
| 채널 | 모노 (Mono) |
| 학습 데이터 (Train) | 1,296 쌍 |
| 검증 데이터 (Validation) | 164 쌍 |

## 3. 모델 구조 (CMGAN)

* **모델:** CMGAN 생성기 (`ch=64`, `n_tscb=4`)
* **입력:** 노이즈 음성 파형 (발화 단위 RMS 정규화 적용)
* **STFT 설정:** `n_fft=400`, `hop_length=100`, 해밍 윈도우(Hamming window)
* **입력 특징:** Power-law 압축(`compress=0.3`) 크기 스펙트럼 + 실수/허수 성분 (`3`채널: `[mag, real, imag]`)
* **출력:** 이중 디코더 추정 — 시간-주파수 크기 마스크 (`MaskDecoder`) + 복소 잔차 성분 (`ComplexDecoder`)
* **파형 복원:** 마스크가 적용된 크기 성분(`out_mag * cos`, `out_mag * sin`)과 복소 잔차(`c_real`, `c_imag`)를 결합한 뒤, Power-law 역압축(`1.0 / 0.3`) 및 역단시간 푸리에 변환(`iSTFT`) 수행
* **위상 처리:** 복소 스펙트럼 추정을 통해 크기와 위상 정보를 동시에 보정

### 모델 세부 모듈 구성

| 모듈 | 세부 구성 |
| ----- | ----- |
| DenseEncoder | `Conv2d(3 → 64)` + `DilatedDenseNet(depth=4, ch=64)` + Strided `Conv2d` (주파수 축 ×2 다운샘플링) |
| TSCB × 4 | 이중 Conformer 블록 (`시간 Conformer` + `주파수 Conformer`, `dim=64, heads=4, kernel=31`) |
| MaskDecoder | `DilatedDenseNet(4, 64)` + `SPConvTranspose2d(r=2)` + `PReLU` / `Sigmoid(beta=2.0)` 마스크 출력 |
| ComplexDecoder | `DilatedDenseNet(4, 64)` + `SPConvTranspose2d(r=2)` + `Conv2d(64 → 2)` 복소 잔차 출력 |

## 4. 학습 설정

| 항목 | 설정 값 |
| ----- | ----- |
| 랜덤 시드 (Random seed) | 42 |
| 배치 크기 (Batch size) | 4 (`GRAD_ACCUM = 2`, 실효 배치 크기 = 8) |
| 옵티마이저 (Optimizer) | AdamW (`weight_decay = 1e-4`) |
| 웜스타트 체크포인트 | `cmgan_alt_22m.pt` (`missing=0, unexpected=0`) |
| 학습 시간 예산 | `TOTAL_MIN = 40` (마지막 180초는 전체 검증 및 저장용 예약) |
| 학습률 스케줄러 | 경과 시간 기준 Cosine Annealing + 선형 Warmup |
| 연산 정밀도 | 혼합 정밀도 (`fp16` `torch.autocast` + `GradScaler`) |
| 손실 함수 (Loss) | `0.35 * SmoothL1(RI, beta=0.05) + 0.75 * SmoothL1(Mag, beta=0.05) + 0.45 * L1(est, clean_n)` |
| 체크포인트 선정 기준 | Validation PESQ-WB (`quick_idx` 30개 샘플 주기적 중간 점검 → `cmgan_40m_best.pt`) |

## 5. 학습 결과

| 항목 | 결과 |
| ----- | ----- |
| 총 학습 스텝 | 1,537 steps (약 9.5 에폭 분량) |
| 최적 체크포인트 | `cmgan_40m_best.pt` |
| 전체 검증 PESQ-WB | 2.3056 |
| 평가 모드 | PESQ-WB (`"wb"`) |
| 실제 학습 시간 | 약 37.7분 (2,262초) |
| 사용 GPU | NVIDIA Tesla T4 |

40분 시간 예산 학습 중 주기적으로 수행된 Validation PESQ-WB 점검을 기준으로 최적 체크포인트(`cmgan_40m_best.pt`)를 저장하였다.
총 1,537 스텝에서 학습을 정상 종료한 뒤 Validation 164쌍 전체에 대해 최종 평가를 수행하였다.

## 6. 검증(Validation) 평가

Validation 음성 164쌍 전체를 대상으로 모델을 평가하였다.

| 평가 지표 | Noisy 원본 (30개 기준점) | 팀 공통 Baseline | CMGAN (`cmgan_40m_best.pt`) | Baseline 대비 개선폭 |
| ----- | ----- | ----- | ----- | ----- |
| PESQ-WB | 1.3268 | 1.6922 (가이드 1.7537) | **2.3056** | **+0.6134** (가이드 대비 +0.5519) |
| SNR (dB) | - | 13.0604 (가이드 13.6130) | **15.15** (`summary.csv` 확인 필요) | **+2.09 dB** (가이드 대비 +1.54 dB) |

### 평가 요약

* Baseline 향상 후 PESQ-WB: 1.6922 (팀 가이드 기준: 1.7537)
* CMGAN 향상 후 PESQ-WB: **2.3056**
* Baseline 대비 PESQ-WB 개선폭: **+0.6134** (팀 가이드 대비 +0.5519)
* CMGAN 향상 후 SNR: **15.15 dB** (164쌍 전체 정확한 평균은 `cmgan_40m_val_pesq_summary.csv` 참조)
* 검증 샘플 수: 164쌍

## 7. 산출물 파일 목록

* 학습 및 평가 스크립트: `cmgan.py` / `Untitled3.ipynb` (`yunee` 브랜치)
* 최적 모델 체크포인트: `/content/drive/MyDrive/noise_reduction_exp_jy/cmgan_40m_best.pt`
* 최종 스텝 체크포인트: `/content/drive/MyDrive/noise_reduction_exp_jy/cmgan_40m_last.pt`
* 파일별 상세 평가 CSV: `/content/drive/MyDrive/noise_reduction_exp_jy/cmgan_40m_val_pesq_detail.csv`
* 전체 요약 평가 CSV: `/content/drive/MyDrive/noise_reduction_exp_jy/cmgan_40m_val_pesq_summary.csv`

## 8. 결과 해석

직접 학습한 CMGAN 모델은 Validation 데이터셋에서 팀 공통 `MaskCNN` Baseline을 큰 폭으로 상회하였다.

평균 PESQ-WB는 `1.6922`(가이드 `1.7537`)에서 **`2.3056`**으로 상승(+0.6134 / +0.5519)하였으며, SNR 또한 **15 dB**대 수준을 달성하였다.
이러한 성능 향상의 주요 요인은 다음과 같다.

1. 1차원 크기 마스킹(`MaskCNN`) 대신 시간-주파수 이중 Conformer 블록(`TSCB`)과 크기/복소 이중 디코더 구조를 적용한 점
2. Power-law 압축(`0.3`) 복소 STFT 특징을 사용하여 저에너지 음성 고조파 보존과 위상 복원을 동시에 수행한 점
3. 무음 구간 크롭을 필터링(`MIN_SEG_ENERGY = 1e-5`)하고 `SmoothL1(RI + Mag)`과 시간 도메인 `L1` 손실 비율(`0.35 : 0.75 : 0.45`)을 균형 있게 유지한 점

이후 추가로 진행한 후속 비교 실험(`Metric Discriminator` 결합 및 `W_MAG` 비중 확대 미세 조정)에서는 검증 점수가 진동하며 `2.3056`을 넘지 못했으므로, `cmgan_40m_best.pt`를 직접 학습 모델 중 최적 체크포인트로 확정하였다.

## 9. 팀 실험 가이드라인

1. 팀 공통 Baseline(`1.6922` / `13.0604 dB`)을 모든 실험의 공통 기준점으로 사용한다.
2. 최종 제출 모델이 확정되기 전까지 개인 실험 브랜치(`yunee`)와 `main` 브랜치를 분리하여 관리한다.
3. 재현성 확보를 위해 하이퍼파라미터, 웜스타트 이력 및 164쌍 전체 Validation 지표를 빠짐없이 기록한다.
4. 모든 후보 체크포인트는 동일한 `16kHz` PESQ-WB(`"wb"`) 및 SNR 평가 파이프라인을 통해 Validation 164쌍 전체로 비교한다.
5. 모델 비교 시 Validation PESQ-WB를 최우선 지표로 삼고, SNR 및 실제 청감 평가를 보조 지표로 활용한다.
6. 용량이 큰 `.pt` 가중치 파일은 Git 커밋에서 제외하고, 재현 가능한 코드·설정·요약 CSV만 저장소에 반영한다.
7. 팀 공통 평가 절차는 별도의 변경 사항을 문서화하지 않는 한 임의로 수정하지 않는다.
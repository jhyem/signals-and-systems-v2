# 딥러닝 기반 음성 잡음 제거 챌린지

## 1. 프로젝트 개요

본 저장소는 딥러닝 기반 음성 잡음 제거 챌린지를 위한 팀 공통 실험 환경, 모델 구현 및 연구 기록 공간입니다.

잡음이 포함된 음성에서 잡음을 제거하고 깨끗한 음성을 복원하는 것을 목표로 딥러닝 및 디지털 신호 처리 기법을 활용합니다.

제공된 Baseline CNN을 공통 기준 모델로 설정하며, 팀원들은 모델 구조, Loss Function, 입력 표현 방식, 학습 전략 및 전통적인 신호 처리 기법과의 결합 등을 자유롭게 탐색하고 실험할 수 있습니다.

최종 모델 후보는 Validation 성능 및 추가 검증 결과를 바탕으로 선정하며, 현재 저장소에는 1차 제출 후보 모델인 MossFormerGAN 기반 추론 환경이 통합되어 있습니다.

## 2. Baseline 모델

| 항목 | 설정 |
|---|---|
| 샘플링 주파수 | 16 kHz |
| 음성 길이 | 3초 |
| 학습 데이터 | 1,296 쌍 |
| 검증 데이터 | 164 쌍 |
| 모델 | MaskCNN (Conv1d) |
| STFT | n_fft=512, hop_length=128 |
| Loss Function | Log-Magnitude L1 |
| Optimizer | Adam |
| Batch Size | 16 |
| 초기 Learning Rate | 0.001 |

### Baseline Validation 결과

| 평가 지표 | 결과 |
|---|---:|
| PESQ-WB | 1.6922 |
| SNR | 13.0604 dB |

Baseline 모델은 모든 실험의 공통 비교 기준으로 사용합니다.

## 3. 실험 규칙

- Baseline 모델을 공통 출발점으로 사용합니다.
- 실험 방법이나 알고리즘을 사전에 제한하지 않습니다.
- 공통 Train 및 Validation 데이터셋을 사용합니다.
- Validation 데이터 164개 전체를 평가합니다.
- 주요 평가 지표는 평균 PESQ-WB입니다.
- SNR 및 음성 청취 결과를 보조 평가에 활용합니다.
- 모델 구조, Loss Function, 학습 방식, 입력 표현 방식 등을 자유롭게 변경할 수 있습니다.
- 전통적인 DSP 기법과 딥러닝의 결합을 허용합니다.
- 실험 코드, 설정, 결과 및 필요한 모델 가중치를 기록합니다.
- Hidden Test 데이터는 모델 선택 및 실험에 사용하지 않습니다.
- 실험 재현성을 고려하여 설정과 실행 환경을 기록합니다.

## 4. 개발 환경

Python 및 PyTorch 기반 환경을 사용합니다.

필요한 Python 패키지는 `requirements.txt`에 정리되어 있습니다.

Google Colab 환경에서 GPU를 활용한 실험을 진행할 수 있습니다.

실험 환경 및 패키지 버전은 실험 결과를 기록할 때 함께 관리합니다.

## 5. 저장소 구조

```text
team_repo/
├── src/                           # Baseline 공통 소스 코드
├── configs/                        # 실험 설정 파일
│   └── baseline.json
├── checkpoints/
│   └── MossFormerGAN_SE_16K/
│       ├── last_best_checkpoint
│       └── last_best_checkpoint.pt
├── docs/                           # 실험 문서 및 기록 양식
│   ├── baseline_results.md
│   ├── team_experiment_template.md
│   └── experiments/
│       ├── mossformergan_first_submission.md
│       └── mossformergan_validation.csv
├── experiments/                    # 개인 및 팀 실험 자료
├── input/                          # 추론 입력 WAV 파일
├── output/                          # 추론 결과 WAV 파일
├── run_inference.py                 # 제출용 일괄 추론 실행 파일
├── requirements.txt                  # Python 패키지 목록
├── README.md                         # 프로젝트 안내
└── .gitignore                        # Git 제외 파일 설정
```

## 6. 1차 제출 후보 모델

### MossFormerGAN_SE_16K

현재 1차 제출 후보 모델은 ClearVoice에서 제공하는 MossFormerGAN_SE_16K 기반 음성 잡음 제거 모델입니다.

| 항목 | 내용 |
|---|---|
| 모델 | MossFormerGAN_SE_16K |
| 추론 라이브러리 | ClearVoice |
| 추론 방식 | 사전 학습 모델 기반 추론 |
| 샘플링 주파수 | 16 kHz |
| 채널 | Mono |
| 입력 길이 | 3초 (48,000 samples) |
| 모델 가중치 | `checkpoints/MossFormerGAN_SE_16K/last_best_checkpoint.pt` |

### Validation 결과

| 평가 대상 | PESQ | SNR (dB) |
|---|---:|---:|
| Noisy | 1.3947 | 9.6341 |
| Baseline | 1.7537 | 13.6130 |
| MossFormerGAN_SE_16K | 3.1351 | 18.9387 |

MossFormerGAN_SE_16K는 팀 실험 보고서의 Validation 결과 기준으로 현재 우수한 성능을 보인 제출 후보 모델입니다.

해당 결과 및 모델 선정 과정은 `docs/experiments/mossformergan_first_submission.md`에 기록되어 있습니다.

## 7. 제출용 추론 실행 방법


### 7-1. 실행 환경 구성

저장소를 Clone한 후 프로젝트 폴더로 이동합니다.

```bash
git clone https://github.com/jhyem/signals-and-systems-v2.git
cd signals-and-systems-v2
```

Python 패키지를 설치합니다.

```bash
pip install -r requirements.txt
```

### 7-2. 입력 WAV 준비

추론할 WAV 파일을 프로젝트의 `input/` 폴더에 넣습니다.

```text
team_repo/
├── input/
│   ├── test001.wav
│   └── ...
```

입력 파일 조건:

- WAV 형식
- 16 kHz
- Mono
- 3초 (48,000 samples)

입력 파일 이름은 자유롭게 사용할 수 있으며, 추론 후 동일한 파일명으로 결과가 생성됩니다.

### 7-3. 추론 실행

프로젝트 루트에서 다음 명령을 실행합니다.

```bash
python run_inference.py
```

실행 파일은 `input/`에 있는 모든 WAV 파일을 순차적으로 처리하고, 결과를 `output/`에 저장합니다.

### 7-4. 출력 결과

추론이 완료되면 다음과 같이 구성됩니다.

```text
team_repo/
├── input/
│   ├── test001.wav
└── output/
    ├── test001.wav
```

출력 파일은 입력 파일과 동일한 이름을 사용합니다.

### 7-5. 출력 검증

추론 실행 파일은 각 WAV 파일에 대해 다음 항목을 검사합니다.

- 입력 및 출력 샘플링 주파수 일치
- 입력 및 출력 채널 수 일치
- 입력 및 출력 Sample count 일치
- 처리된 파일 수와 출력 파일 수 일치

모든 검사가 통과하면 추론 완료 메시지가 출력됩니다.

### 주의사항

- `input/`에 WAV 파일이 없으면 실행되지 않습니다.
- 입력은 16 kHz Mono WAV 파일이어야 합니다.
- 실행 시 이전 `output/` 폴더의 WAV 파일은 삭제되며, 새 추론 결과가 저장됩니다.
- 모델 가중치 파일 및 포인터 파일이 함께 필요합니다.
- 모델 실행에 필요한 GPU 환경을 권장합니다.

## 8. 실험 및 결과 기록

팀원들은 실험 결과를 `docs/` 및 `experiments/`에 기록합니다.

실험 기록에는 다음 내용을 포함합니다.

- 실험 목적
- 모델 구조 및 변경 사항
- 학습 및 추론 설정
- Validation 성능
- PESQ 및 SNR
- 음성 청취 결과
- 실험 결과 분석
- 최종 모델 선정 근거

공통 Baseline과 제출 후보 모델의 결과를 비교하여 모델 개선 여부를 판단합니다.

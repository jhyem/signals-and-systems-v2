
# TF-Locoformer 음성 잡음 제거 모델

## 1. 프로젝트 개요

신호및시스템 딥러닝 기반 음성 잡음 제거 챌린지의
TF-Locoformer 제출 후보 모델입니다.

공개 사전학습 TF-Locoformer 모델을 사용하며,
추가 파인튜닝 없이 음성 잡음 제거를 수행합니다.

- 모델: TF-Locoformer (DNS-Interspeech2020)
- 입력: 16kHz, Mono, 3초 WAV
- 출력: 16kHz, Mono, PCM16 WAV
- 출력 진폭 보정: 1.48배
- 머신러닝 기반 추가 학습: 없음
- Hidden Test 점수: 미확인

## 2. Validation 결과

164개 음성 파일을 기준으로 평가했습니다.

| 모델 | PESQ-WB | SNR (dB) |
|---|---:|---:|
| Noisy | 1.3947 | 9.6341 |
| MossFormerGAN | 3.1351 | 18.9387 |
| TF-Locoformer | 3.2972 | 20.1883 |

TF-Locoformer가 현재 Validation 데이터에서는
MossFormerGAN보다 높은 성능을 보였습니다.

실제 Hidden Test 성능은 별도 확인이 필요합니다.

## 3. 설치 방법

Python과 PyTorch가 필요합니다.
GPU 사용을 권장합니다.

프로젝트 최상위 폴더에서 실행합니다.

```bash
pip install -r requirements.txt
```

## 4. 실행 방법

프로젝트 최상위 폴더에 `input` 폴더를 만들고
16kHz Mono, 3초 길이의 WAV 파일을 넣습니다.

```text
signals-and-systems-v2/
├── input/
│   ├── test001.wav
│   └── test002.wav
├── output/
├── run_inference.py
├── requirements.txt
└── experiments/
    └── tflocoformer_candidate_v1/
        ├── config.yaml
        ├── tflocoformer_inference.py
        ├── standalone/
        └── checkpoints/
            └── valid.loss.ave_5best.pth
```

다음 명령으로 추론합니다.

```bash
python run_inference.py
```

처리가 완료되면 `output` 폴더에
입력 파일과 동일한 이름으로 결과가 저장됩니다.

## 5. 모델 구성

- 최상위 `run_inference.py`:
  제출용 일괄 추론 실행 파일
- `experiments/tflocoformer_candidate_v1/`:
  TF-Locoformer 모델 구현 및 설정
- `checkpoints/valid.loss.ave_5best.pth`:
  공개 사전학습 모델 가중치

기존 MossFormerGAN 관련 파일은
과거 비교 실험 자료로 남겨두었습니다.
최상위 실행 파일은 TF-Locoformer를 실행합니다.

## 6. 모델 출처 및 참고

공식 TF-Locoformer:
https://github.com/merlresearch/tf-locoformer

Mitsubishi Electric Research Laboratories (MERL)의
공개 모델 구현과 사전학습 가중치를 사용했습니다.

원본 구현의 라이선스는 Apache-2.0입니다.
모델을 직접 학습하거나 파인튜닝한 결과는 아닙니다.

## 7. 제출 전 확인 사항

- 입력 파일이 16kHz Mono, 48000샘플인지 확인
- 모델 가중치가 포함되어 있는지 확인
- requirements 설치 및 추론 실행 확인
- 입력 파일 수와 출력 파일 수 일치 확인
- Hidden Test 결과는 별도로 비교
- 원본 모델 라이선스 고지 확인

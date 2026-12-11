# TF-Locoformer 60% + GRE-Net DNS 40% 앙상블 후보

## 채점 환경 안내 — 인터넷 연결 필요

**이 후보는 첫 실행 시 GRE-Net의 원본 코드 및 사전학습 가중치를 GitHub에서 받아옵니다.**
따라서 아래 두 방식 중 하나가 준비되어 있어야 정상 실행됩니다.

- **인터넷 연결이 가능한 채점 환경:** `git` 실행 및 `https://github.com/wangchengzhong/GRE-Net.git` 접근을 허용해 주세요. 최초 실행 시 코드·가중치를 자동으로 받아 캐시에 저장하며, 이후에는 다운로드한 캐시를 재사용합니다.
- **인터넷 연결이 불가능한 채점 환경:** 실행 전에 [GRE-Net 원본 저장소](https://github.com/wangchengzhong/GRE-Net)의 코드 및 DNS 사전학습 가중치를 `experiments/gre_net_original/`에 배치하거나, `SS_GRE_DIR` 환경 변수로 해당 경로를 지정해야 합니다. 원본 버전 `562a782a0bc655b5d58ab50c3f231589abb59494`를 사용했습니다.

**주의:** README의 안내는 인터넷 사용 권한을 자동으로 부여하지 않습니다. 네트워크 접속과 필요한 라이브러리 설치가 허용되지 않는 환경에서는, 위 외부 파일을 미리 준비하지 않으면 실행이 실패합니다. 제출 전 채점 환경의 인터넷·외부 의존성 허용 여부를 확인해 주세요.

## 실험 결과 (Validation 164개, 16kHz, 3초)

| 모델 | PESQ-WB (높을수록 좋음) | SNR (dB, 높을수록 좋음) |
|---|---:|---:|
| TF-Locoformer 단독 (gain=1.48) | 3.2972 | 20.1883 |
| GRE-Net DNS 단독 | 3.1584 | 18.0683 |
| **TF-Locoformer 60% + GRE-Net 40%** | **3.3705** | 19.7586 |

- Validation PESQ-WB: TF 단독 대비 +0.0733.
- 혼합은 **각 모델의 16-bit PCM WAV 출력**에 적용했습니다.
- SNR은 TF 단독보다 0.4297 dB 낮아졌습니다.
- **Hidden Test 성능은 아직 측정하지 않았습니다.**
- 재학습/파인튜닝 없이 공개된 사전학습 모델의 추론 결과만 결합했습니다.
- 혼합 비율은 동일 Validation에서 선택한 값이므로 Hidden Test 성능을 보장하지 않습니다.

## 실행

1. Python 및 의존성 설치: `pip install -r requirements.txt`
2. `input/`에 16kHz, mono, 정확히 3초(48000 samples)의 WAV 파일 배치
3. `python run_inference.py`
4. `output/`에 입력과 동일한 이름의 PCM16 WAV 생성

TF-Locoformer 가중치와 구현은
`experiments/tflocoformer_candidate_v1/`에서 로드합니다.
GRE-Net은 첫 실행 때 공식 원본 GitHub 저장소로부터 **소스와 가중치**를
사용자 홈 디렉터리의 캐시에 다운로드합니다. 동일 컴퓨터에서
두 번째 실행부터는 캐시를 사용합니다.

**주의: 첫 실행에 Git 및 인터넷 접근이 필요합니다.**
채점 환경에 인터넷 접근이 없다면 반드시 실행 전에 원본 GRE-Net 코드를
`experiments/gre_net_original/`에 설치하고 정상 작동을 확인해야 합니다.
`SS_GRE_DIR` 환경 변수로 다른 GRE-Net 경로를 지정할 수도 있습니다.

## 출처 / 모델 사용 범위

- TF-Locoformer 원본: https://github.com/merlresearch/tf-locoformer
  - DNS-Interspeech2020 16kHz 사전학습 가중치와 모델 구조 사용
- GRE-Net 원본: https://github.com/wangchengzhong/GRE-Net
  - DNS-2020 체크포인트 `checkpoints/g_dns_best`, `checkpoints/config.json`
  - 공식 추론 스크립트 `inference_denoising.py` 사용
  - 실험 시 확인한 원본 버전:
    `562a782a0bc655b5d58ab50c3f231589abb59494`

GRE-Net 원본 저장소에는 명시적인 LICENSE 파일이 확인되지 않아,
이 후보 패치 ZIP에는 GRE-Net의 소스나 가중치를 **재배포하지 않습니다**.
공개 GitHub 저장소에 원본 파일을 직접 추가하려면 별도 재배포 허용 여부를
확인해야 합니다.

## 기존 브랜치와의 관계

이 패치는 `feature/tflocoformer-candidate` 브랜치의 세 **최상위** 파일
(`run_inference.py`, `requirements.txt`, `README.md`)만 교체합니다.
기존 TF-Locoformer 가중치, 구성 파일, 자체 실험 폴더는 유지됩니다.

제출용으로 사용하기 전에 **새 후보를 실제 채점 실행 조건에서 재검증**해야 합니다.

# MossFormerGAN 기반 음성 잡음 제거 — 1차 제출 후보

## 1. 실험 개요
- 날짜: 2026-11-29
- 목적: 딥러닝 음성 향상 모델 중 Validation PESQ-WB가 높은 모델 선정
- 선정 모델: MossFormerGAN_SE_16K
- 방식: 공개 사전학습 가중치를 사용한 추론
- 추가 학습 또는 파인튜닝: 수행하지 않음
- 데이터: 공통 Validation clean/noisy 164쌍, 16kHz, 3초

## 2. 모델 및 실험 방법
- 공유 기준 모델: MaskCNN
- 후보 모델: FRCRN_SE_16K, MossFormer2_SE_48K, MossFormerGAN_SE_16K
- MossFormer2는 16kHz 입력을 48kHz로 리샘플링하여 추론한 뒤 16kHz로 복원
- 성능 비교 지표: 평균 PESQ-WB(우선), 평균 SNR(보조)
- Clean 정답은 평가에만 사용하고 추론 입력에는 사용하지 않음
- 세 후보 모두 별도 추가 학습 없이 사전학습 가중치로 평가

## 3. Validation 결과

| 모델 | 평균 PESQ-WB | 평균 SNR(dB) |
|---|---:|---:|
| Noisy | 1.3947 | 9.6341 |
| 팀 공유 Baseline | 1.7537 | 13.6130 |
| FRCRN | 2.7093 | 16.9431 |
| MossFormer2 | 2.6889 | 16.6609 |
| MossFormerGAN | 3.1351 | 18.9387 |

공유 Baseline 값은 팀 실험 가이드 기준이다.
저장소 README의 초기 예제 Baseline 수치와는 구분한다.

## 4. 모델 선정 근거
MossFormerGAN이 세 후보 중 PESQ-WB와 SNR 모두 가장 높았다.
MossFormerGAN과 FRCRN의 파일별 비교에서는 164개 중
MossFormerGAN 152개, FRCRN 12개에서 각각 우세했다.
따라서 첫 제출 모델로 MossFormerGAN을 선택했다.

## 5. 실행 방법
프로젝트 루트에서 필요한 패키지를 설치한 후 실행한다.

    pip install -r requirements.txt
    python run_inference.py

- 입력: 프로젝트 루트의 input/ 폴더 안에 있는 16kHz 모노 WAV
- 출력: 프로젝트 루트의 output/ 폴더
- 출력 파일명: 입력 파일명과 동일
- 출력 샘플 수: 입력과 동일하게 유지 및 검사
- 필요한 추론 가중치는 저장소 내 checkpoints/ 폴더에 포함
- 판별기 가중치는 추론에 불필요하여 제외

## 6. 재현성 확인
- Colab GPU 환경에서 검증
- Python: 3.13.16
- ClearVoice: 0.1.2
- NumPy: 1.26.4
- 모델 가중치: last_best_checkpoint.pt
- 별도 실행 프로그램의 단일 파일 PESQ: 4.157716
- 기존 단일 파일 평가값 4.157716과 일치
- Hugging Face 캐시 격리 상태에서 실행 성공
- 완전한 네트워크 차단 환경 및 Hidden Test 성능은 아직 미검증

## 7. 외부 모델 및 가중치 출처
- 프로젝트: ClearerVoice-Studio
- 원본 코드: https://github.com/modelscope/ClearerVoice-Studio
- 가중치: https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K
- 라이선스: Apache-2.0 (공식 모델 카드 기준)
- 외부 사전학습 모델을 활용했으며, 자체 학습 모델이라고 주장하지 않음

## 8. 실험 산출물
- 추론 코드: run_inference.py
- 추론 가중치: checkpoints/MossFormerGAN_SE_16K/
- 모델별 Validation 결과: docs/experiments/*_validation.csv
- 팀 공통 Baseline 코드는 수정하지 않음

## 9. 한계와 후속 계획
- 현재 결과는 Validation 164개 기준이며 Hidden Test 점수는 알 수 없음
- 캐시 격리 테스트는 수행했지만 완전 오프라인 환경의 추가 확인이 필요
- 첫 Hidden Test 평가 후 성능을 분석하여 개선 방향 결정

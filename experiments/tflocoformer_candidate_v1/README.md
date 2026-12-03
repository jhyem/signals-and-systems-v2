# TF-Locoformer 제출 후보

## 모델
- TF-Locoformer (DNS-Interspeech2020, 16kHz)
- 공개 사전학습 가중치 사용
- 추가 학습 및 파인튜닝 없음
- 고정 출력 진폭 보정: 1.48배

## Validation 164개 결과
- 평균 PESQ-WB: 약 3.2972
- 평균 SNR: 약 20.1883 dB
- Hidden Test 점수: 미확인

## 실행 방법
1. 필요한 패키지 설치

    pip install -r requirements.txt

2. input 폴더에 16kHz Mono WAV 입력

3. 실행

    python run_inference.py

4. output 폴더에서 동일한 파일명의 WAV 확인

## 입력 및 출력
- 입력: 16kHz, Mono, 3초, 48000 samples
- 출력: 동일한 이름, 16kHz, Mono, PCM16

## 모델 출처
https://github.com/merlresearch/tf-locoformer

원본 TF-Locoformer 구현 및 사전학습 가중치를
사용하였으며 직접 학습한 모델이 아닙니다.

공식 모델 구현은 MERL의 Apache-2.0 라이선스를
따르며 배포 전에 원본 라이선스 고지 포함 여부를
확인해야 합니다.

## 참고
본 패키지는 기존 팀 MossFormerGAN 제출 코드를
덮어쓰지 않는 별도의 TF-Locoformer 후보입니다.

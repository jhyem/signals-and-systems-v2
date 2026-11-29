# 사전학습 딥러닝 모델 비교를 통한 음성 잡음 제거 성능 평가



## 1. 실험 기본 정보



- **실험자:** 이신범

- **실험 ID:** SS2-MODEL-SELECT-01

- **실험 날짜:** 2026년 11월 29일

- **실험 이름:** 사전학습 음성 향상 모델 비교 및 최적 후보 선정

- **기반 모델:** Shared Baseline MaskCNN

- **Baseline 체크포인트:** `results/baseline/best_model.pt` (팀 템플릿 기준)

- **최종 선정 모델:** MossFormerGAN_SE_16K



이번 실험은 공개된 사전학습 딥러닝 모델을 과제 데이터에 적용하고 성능을 비교하여 최종 제출 후보를 선정하는 것을 목적으로 한다. 새로운 모델을 직접 학습하거나 파인튜닝하지 않았으며, 모델별 추론·평가·선정과 제출 코드의 재현성 검증을 수행하였다.



## 2. 실험 목적 및 가설



### 2.1 실험 목적



팀 공통 Baseline인 MaskCNN보다 높은 음성 잡음 제거 성능을 확보하기 위해 공개된 사전학습 음성 향상 모델을 비교하였다.



주요 성능 지표는 PESQ-WB, 보조 지표는 SNR로 설정하였다. 동일한 Validation 데이터에서 여러 모델을 평가하여 높은 성능을 나타내는 모델을 선정하고, 재현 가능한 형태로 제출하는 것을 목표로 하였다.



### 2.2 실험 가설



음성 향상 작업을 위해 사전학습된 딥러닝 모델을 적용하면 공통 Baseline보다 높은 음성 품질을 얻을 수 있을 것으로 예상하였다.



또한 모델마다 구조와 처리 방식이 다르므로 동일한 데이터에서도 잡음 제거 성능과 음성 보존 능력에 차이가 발생할 것이라고 가정하였다.



## 3. 변경 사항 및 실험 방법



### 3.1 Baseline 대비 변경 사항



| 항목 | 팀 Baseline | 본 실험 |

|---|---|---|

| 모델 구조 | MaskCNN | 사전학습 모델 3종 비교 |

| 입력 특징 | Log-magnitude STFT | 각 모델의 공개 구현 사용 |

| Loss Function | Log-magnitude L1 | 추가 학습 없음 |

| FFT / Hop | 512 / 128 | 사전학습 모델의 내부 설정 사용 |

| Optimizer | Adam | 직접 설정하지 않음 |

| Learning Rate | 0.001 | 해당 없음 |

| Batch Size | 16 | 해당 없음 |

| 기타 | 팀 공통 학습 모델 | 모델 교체 및 추론 성능 비교 |



기존 Baseline의 구조와 학습 코드는 수정하지 않았다. 이번 실험에서 변경한 핵심 요소는 **추론에 사용하는 음성 향상 모델**이다.



### 3.2 비교 모델



- **FRCRN_SE_16K:** 16kHz 입력을 직접 처리하는 사전학습 모델

- **MossFormer2_SE_48K:** 48kHz 입력을 사용하는 사전학습 모델

- **MossFormerGAN_SE_16K:** 16kHz 입력을 처리하는 사전학습 모델



MossFormer2는 과제의 16kHz 입력을 48kHz로 변환한 후 추론하고, 결과를 다시 16kHz로 변환하였다.



### 3.3 평가 방법



각 모델에 동일한 Validation noisy 파일 164개를 입력하였다. 모델의 출력 음성과 대응하는 Clean 음성을 비교하여 파일별 PESQ-WB와 SNR을 계산하고, 전체 평균을 산출하였다.



Clean 음성은 성능 평가에만 사용했으며 추론 입력에는 사용하지 않았다.



## 4. 실험 환경



| 항목 | 설정 |

|---|---|

| 실행 환경 | Google Colab |

| GPU | NVIDIA Tesla T4 |

| 프레임워크 | PyTorch |

| ClearVoice | 0.1.2 |

| NumPy | 1.26.4 |

| SciPy | 1.16.3 |

| SoundFile | 0.12.1 |

| PESQ | 0.0.4 |

| 학습 데이터 | 공통 Train 1,296쌍 제공, 추가 학습에는 사용하지 않음 |

| 검증 데이터 | Clean/Noisy 164쌍 |

| 입력 형식 | 16kHz, 모노, 3초(48,000샘플) |

| Random Seed | 별도 설정하지 않음 |



Python과 PyTorch의 정확한 실행 버전은 최종 환경 기록과 대조하여 확인할 예정이다.



### 환경 구성 중 발생한 문제



ClearVoice 설치 과정에서 NumPy 버전 호환성으로 인한 임포트 문제가 발생하였다.



Colab 런타임을 재시작하고 NumPy 1.26.4 환경에서 다시 실행하여 문제를 해결하였다. 이후 제출용 `requirements.txt`에 해당 버전과 ClearVoice 버전을 명시하였다.



이 문제는 실행 환경에서 발생한 오류이며, 모델의 잡음 제거 성능에 관한 실패는 아니다.



## 5. 학습 설정



이번 실험에서는 **외부 사전학습 가중치를 그대로 사용했으며 추가 학습 및 파인튜닝을 수행하지 않았다.**



따라서 직접 설정한 Epoch, Early Stopping, Scheduler, Optimizer, Learning Rate, Batch Size는 없다.



학습 설정을 변경하는 대신 모델별 추론 결과를 동일한 검증 데이터에서 비교하였다.



## 6. 실험 결과



### 6.1 Validation 성능 비교



| 모델 | 평균 PESQ-WB | 평균 SNR(dB) |

|---|---:|---:|

| Noisy 원본 | 1.3947 | 9.6341 |

| 팀 공통 Baseline | 1.7537 | 13.6130 |

| FRCRN | 2.7093 | 16.9431 |

| MossFormer2 | 2.6889 | 16.6609 |

| **MossFormerGAN** | **3.1351** | **18.9387** |



모델별 PESQ-WB와 SNR은 Validation 164개 전체를 평가하여 산출하였다.



팀 Baseline의 수치는 팀 실험 가이드를 기준으로 하였으며, 본 실험에서 Baseline을 재학습하거나 다시 평가하지는 않았다.



### 6.2 Baseline 대비 개선



최종 선정된 MossFormerGAN은 다음과 같은 결과를 기록하였다.



- **PESQ-WB:** 1.7537 → 3.1351 (**+1.3814**)

- **SNR:** 13.6130dB → 18.9387dB (**+5.3257dB**)



이는 Baseline을 추가 학습하여 개선한 결과가 아니라, 사전학습 모델로 교체했을 때 나타난 성능 차이이다.



## 7. 결과 분석



### 7.1 성능 변화 및 가설 검증



세 사전학습 모델 모두 공통 Baseline보다 높은 평균 PESQ-WB를 기록하였다.



따라서 사전학습 모델의 활용이 음성 향상 성능 개선에 도움이 될 수 있다는 가설은 이번 검증 데이터에서 지지되었다.



그러나 모델 간 성능 차이가 존재했으며, MossFormerGAN이 PESQ-WB와 SNR 모두 가장 좋은 결과를 보였다.



### 7.2 미채택 실험 A: FRCRN



FRCRN은 평균 PESQ-WB 2.7093, SNR 16.9431dB를 기록하였다.



Baseline보다 높은 성능을 보였지만 MossFormerGAN과 비교하면 PESQ가 약 0.4258 낮았다.



두 모델의 파일별 성능을 비교한 결과, Validation 164개 중 MossFormerGAN이 152개, FRCRN이 12개에서 더 높은 PESQ를 기록하였다.



따라서 FRCRN은 정상적으로 작동했으나 최종 목표인 평균 PESQ 최대화 측면에서 상대적으로 불리하여 채택하지 않았다.



### 7.3 미채택 실험 B: MossFormer2



MossFormer2는 첫 번째 검증 파일에서 PESQ-WB 3.6431을 기록하여 활용 가능성을 확인하였다.



그러나 Validation 전체 164개를 평가한 결과 평균 PESQ-WB는 2.6889, SNR은 16.6609dB로 나타났다.



MossFormerGAN보다 평균 PESQ가 약 0.4462 낮아 최종 채택하지 않았다.



이 모델은 48kHz 입력을 사용하기 때문에 16kHz 과제 데이터에 적용하기 위한 리샘플링이 필요하였다. 다만 리샘플링이 성능 차이의 직접적인 원인인지는 별도로 검증하지 않았다.



이번 결과를 통해 **단일 파일의 성능이 좋더라도 전체 Validation 평균을 확인해야 한다는 점**을 알 수 있었다.



### 7.4 모델 결합 가능성 검토



MossFormerGAN과 FRCRN을 비교했을 때 일부 파일에서는 FRCRN의 점수가 높았다.



각 파일에서 Clean 정답을 알고 더 높은 점수를 얻은 모델만 선택한다고 가정하면 평균 PESQ는 3.1533이었다.



이는 MossFormerGAN 단독 평균 3.1351보다 약 0.0182 높은 값이다.



하지만 실제 Hidden Test에서는 Clean 정답을 알 수 없기 때문에 이러한 선택 방법을 그대로 사용할 수 없다.



또한 이 결과는 두 모델 중 하나를 선택하는 가상 실험의 참고값이며, 실제 파형 결합 알고리즘의 성능 상한을 의미하지 않는다. 파형 결합 실험은 수행하지 않았다.



따라서 첫 제출 단계에서는 두 모델을 결합하지 않고 MossFormerGAN 단독 모델을 선정하였다.



### 7.5 음성 품질 분석과 한계



PESQ-WB와 SNR의 개선을 통해 객관적 평가 지표에서 음성 향상 효과가 확인되었다.



다만 잡음 종류별 특성, 음성 왜곡 및 실제 청감 품질을 충분히 분석하지 않았으므로 모든 상황에서 음질이 개선된다고 단정할 수는 없다.



또한 사용한 공개 가중치의 원본 학습 데이터와 과제 데이터 간 중복 여부를 독립적으로 확인하지 못하였다.



이번 실험은 Validation 데이터 기준의 성능 비교이며, Hidden Test 결과는 아직 확인되지 않았다.



## 8. 실험 산출물



### 8.1 코드 및 결과 파일



- **추론 코드:** `run_inference.py`

- **최종 모델 가중치:** `checkpoints/MossFormerGAN_SE_16K/last_best_checkpoint.pt`

- **환경 설정:** `requirements.txt`

- **평가 CSV:** `docs/experiments/mossformergan_validation.csv`

- **비교 실험 CSV:** `docs/experiments/frcrn_validation.csv`

- **비교 실험 CSV:** `docs/experiments/mossformer2_validation.csv`



### 8.2 실행 방법



저장소 루트에서 `pip install -r requirements.txt`로 의존성을 설치한 뒤 `python run_inference.py`를 실행한다.



`input/` 폴더의 WAV 파일을 처리하여 `output/` 폴더에 동일한 파일명으로 저장한다.



### 8.3 재현성 검증



별도의 제출용 추론 코드에서 Validation 파일 1개를 처리한 결과 PESQ-WB **4.157716**이 나왔으며, 기존 Colab 실험 결과와 일치하였다.



입력·출력 파일의 샘플링 주파수 16kHz, 모노 채널, 48,000샘플 유지 여부를 확인하였다.



Hugging Face 캐시를 격리한 상태에서도 정상 실행되었으나, 네트워크 자체를 완전히 차단한 독립 환경에서의 검증은 아직 수행하지 않았다.



### 8.4 외부 모델 출처



- ClearerVoice-Studio: https://github.com/modelscope/ClearerVoice-Studio

- MossFormerGAN 사전학습 가중치: https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K



본 실험에서는 공개된 모델과 가중치를 사용하였으며, 이를 직접 학습한 모델이라고 주장하지 않는다.



## 9. 최종 결론



- **최종 채택:** MossFormerGAN_SE_16K

- **Validation 평균 PESQ-WB:** 3.1351

- **Validation 평균 SNR:** 18.9387dB

- **미채택 모델:** FRCRN, MossFormer2

- **선정 근거:** 세 모델 중 가장 높은 평균 PESQ-WB와 SNR 및 독립 실행 코드의 재현성 확인



이번 실험을 통해 공개 사전학습 딥러닝 모델의 성능을 비교하고, 최종 제출 후보를 선정하였다.



다만 이번 단계는 **기존 사전학습 모델의 비교와 선정**에 해당하며, 직접 설계한 알고리즘이나 추가 학습을 통한 성능 개선은 아직 수행하지 않았다.



향후 Hidden Test 및 팀원들의 실험 결과를 확인한 뒤, 창의성 평가 요소를 고려한 별도의 개선 실험을 진행할 계획이다. 해당 실험은 실제 구현 및 평가가 완료된 후 독립적으로 기록할 예정이다.


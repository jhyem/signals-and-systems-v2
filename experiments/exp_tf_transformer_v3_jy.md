모델 / 실험 단계,세부 설정 및 학습 흐름,평균 PESQ-WB,평균 SNR (dB),비고
공유 Baseline (MaskCNN),공통 베이스라인 모델,1.7537,13.6130,기준점
초기 ContextAwareMaskNet,"min_mask=0.15, blend_alpha=0.8",1.4882,10.4960,초기 시도
DCCRN 1차,15 에포크,1.8695,-5.8846,DCCRN 시작
DCCRN_v2,22 에포크,1.8836,-5.8729,에포크 확장
DCCRN_v3,+10 에포크 미세조정,1.9055,-5.8664,미세조정
DCCRN_v4,+12 에포크 미세조정,1.9186,-5.8615,DCCRN 계열 최고 PESQ
DCCRN_v5,+10 에포크 미세조정,1.9180,-5.8600,DCCRN 마무리 비교
TFTransformerNet,"18 에포크, 0.2*SI-SDR + 0.8*STFT Mag",2.0100,15.1980,2.0 돌파
TFTransformerNet_v2,"tf_transformer_jy.pt 기반 +12 에포크, 0.15*SI-SDR + 0.85*Multi-STFT Mag",2.0814,15.4471,Multi-STFT 적용
TFTransformerNet_v3,"tf_transformer_jy_v2.pt 기반 +6 에포크, lr=8e-5, 0.1*SI-SDR + 0.9*Multi-STFT Mag",2.0966,15.5123,전체 최고 기록

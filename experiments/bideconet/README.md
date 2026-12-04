# Bi-DecoNet Speech Enhancement

## 1. Overview

This project implements a Bi-DecoNet-inspired deep learning model for speech enhancement in the 2026 Signals and Systems speech denoising challenge.

The submitted model uses the checkpoint selected at Epoch 14. No additional training was performed after selecting this checkpoint.

This is a paper-inspired implementation, not an exact reproduction of the original paper.

## 2. Model Architecture

- Encoder
- Dilated DenseNet
- Time-Frequency Attention (TFAT) blocks
- Masking Decoder
- Mapping Decoder
- Adaptive Feature Fusion (AFF)

### Main Configuration

| Item | Value |
|---|---:|
| Sample rate | 16,000 Hz |
| Input duration | 3 seconds |
| Input samples | 48,000 |
| FFT size | 400 |
| Hop length | 100 |
| Frequency bins | 201 |
| Time frames | 481 |
| TFAT blocks | 4 |
| DenseNet dilation rates | 1, 2, 4, 8 |
| Number of parameters | 2,965,094 |

### Implementation Notes

The implementation differs from the original paper:
- Input duration is 3 seconds instead of 2 seconds.
- The model has approximately 2.97M parameters.
- Training uses waveform L1 loss and spectral L1 loss.
- GAN-based training was not used.
- TFAT and AFF use project-specific implementations.

## 3. Repository Structure

```text
bideconet/
├── checkpoints/
│   └── bideconet_best.pt
├── configs/
│   └── bideconet.json
├── results/
│   ├── evaluation.csv
│   ├── summary.json
│   └── training_history.csv
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── dataset.py
│   ├── train.py
│   └── evaluate.py
├── README.md
└── requirements.txt
```

## 4. Environment Setup

Python 3.10 or later is recommended.

```bash
pip install -r requirements.txt
```

The dataset is not included in this repository.

## 5. Dataset Format

The evaluation script expects the following validation dataset structure:

```text
validation/
├── clean/
│   ├── sample001.wav
│   └── ...
└── noisy/
    ├── sample001_noisy.wav
    └── ...
```

Audio requirements:
- WAV format
- 16 kHz sampling rate
- Mono audio
- Matching clean/noisy filenames
- Matching waveform lengths

## 6. Submitted Checkpoint

| Item | Value |
|---|---|
| Checkpoint | `checkpoints/bideconet_best.pt` |
| Selected epoch | 14 |
| Best validation loss | 0.0225785 |
| Checkpoint size | Approximately 34.36 MB |

## 7. Evaluation

Run the following command from this directory:

```bash
python -m src.evaluate \
  --data-dir /path/to/dataset/validation \
  --checkpoint checkpoints/bideconet_best.pt \
  --output-dir results/reproduced
```

The evaluation script generates `evaluation.csv` and `summary.json`.
The reported validation results use 164 clean/noisy audio pairs.

## 8. Validation Results

| Metric | Noisy Input | Enhanced Output | Improvement |
|---|---:|---:|---:|
| PESQ-WB | 1.3947 | 2.6877 | +1.2930 |
| SNR (dB) | 9.6341 | 16.9674 | +7.3332 |

These results were obtained using the Epoch 14 checkpoint on the validation set.

## 9. Training Code

The training implementation is included in `src/train.py` for transparency.
The submitted result uses the selected Epoch 14 checkpoint. No additional training was performed for this submission.

## 10. Notes

- The dataset is excluded from this repository.
- The submitted checkpoint is included in `checkpoints/`.
- Evaluation results are included in `results/`.
- This model is Bi-DecoNet-inspired, not an exact reproduction of the original paper.

# Bi-DecoNet Speech Enhancement

## 1. Overview

This project implements a Bi-DecoNet-inspired speech enhancement model for the speech denoising challenge.

The implementation is inspired by the paper:

Guan et al., "Bi-DecoNet: Compact Dual-Decoder Network for Robust Speech Enhancement Under Industrial Noise," Electronics Letters, 2026.

This is a paper-inspired implementation, not an exact reproduction of the original architecture or experimental setup.

## 2. Model Configuration

- Sample rate: 16 kHz
- Audio duration: 3 seconds
- Input length: 48,000 samples
- STFT: n_fft=400, hop_length=100
- Frequency bins: 201
- Time frames: 481
- TFAT blocks: 4
- Total parameters: approximately 2.97 million

The model consists of an encoder, Dilated DenseNet, TFAT blocks, dual-decoder-based masking/mapping components, and AFF.

## 3. Training

- Training dataset: 1,296 paired audio samples
- Validation dataset: 164 paired audio samples
- Optimizer: Adam
- Learning rate: 0.0005
- Training completed: 40 epochs
- Best validation checkpoint: Epoch 39

The training objective combines waveform L1 loss and log-magnitude spectral L1 loss.

The implementation does not include GAN discriminator training.

## 4. Selected Checkpoint

The selected model is `checkpoints/bideconet_best.pt`.

- Best checkpoint epoch: 39
- Best validation loss: 0.0204347

`checkpoints/bideconet_last.pt` contains the final Epoch 40 checkpoint and can be used to resume training.

## 5. Evaluation Results

Evaluation was performed on 164 validation samples.

| Metric | Noisy Input | Enhanced Output |
|---|---:|---:|
| SNR (dB) | 9.6341 | 17.7727 |
| PESQ | 1.3947 | 2.8706 |

| Improvement | Value |
|---|---:|
| SNR improvement | +8.1386 dB |
| PESQ improvement | +1.4760 |

The selected results correspond to the Epoch 39 best checkpoint.

## 6. Project Structure

```text
bideconet/
├── README.md
├── requirements.txt
├── checkpoints/
│   ├── bideconet_best.pt
│   ├── bideconet_last.pt
│   └── bideconet_history.csv
├── configs/
│   └── bideconet.json
├── results/
│   ├── evaluation.csv
│   ├── summary.json
│   ├── training_history.csv
│   ├── epoch14/
│   ├── epoch40_best/
│   └── epoch40_last/
└── src/
    ├── __init__.py
    ├── dataset.py
    ├── evaluate.py
    ├── model.py
    └── train.py
```

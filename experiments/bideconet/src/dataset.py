
import os

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


def read_audio(path):
    waveform, sample_rate = sf.read(
        path,
        dtype="float32"
    )

    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)

    return waveform, sample_rate


class PairedAudioDataset(Dataset):

    def __init__(
        self,
        clean_dir,
        noisy_dir,
        sample_rate=16000
    ):
        self.clean_dir = clean_dir
        self.noisy_dir = noisy_dir
        self.sample_rate = sample_rate

        noisy_files = sorted(
            f for f in os.listdir(noisy_dir)
            if f.lower().endswith(".wav")
        )

        self.pairs = []

        for noisy_file in noisy_files:
            clean_file = noisy_file.replace(
                "_noisy.wav",
                ".wav"
            )

            clean_path = os.path.join(
                clean_dir,
                clean_file
            )

            noisy_path = os.path.join(
                noisy_dir,
                noisy_file
            )

            if os.path.isfile(clean_path):
                self.pairs.append(
                    (clean_path, noisy_path)
                )

        print(
            f"Dataset pairs: {len(self.pairs)}"
        )

        if not self.pairs:
            raise RuntimeError(
                "No paired audio files found."
            )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        clean_path, noisy_path = self.pairs[index]

        clean, sr_clean = read_audio(clean_path)
        noisy, sr_noisy = read_audio(noisy_path)

        if (
            sr_clean != self.sample_rate
            or sr_noisy != self.sample_rate
        ):
            raise ValueError(
                f"Sample rate mismatch: {clean_path}"
            )

        if clean.shape != noisy.shape:
            raise ValueError(
                f"Audio length mismatch: {clean_path}"
            )

        return (
            torch.from_numpy(noisy.copy()),
            torch.from_numpy(clean.copy())
        )

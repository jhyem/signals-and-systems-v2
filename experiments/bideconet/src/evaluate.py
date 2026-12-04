
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pesq import pesq

from src.model import BiDecoNet


def calculate_snr(clean, estimate):
    clean = np.asarray(clean, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)

    noise = clean - estimate

    signal_power = np.sum(clean ** 2)
    noise_power = np.sum(noise ** 2)

    if noise_power <= 1e-12:
        return float("inf")

    if signal_power <= 1e-12:
        return float("-inf")

    return float(
        10.0 * np.log10(signal_power / noise_power)
    )


def calculate_pesq(clean, estimate):
    return float(
        pesq(16000, clean, estimate, "wb")
    )


def find_pairs(clean_dir, noisy_dir):
    clean_files = {
        f.name for f in clean_dir.glob("*.wav")
    }

    noisy_files = sorted(noisy_dir.glob("*.wav"))

    pairs = []

    for noisy_path in noisy_files:
        stem = noisy_path.stem

        if stem.endswith("_noisy"):
            stem = stem[:-6]

        clean_name = stem + ".wav"

        if clean_name in clean_files:
            pairs.append(
                (clean_dir / clean_name, noisy_path)
            )

    if not pairs:
        raise RuntimeError("No paired WAV files found.")

    return pairs


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    device = torch.device("cpu")

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    model = BiDecoNet(
        n_fft=checkpoint.get("n_fft", 400),
        hop_length=checkpoint.get("hop_length", 100),
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    data_dir = Path(args.data_dir)
    clean_dir = data_dir / "clean"
    noisy_dir = data_dir / "noisy"

    pairs = find_pairs(clean_dir, noisy_dir)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "evaluation.csv"
    summary_path = output_dir / "summary.json"

    results = []

    print("Device:", device)
    print("Checkpoint Epoch:", checkpoint["epoch"])
    print("Validation Pairs:", len(pairs))

    for index, (clean_path, noisy_path) in enumerate(pairs, 1):
        clean, clean_sr = sf.read(
            clean_path, dtype="float32"
        )

        noisy, noisy_sr = sf.read(
            noisy_path, dtype="float32"
        )

        if clean.ndim == 2:
            clean = clean.mean(axis=1)

        if noisy.ndim == 2:
            noisy = noisy.mean(axis=1)

        if clean_sr != 16000 or noisy_sr != 16000:
            raise ValueError(
                f"Sample rate mismatch: {clean_path.name}"
            )

        if len(clean) != len(noisy):
            raise ValueError(
                f"Length mismatch: {clean_path.name}"
            )

        noisy_tensor = torch.from_numpy(
            noisy.copy()
        ).unsqueeze(0).to(device)

        with torch.inference_mode():
            enhanced_tensor = model(noisy_tensor)

        enhanced = (
            enhanced_tensor.squeeze(0)
            .cpu()
            .numpy()
        )

        if len(enhanced) != len(clean):
            raise RuntimeError(
                f"Output length mismatch: {clean_path.name}"
            )

        noisy_snr = calculate_snr(clean, noisy)
        enhanced_snr = calculate_snr(clean, enhanced)

        try:
            noisy_pesq = calculate_pesq(clean, noisy)
        except Exception as e:
            print(f"Noisy PESQ failed: {noisy_path.name}: {e}")
            noisy_pesq = None

        try:
            enhanced_pesq = calculate_pesq(clean, enhanced)
        except Exception as e:
            print(f"Enhanced PESQ failed: {noisy_path.name}: {e}")
            enhanced_pesq = None

        results.append({
            "filename": clean_path.name,
            "noisy_snr": noisy_snr,
            "enhanced_snr": enhanced_snr,
            "noisy_pesq": noisy_pesq,
            "enhanced_pesq": enhanced_pesq,
        })

        print(
            f"[{index}/{len(pairs)}] {clean_path.name} | "
            f"SNR: {noisy_snr:.3f} -> {enhanced_snr:.3f} | "
            f"PESQ: {noisy_pesq} -> {enhanced_pesq}"
        )

    fields = [
        "filename",
        "noisy_snr",
        "enhanced_snr",
        "noisy_pesq",
        "enhanced_pesq",
    ]

    with open(
        csv_path, "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    def average(key):
        values = [
            row[key]
            for row in results
            if row[key] is not None
            and np.isfinite(row[key])
        ]

        return (
            float(np.mean(values))
            if values else None
        )

    summary = {
        "checkpoint": str(args.checkpoint),
        "epoch": checkpoint["epoch"],
        "split": "validation",
        "sample_count": len(results),
        "mean_noisy_snr": average("noisy_snr"),
        "mean_enhanced_snr": average("enhanced_snr"),
        "mean_noisy_pesq": average("noisy_pesq"),
        "mean_enhanced_pesq": average("enhanced_pesq"),
    }

    summary["snr_improvement"] = (
        summary["mean_enhanced_snr"]
        - summary["mean_noisy_snr"]
        if summary["mean_enhanced_snr"] is not None
        and summary["mean_noisy_snr"] is not None
        else None
    )

    summary["pesq_improvement"] = (
        summary["mean_enhanced_pesq"]
        - summary["mean_noisy_pesq"]
        if summary["mean_enhanced_pesq"] is not None
        and summary["mean_noisy_pesq"] is not None
        else None
    )

    with open(
        summary_path, "w", encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=4,
        )

    print("\n===== Bi-DecoNet Evaluation Summary =====")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nSaved:")
    print(csv_path)
    print(summary_path)


if __name__ == "__main__":
    main()

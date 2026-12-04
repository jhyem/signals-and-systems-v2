
import argparse
import csv
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import PairedAudioDataset
from src.model import BiDecoNet


def spectral_loss(enhanced, clean, n_fft=400, hop=100):
    window = torch.hann_window(n_fft, device=enhanced.device)

    enhanced_stft = torch.stft(
        enhanced, n_fft=n_fft, hop_length=hop,
        window=window, return_complex=True
    )
    clean_stft = torch.stft(
        clean, n_fft=n_fft, hop_length=hop,
        window=window, return_complex=True
    )

    enhanced_mag = torch.log1p(enhanced_stft.abs())
    clean_mag = torch.log1p(clean_stft.abs())

    return torch.mean(torch.abs(enhanced_mag - clean_mag))


def calculate_loss(enhanced, clean, n_fft=400, hop=100):
    waveform_loss = nn.functional.l1_loss(enhanced, clean)
    spec_loss = spectral_loss(enhanced, clean, n_fft, hop)
    total_loss = 0.3 * waveform_loss + 0.7 * spec_loss

    return total_loss, waveform_loss, spec_loss


def run_epoch(model, loader, optimizer, device, training=True):
    model.train() if training else model.eval()

    total_losses = []
    waveform_losses = []
    spectral_losses = []

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for noisy, clean in loader:
            noisy = noisy.to(device)
            clean = clean.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            enhanced = model(noisy)

            total_loss, waveform_loss, spec_loss = calculate_loss(
                enhanced, clean
            )

            if training:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=5.0
                )
                optimizer.step()

            total_losses.append(total_loss.item())
            waveform_losses.append(waveform_loss.item())
            spectral_losses.append(spec_loss.item())

    return (
        sum(total_losses) / len(total_losses),
        sum(waveform_losses) / len(waveform_losses),
        sum(spectral_losses) / len(spectral_losses)
    )


def save_checkpoint(path, state):
    """로컬 파일에 임시 저장 후 원자적으로 교체."""
    temp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp_path)
    temp_path.replace(path)


def sync_to_drive(local_path, drive_path):
    """Drive 동기화 실패 시에도 로컬 파일은 보존."""
    try:
        drive_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = drive_path.with_suffix(drive_path.suffix + ".tmp")
        shutil.copy2(local_path, temp_path)
        temp_path.replace(drive_path)
        print("  -> Drive 동기화 완료:", drive_path.name)
        return True
    except Exception as error:
        print("  -> Drive 동기화 실패:", error)
        print("  -> 로컬 파일은 보존됨:", local_path)
        return False


def main(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    data_root = Path(args.data_dir)

    train_dataset = PairedAudioDataset(
        clean_dir=str(data_root / "train" / "clean"),
        noisy_dir=str(data_root / "train" / "noisy"),
        sample_rate=16000
    )

    val_dataset = PairedAudioDataset(
        clean_dir=str(data_root / "validation" / "clean"),
        noisy_dir=str(data_root / "validation" / "noisy"),
        sample_rate=16000
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    model = BiDecoNet(n_fft=400, hop_length=100).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5
    )

    local_dir = Path(args.local_output_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    drive_dir = Path(args.output_dir)
    drive_dir.mkdir(parents=True, exist_ok=True)

    best_path = local_dir / "bideconet_best.pt"
    last_path = local_dir / "bideconet_last.pt"
    history_path = local_dir / "bideconet_history.csv"

    drive_best_path = drive_dir / "bideconet_best.pt"
    drive_last_path = drive_dir / "bideconet_last.pt"
    drive_history_path = drive_dir / "bideconet_history.csv"

    start_epoch = 1
    best_val_loss = float("inf")
    patience_count = 0

    # Checkpoint 복구
    if args.resume:
        resume_path = Path(args.resume)

        print("\n===== Checkpoint 복구 =====")
        checkpoint = torch.load(
            resume_path,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]

        patience_count = checkpoint.get("patience_count", 0)

        print("복구 파일:", resume_path)
        print("저장 Epoch:", checkpoint["epoch"])
        print("Best Validation Loss:", best_val_loss)
        print("시작 Epoch:", start_epoch)
        print("Learning Rate:", optimizer.param_groups[0]["lr"])

        # 기존 Best 모델을 로컬에도 보존
        if not best_path.exists():
            save_checkpoint(best_path, checkpoint)

    # 기존 1~10 Epoch 로그 복원
    initial_history = [
        [1, 0.030565, 0.013908, 0.037704, 0.030464, 0.014200, 0.037434, 0.0005],
        [2, 0.023577, 0.010772, 0.029064, 0.028731, 0.013150, 0.035409, 0.0005],
        [3, 0.022481, 0.010436, 0.027643, 0.026387, 0.012948, 0.032147, 0.0005],
        [4, 0.020719, 0.009730, 0.025429, 0.025246, 0.012109, 0.030876, 0.0005],
        [5, 0.020699, 0.009745, 0.025393, 0.025066, 0.011908, 0.030705, 0.0005],
        [6, 0.019797, 0.009433, 0.024239, 0.024554, 0.012001, 0.029934, 0.0005],
        [7, 0.018985, 0.009208, 0.023175, 0.024131, 0.011803, 0.029414, 0.0005],
        [8, 0.018502, 0.008956, 0.022593, 0.023548, 0.011635, 0.028654, 0.0005],
        [9, 0.018612, 0.008992, 0.022734, 0.025039, 0.011731, 0.030743, 0.0005],
        [10, 0.018237, 0.008889, 0.022243, 0.022931, 0.011197, 0.027959, 0.0005],
    ]

    columns = [
        "epoch",
        "train_loss",
        "train_waveform_loss",
        "train_spectral_loss",
        "val_loss",
        "val_waveform_loss",
        "val_spectral_loss",
        "learning_rate"
    ]

    if not history_path.exists():
        with open(history_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(initial_history)
            f.flush()

        print("기존 1~10 Epoch 기록 복원 완료")

    print("\n===== 학습 시작 =====")

    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, optimizer, device, training=True
        )

        val_metrics = run_epoch(
            model, val_loader, optimizer, device, training=False
        )

        scheduler.step(val_metrics[0])
        current_lr = optimizer.param_groups[0]["lr"]

        improved = val_metrics[0] < best_val_loss

        if improved:
            best_val_loss = val_metrics[0]
            patience_count = 0
        else:
            patience_count += 1

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"Train: {train_metrics[0]:.6f} "
            f"(Wave: {train_metrics[1]:.6f}, "
            f"Spec: {train_metrics[2]:.6f}) | "
            f"Val: {val_metrics[0]:.6f} "
            f"(Wave: {val_metrics[1]:.6f}, "
            f"Spec: {val_metrics[2]:.6f}) | "
            f"LR: {current_lr:.7f}"
        )

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "patience_count": patience_count,
            "n_fft": 400,
            "hop_length": 100
        }

        # 매 Epoch 마지막 상태 저장
        save_checkpoint(last_path, state)
        sync_to_drive(last_path, drive_last_path)

        # Best 모델 갱신 시 저장
        if improved:
            save_checkpoint(best_path, state)
            sync_to_drive(best_path, drive_best_path)
            print("  -> Best model saved:", best_path)
        else:
            print(
                f"  -> Validation 개선 없음 "
                f"({patience_count}/{args.early_stopping_patience})"
            )

        # CSV 누적 저장
        with open(history_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                *train_metrics,
                *val_metrics,
                current_lr
            ])
            f.flush()

        sync_to_drive(history_path, drive_history_path)

        # Early Stopping
        if patience_count >= args.early_stopping_patience:
            print("\nEarly Stopping 실행")
            break

    print("\nTraining completed.")
    print("Best validation loss:", best_val_loss)
    print("Local Best:", best_path)
    print("Local Last:", last_path)
    print("Local History:", history_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--local_output_dir", type=str,
                        default="/content/bideconet_run")
    parser.add_argument("--resume", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--early_stopping_patience", type=int, default=10)

    args = parser.parse_args()
    main(args)

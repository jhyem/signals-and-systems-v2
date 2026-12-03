
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

def load_model(repo_dir, weights_path, config_path, device):
    sys.path.insert(0, str(repo_dir))
    from standalone.tflocoformer_separator import TFLocoformerSeparator

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model = TFLocoformerSeparator(**config["separator_conf"])

    checkpoint = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True
    )

    state = {
        k.removeprefix("separator."): v
        for k, v in checkpoint.items()
    }

    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def enhance(noisy, model, device, window, gain):
    if noisy.ndim != 1:
        raise ValueError("모노 음성만 지원합니다.")

    if len(noisy) != 48000:
        raise ValueError("3초(48000샘플) 음성이 필요합니다.")

    input_std = float(np.std(noisy))

    if input_std <= 1e-8:
        return noisy.copy()

    x = torch.from_numpy(noisy).to(device)
    x = (x / input_std).unsqueeze(0)

    with torch.inference_mode():
        spectrum = torch.stft(
            x,
            n_fft=256,
            hop_length=128,
            win_length=256,
            window=window,
            center=True,
            return_complex=True
        )

        estimate = model(spectrum.transpose(1, 2))

        enhanced = torch.istft(
            estimate[:, 0].transpose(1, 2),
            n_fft=256,
            hop_length=128,
            win_length=256,
            window=window,
            center=True,
            length=len(noisy)
        )

        enhanced = enhanced * input_std * gain

    output = enhanced.squeeze(0).cpu().numpy()

    if not np.all(np.isfinite(output)):
        raise RuntimeError("추론 결과에 NaN 또는 Inf 발생")

    return np.clip(output, -1.0, 1.0)


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--input_dir", required=True)
    p.add_argument("--output_dir", required=True)

    p.add_argument(
        "--repo_dir",
        default="/content/tf-locoformer"
    )
    p.add_argument(
        "--weights",
        default=(
            "/content/drive/MyDrive/SS_Challenge2/"
            "pretrained/TF-Locoformer_DNS_16K/"
            "valid.loss.ave_5best.pth"
        )
    )
    p.add_argument(
        "--config",
        default=(
            "/content/tf-locoformer/egs2/dns_ins20/"
            "enh1/exp/enh_train_enh_tflocoformer_raw/"
            "config.yaml"
        )
    )
    p.add_argument("--gain", type=float, default=1.48)
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )

    args = p.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("*.wav"))

    if not files:
        raise RuntimeError("입력 WAV 파일이 없습니다.")

    model = load_model(
        Path(args.repo_dir),
        Path(args.weights),
        Path(args.config),
        args.device
    )

    window = torch.hann_window(
        256, device=args.device
    )

    print("사용 장치:", args.device)
    print("진폭 보정:", args.gain)
    print("입력 파일:", len(files))

    for i, path in enumerate(files, start=1):
        audio, sr = sf.read(path, dtype="float32")

        if sr != 16000:
            raise ValueError(
                f"{path.name}: 16kHz가 아닙니다."
            )

        output = enhance(
            audio, model, args.device,
            window, args.gain
        )

        sf.write(
            output_dir / path.name,
            output,
            16000,
            subtype="PCM_16"
        )

        if i % 20 == 0 or i == len(files):
            print(f"처리 완료: {i}/{len(files)}")

    print("모든 파일 처리 완료")


if __name__ == "__main__":
    main()

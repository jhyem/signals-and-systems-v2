"""
TF-Locoformer (60%) + GRE-Net DNS (40%) speech enhancement.

Input : ./input/*.wav   (16 kHz, mono, 3 s / 48000 samples)
Output: ./output/*.wav  (same filenames, PCM16)

TF-Locoformer checkpoint is already included in the team's candidate branch.
GRE-Net is downloaded from its ORIGINAL upstream repository into a user cache,
not redistributed here (upstream does not declare a LICENSE file).
"""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"

TF_DIR = ROOT / "experiments" / "tflocoformer_candidate_v1"
TF_WEIGHTS = TF_DIR / "checkpoints" / "valid.loss.ave_5best.pth"
TF_CONFIG = TF_DIR / "config.yaml"
TF_SCRIPT = TF_DIR / "tflocoformer_inference.py"

GRE_URL = "https://github.com/wangchengzhong/GRE-Net.git"
# Official GRE-Net master commit checked on 2026-12-11.
GRE_SHA = "562a782a0bc655b5d58ab50c3f231589abb59494"
GRE_WEIGHT = 0.40
TF_WEIGHT = 0.60


def command(args, cwd=None):
    print("실행:", " ".join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], cwd=cwd, check=True)


def ensure_gre():
    # For offline grading, place an upstream GRE-Net clone at:
    #   ./experiments/gre_net_original/
    # Or set SS_GRE_DIR to its full path.
    override = os.getenv("SS_GRE_DIR")
    local = Path(override).expanduser() if override else ROOT / "experiments" / "gre_net_original"
    if local.is_dir():
        gre = local
    else:
        gre = Path.home() / ".cache" / "signals_systems_tfgre" / "GRE-Net"
        if not (gre / "inference_denoising.py").is_file():
            if gre.exists():
                shutil.rmtree(gre)
            gre.parent.mkdir(parents=True, exist_ok=True)
            print("GRE-Net 원본 소스와 가중치를 공식 저장소에서 가져옵니다.", flush=True)
            command(["git", "clone", "--depth", "1", GRE_URL, gre])

    if (gre / ".git").exists():
        current = subprocess.check_output(
            ["git", "-C", str(gre), "rev-parse", "HEAD"], text=True
        ).strip()
        if current != GRE_SHA:
            # Lock to the upstream code revision used for this candidate.
            command(["git", "-C", gre, "fetch", "--depth", "1", "origin", GRE_SHA])
            command(["git", "-C", gre, "checkout", "--detach", GRE_SHA])

    needed = [
        gre / "inference_denoising.py",
        gre / "models" / "model.py",
        gre / "models" / "transformer.py",
        gre / "dataset.py",
        gre / "env.py",
        gre / "checkpoints" / "g_dns_best",
        gre / "checkpoints" / "config.json",
    ]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError("GRE-Net 원본 모델 구성 파일이 없습니다:\n" + "\n".join(missing))
    return gre


def check_input(files):
    if not files:
        raise RuntimeError("input 폴더에 WAV 파일이 없습니다.")
    for f in files:
        meta = sf.info(str(f))
        if (meta.samplerate, meta.channels, meta.frames) != (16000, 1, 48000):
            raise ValueError(
                f"{f.name}: 16kHz, mono, 3초(48000샘플) 형식이어야 합니다. "
                f"현재 {(meta.samplerate, meta.channels, meta.frames)}"
            )


def blend(tf_wav, gre_wav, output_wav):
    # Both branches were written as PCM16 before blending in the validated
    # Colab experiment. Keep this exact quantization / mixing order.
    tf, sr1 = sf.read(str(tf_wav), dtype="float64")
    gre, sr2 = sf.read(str(gre_wav), dtype="float64")
    if sr1 != 16000 or sr2 != 16000 or tf.shape != (48000,) or gre.shape != (48000,):
        raise RuntimeError(f"앙상블 입력 규격 불일치: {tf_wav.name}")
    if not (np.isfinite(tf).all() and np.isfinite(gre).all()):
        raise RuntimeError(f"앙상블 입력에 NaN/Inf 발생: {tf_wav.name}")
    mixed = np.clip(TF_WEIGHT * tf + GRE_WEIGHT * gre, -1.0, 1.0)
    sf.write(str(output_wav), mixed, 16000, subtype="PCM_16")


def main():
    for f in [TF_WEIGHTS, TF_CONFIG, TF_SCRIPT]:
        if not f.is_file():
            raise FileNotFoundError(f"TF-Locoformer 파일이 없습니다: {f}")
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    inputs = sorted(INPUT_DIR.glob("*.wav"))
    check_input(inputs)
    gre_dir = ensure_gre()

    with tempfile.TemporaryDirectory(prefix="tf_gre_ensemble_") as work_dir:
        work = Path(work_dir)
        in_wav = work / "input"
        tf_out = work / "tf"
        gre_out = work / "gre"
        in_wav.mkdir()
        tf_out.mkdir()
        gre_out.mkdir()

        # Upstream GRE-Net processes os.listdir; pass WAVs only.
        for src in inputs:
            shutil.copy2(src, in_wav / src.name)

        print(f"입력 파일 {len(inputs)}개 / TF 60%, GRE 40%", flush=True)
        command([
            sys.executable, TF_SCRIPT,
            "--input_dir", in_wav,
            "--output_dir", tf_out,
            "--repo_dir", TF_DIR,
            "--weights", TF_WEIGHTS,
            "--config", TF_CONFIG,
            "--gain", "1.48",
        ])
        command([
            sys.executable, gre_dir / "inference_denoising.py",
            "--checkpoint_file", gre_dir / "checkpoints" / "g_dns_best",
            "--input_noisy_wavs_dir", in_wav,
            "--output_dir", gre_out,
        ], cwd=gre_dir)

        # Never leave old WAVs in output/ from previous runs.
        for old in OUTPUT_DIR.glob("*.wav"):
            old.unlink()

        for idx, src in enumerate(inputs, 1):
            tf_path = tf_out / src.name
            gre_path = gre_out / src.name
            if not tf_path.is_file() or not gre_path.is_file():
                raise RuntimeError(f"출력 누락: {src.name}")
            blend(tf_path, gre_path, OUTPUT_DIR / src.name)
            if idx % 20 == 0 or idx == len(inputs):
                print(f"앙상블 완료: {idx}/{len(inputs)}", flush=True)

    print(f"최종 출력: {OUTPUT_DIR} / WAV {len(inputs)}개", flush=True)


if __name__ == "__main__":
    main()

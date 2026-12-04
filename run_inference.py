
from pathlib import Path
import sys

# 프로젝트 최상위 폴더
ROOT = Path(__file__).resolve().parent

# TF-Locoformer 모델 폴더
MODEL_DIR = ROOT / "experiments" / "tflocoformer_candidate_v1"

INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"

WEIGHTS = MODEL_DIR / "checkpoints" / "valid.loss.ave_5best.pth"
CONFIG = MODEL_DIR / "config.yaml"


def main():
    # 필요한 모델 파일 확인
    for path in [WEIGHTS, CONFIG]:
        if not path.is_file():
            raise FileNotFoundError(f"필요한 파일이 없습니다: {path}")

    # 입력 및 출력 폴더 생성
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_files = sorted(INPUT_DIR.glob("*.wav"))

    if not input_files:
        raise RuntimeError("input 폴더에 WAV 파일이 없습니다.")

    # 이전 실행의 출력 WAV 제거
    for old_file in OUTPUT_DIR.glob("*.wav"):
        old_file.unlink()

    # TF-Locoformer 추론 코드 불러오기
    sys.path.insert(0, str(MODEL_DIR))
    from tflocoformer_inference import main as run_model

    sys.argv = [
        sys.argv[0],
        "--input_dir", str(INPUT_DIR),
        "--output_dir", str(OUTPUT_DIR),
        "--repo_dir", str(MODEL_DIR),
        "--weights", str(WEIGHTS),
        "--config", str(CONFIG),
        "--gain", "1.48",
    ]

    print("=== TF-Locoformer 음성 잡음 제거 ===")
    print(f"입력 파일: {len(input_files)}개")

    run_model()


if __name__ == "__main__":
    main()

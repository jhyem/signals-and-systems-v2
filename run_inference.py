import os
from pathlib import Path

import soundfile as sf

# ClearVoice가 상대 경로로 가중치를 찾도록 프로젝트 폴더로 이동
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ["HF_HUB_OFFLINE"] = "1"

from clearvoice import ClearVoice

INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"
WEIGHTS_DIR = ROOT / "checkpoints" / "MossFormerGAN_SE_16K"


def main():
    # 제출 가중치가 실제로 포함되어 있는지 확인
    pointer = WEIGHTS_DIR / "last_best_checkpoint"
    if not pointer.is_file():
        raise FileNotFoundError(f"가중치 설정 파일 없음: {pointer}")

    checkpoint_name = pointer.read_text().splitlines()[0].strip()
    checkpoint = WEIGHTS_DIR / checkpoint_name

    if not checkpoint.is_file():
        raise FileNotFoundError(f"모델 가중치 없음: {checkpoint}")

    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    files = sorted(INPUT_DIR.glob("*.wav"))

    if not files:
        raise RuntimeError("input 폴더에 WAV 파일이 없습니다.")

    # 이전 실행의 출력 파일 제거
    for old in OUTPUT_DIR.glob("*.wav"):
        old.unlink()

    print(f"입력 파일: {len(files)}개")
    print(f"사용 가중치: {checkpoint}")

    model = ClearVoice(
        task="speech_enhancement",
        model_names=["MossFormerGAN_SE_16K"]
    )

    for i, input_path in enumerate(files, 1):
        input_info = sf.info(str(input_path))

        if input_info.samplerate != 16000 or input_info.channels != 1:
            raise ValueError(f"16kHz 모노 WAV가 아닙니다: {input_path.name}")

        enhanced = model(input_path=str(input_path))
        output_path = OUTPUT_DIR / input_path.name

        model.write(enhanced, output_path=str(output_path))

        output_info = sf.info(str(output_path))

        assert output_info.samplerate == input_info.samplerate
        assert output_info.channels == input_info.channels
        assert output_info.frames == input_info.frames

        print(f"[{i}/{len(files)}] 완료: {input_path.name}")

    assert len(list(OUTPUT_DIR.glob("*.wav"))) == len(files)
    print("모든 WAV 처리 및 입출력 검사 완료!")


if __name__ == "__main__":
    main()

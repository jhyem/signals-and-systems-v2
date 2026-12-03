
from pathlib import Path
import sys

from tflocoformer_inference import main

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    sys.argv = [
        sys.argv[0],
        "--input_dir", str(ROOT / "input"),
        "--output_dir", str(ROOT / "output"),
        "--repo_dir", str(ROOT),
        "--weights", str(
            ROOT / "checkpoints" / "valid.loss.ave_5best.pth"
        ),
        "--config", str(ROOT / "config.yaml"),
        "--gain", "1.48"
    ]
    main()

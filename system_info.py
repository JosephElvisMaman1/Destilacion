"""Guarda información del entorno para reportarla en el artículo."""

import json
import platform
from pathlib import Path

import torch
import torchvision


def main() -> None:
    information = {
        "operating_system": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
            if torch.cuda.is_available()
            else None
        ),
    }
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/system_info.json").write_text(
        json.dumps(information, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(information, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


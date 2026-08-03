from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ExperimentConfig:
    """Configuración reproducible del experimento."""

    data_dir: str = "data"
    output_dir: str = "outputs"
    image_size: int = 96
    batch_size: int = 32
    num_workers: int = 2
    seed: int = 42
    val_ratio: float = 0.10
    num_classes: int = 10
    teacher_head_epochs: int = 3
    teacher_finetune_epochs: int = 9
    student_epochs: int = 20
    distillation_epochs: int = 20
    learning_rate_head: float = 1e-3
    learning_rate_finetune: float = 1e-4
    learning_rate_student: float = 2e-4
    weight_decay: float = 1e-4
    patience: int = 6
    temperature: float = 4.0
    alpha: float = 0.5
    pretrained: bool = True
    use_amp: bool = True
    max_train_samples: int | None = None
    max_eval_samples: int | None = None

    def __post_init__(self) -> None:
        if self.image_size < 32:
            raise ValueError("image_size debe ser al menos 32")
        if not 0 < self.val_ratio < 1:
            raise ValueError("val_ratio debe estar entre 0 y 1")
        if not 0 <= self.alpha <= 1:
            raise ValueError("alpha debe estar entre 0 y 1")
        if self.temperature <= 0:
            raise ValueError("temperature debe ser mayor que 0")

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

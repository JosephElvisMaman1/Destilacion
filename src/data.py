from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .config import ExperimentConfig


CIFAR10_CLASSES = [
    "avión",
    "automóvil",
    "ave",
    "gato",
    "ciervo",
    "perro",
    "rana",
    "caballo",
    "barco",
    "camión",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DataBundle:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    classes: list[str]


def _transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomCrop(image_size, padding=max(4, image_size // 16)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, evaluation_transform


def _limit_indices(indices: np.ndarray, maximum: int | None, seed: int) -> np.ndarray:
    if maximum is None or maximum >= len(indices):
        return indices
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, size=maximum, replace=False))


def build_dataloaders(config: ExperimentConfig) -> DataBundle:
    train_transform, evaluation_transform = _transforms(config.image_size)

    train_augmented = datasets.CIFAR10(
        root=config.data_dir, train=True, transform=train_transform, download=True
    )
    train_evaluation = datasets.CIFAR10(
        root=config.data_dir, train=True, transform=evaluation_transform, download=True
    )
    test_dataset = datasets.CIFAR10(
        root=config.data_dir, train=False, transform=evaluation_transform, download=True
    )

    all_indices = np.arange(len(train_augmented))
    targets = np.asarray(train_augmented.targets)
    train_indices, validation_indices = train_test_split(
        all_indices,
        test_size=config.val_ratio,
        random_state=config.seed,
        stratify=targets,
    )
    train_indices = _limit_indices(train_indices, config.max_train_samples, config.seed)
    validation_indices = _limit_indices(
        validation_indices, config.max_eval_samples, config.seed + 1
    )
    test_indices = _limit_indices(
        np.arange(len(test_dataset)), config.max_eval_samples, config.seed + 2
    )

    loader_options = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": config.num_workers > 0,
    }
    generator = torch.Generator().manual_seed(config.seed)

    train_loader = DataLoader(
        Subset(train_augmented, train_indices),
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    validation_loader = DataLoader(
        Subset(train_evaluation, validation_indices), shuffle=False, **loader_options
    )
    test_loader = DataLoader(
        Subset(test_dataset, test_indices), shuffle=False, **loader_options
    )
    return DataBundle(train_loader, validation_loader, test_loader, CIFAR10_CLASSES)


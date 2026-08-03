"""Prueba estructural que no descarga CIFAR-10 ni pesos preentrenados."""

import torch

from src.models import build_student, build_teacher


def main() -> None:
    sample = torch.randn(2, 3, 96, 96)
    teacher = build_teacher(num_classes=10, pretrained=False)
    student = build_student(num_classes=10, pretrained=False)
    assert teacher(sample).shape == (2, 10)
    assert student(sample).shape == (2, 10)
    print("Smoke test correcto: ambos modelos producen logits de dimensión [2, 10].")


if __name__ == "__main__":
    main()


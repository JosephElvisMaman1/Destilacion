import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from .utils import total_parameters


@torch.inference_mode()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets_all: list[np.ndarray] = []
    predictions_all: list[np.ndarray] = []
    for inputs, targets in loader:
        logits = model(inputs.to(device, non_blocking=True))
        predictions_all.append(logits.argmax(dim=1).cpu().numpy())
        targets_all.append(targets.numpy())
    return np.concatenate(targets_all), np.concatenate(predictions_all)


def model_size_mb(model: nn.Module, temporary_path: str | Path) -> float:
    path = Path(temporary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    size = path.stat().st_size / (1024**2)
    path.unlink(missing_ok=True)
    return size


@torch.inference_mode()
def latency_ms(
    model: nn.Module,
    image_size: int,
    device: torch.device,
    repetitions: int = 200,
) -> float:
    model.eval()
    sample = torch.randn(1, 3, image_size, image_size, device=device)
    for _ in range(20):
        model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repetitions):
        model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / repetitions


def evaluate_model(
    name: str,
    model: nn.Module,
    loader: DataLoader,
    classes: list[str],
    image_size: int,
    device: torch.device,
    output_dir: str | Path,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    targets, predictions = predict(model, loader, device)
    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(targets, predictions)
    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "parameters": int(total_parameters(model)),
        "size_mb": float(model_size_mb(model, output_dir / f".{name}_temp.pt")),
        "latency_ms_batch1": float(latency_ms(model, image_size, device)),
        "device": str(device),
    }
    with (output_dir / f"{name}_metrics.json").open("w", encoding="utf-8") as file:
        json.dump({"summary": metrics, "classification_report": report}, file, indent=2)

    plt.figure(figsize=(9, 7))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(f"Matriz de confusión — {name}")
    plt.xlabel("Predicción")
    plt.ylabel("Clase real")
    plt.tight_layout()
    plt.savefig(output_dir / f"{name}_confusion_matrix.png", dpi=180)
    plt.close()
    return metrics


def plot_history(csv_path: str | Path, output_path: str | Path, title: str) -> None:
    data = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(data["epoch"], data["train_loss"], label="Entrenamiento")
    axes[0].plot(data["epoch"], data["validation_loss"], label="Validación")
    axes[0].set_title("Pérdida")
    axes[0].set_xlabel("Época")
    axes[0].legend()
    axes[1].plot(data["epoch"], data["train_accuracy"], label="Entrenamiento")
    axes[1].plot(data["epoch"], data["validation_accuracy"], label="Validación")
    axes[1].set_title("Exactitud")
    axes[1].set_xlabel("Época")
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_comparison(metrics: list[dict], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    frame = pd.DataFrame(metrics)
    frame.to_csv(output_dir / "comparacion_modelos.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    sns.barplot(data=frame, x="model", y="macro_f1", ax=axes[0], hue="model", legend=False)
    axes[0].set_title("F1 macro")
    axes[0].tick_params(axis="x", rotation=15)
    sns.barplot(data=frame, x="model", y="size_mb", ax=axes[1], hue="model", legend=False)
    axes[1].set_title("Tamaño del modelo (MB)")
    axes[1].tick_params(axis="x", rotation=15)
    sns.barplot(
        data=frame,
        x="model",
        y="latency_ms_batch1",
        ax=axes[2],
        hue="model",
        legend=False,
    )
    axes[2].set_title("Latencia por imagen (ms)")
    axes[2].tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(output_dir / "comparacion_modelos.png", dpi=180)
    plt.close(fig)


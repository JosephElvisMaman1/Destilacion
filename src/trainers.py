from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .utils import EarlyStopping


def _epoch_supervised(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    amp_enabled: bool,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    samples = 0

    context = torch.enable_grad if training else torch.no_grad
    with context():
        for inputs, targets in tqdm(loader, leave=False):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = model(inputs)
                loss = criterion(logits, targets)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == targets).sum().item()
            samples += batch_size

    return total_loss / samples, correct / samples


def train_supervised(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    checkpoint_path: str | Path,
    amp: bool = True,
    initial_history: list[dict] | None = None,
) -> list[dict]:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss()
    amp_enabled = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    stopper = EarlyStopping(patience=patience)
    history = list(initial_history or [])
    best_loss = float("inf")

    for local_epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_loss, train_accuracy = _epoch_supervised(
            model, train_loader, criterion, device, optimizer, scaler, amp_enabled
        )
        validation_loss, validation_accuracy = _epoch_supervised(
            model, validation_loader, criterion, device, None, scaler, amp_enabled
        )
        scheduler.step(validation_loss)
        record = {
            "epoch": len(history) + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - start,
        }
        history.append(record)
        print(
            f"Época {record['epoch']:02d} | pérdida val={validation_loss:.4f} "
            f"| exactitud val={validation_accuracy:.4f}"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(model.state_dict(), checkpoint_path)
        if stopper.update(validation_loss):
            print("Early stopping activado.")
            break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return history


def train_distillation(
    teacher: nn.Module,
    student: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    temperature: float,
    alpha: float,
    checkpoint_path: str | Path,
    amp: bool = True,
) -> list[dict]:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    teacher.eval()
    teacher.requires_grad_(False)
    student.train()
    optimizer = AdamW(student.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss()
    amp_enabled = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    stopper = EarlyStopping(patience=patience)
    history: list[dict] = []
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        student.train()
        total_loss = total_hard = total_soft = 0.0
        correct = samples = 0

        for inputs, targets in tqdm(train_loader, leave=False):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                with torch.no_grad():
                    teacher_logits = teacher(inputs)
                student_logits = student(inputs)
                hard_loss = criterion(student_logits, targets)
                soft_loss = F.kl_div(
                    F.log_softmax(student_logits / temperature, dim=1),
                    F.softmax(teacher_logits / temperature, dim=1),
                    reduction="batchmean",
                ) * (temperature**2)
                loss = alpha * hard_loss + (1.0 - alpha) * soft_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_hard += hard_loss.item() * batch_size
            total_soft += soft_loss.item() * batch_size
            correct += (student_logits.argmax(dim=1) == targets).sum().item()
            samples += batch_size

        validation_loss, validation_accuracy = _epoch_supervised(
            student, validation_loader, criterion, device, None, scaler, amp_enabled
        )
        scheduler.step(validation_loss)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / samples,
            "hard_loss": total_hard / samples,
            "soft_loss": total_soft / samples,
            "train_accuracy": correct / samples,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - start,
        }
        history.append(record)
        print(
            f"Época KD {epoch:02d} | pérdida val={validation_loss:.4f} "
            f"| exactitud val={validation_accuracy:.4f}"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(student.state_dict(), checkpoint_path)
        if stopper.update(validation_loss):
            print("Early stopping activado.")
            break

    student.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return history


def save_history(history: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(path, index=False)

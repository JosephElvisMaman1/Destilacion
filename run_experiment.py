import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from src.config import ExperimentConfig
from src.data import build_dataloaders
from src.evaluation import evaluate_model, plot_history, save_comparison
from src.models import (
    build_student,
    build_teacher,
    freeze_teacher_backbone,
    unfreeze_model,
)
from src.statistics import paired_mcnemar_analysis
from src.trainers import save_history, train_distillation, train_supervised
from src.utils import ensure_directories, save_json, select_device, set_seed


DEFAULT_SEEDS = [42, 123, 2026]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Destilación ResNet50 → MobileNetV3-Small")
    parser.add_argument("--quick", action="store_true", help="Prueba rápida con una muestra pequeña")
    parser.add_argument("--force", action="store_true", help="Reentrena aunque existan checkpoints")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
        help="Semillas independientes. Por defecto: 42 123 2026",
    )
    parser.add_argument("--teacher-head-epochs", type=int, default=3)
    parser.add_argument("--teacher-finetune-epochs", type=int, default=9)
    parser.add_argument("--student-epochs", type=int, default=20)
    parser.add_argument("--distillation-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output-dir", default="outputs_multiseed")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.seeds:
        raise ValueError("Debe proporcionar al menos una semilla.")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Las semillas deben ser diferentes.")
    epoch_values = [
        args.teacher_head_epochs,
        args.teacher_finetune_epochs,
        args.student_epochs,
        args.distillation_epochs,
    ]
    if any(value < 1 for value in epoch_values):
        raise ValueError("Todas las cantidades de épocas deben ser mayores que cero.")
    if args.patience < 1:
        raise ValueError("La paciencia debe ser mayor que cero.")


def load_checkpoint(model: torch.nn.Module, path: Path, device: torch.device) -> None:
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))


def build_config(
    args: argparse.Namespace,
    seed: int,
    output_dir: Path,
) -> ExperimentConfig:
    config = ExperimentConfig(
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.workers,
        seed=seed,
        output_dir=str(output_dir),
        teacher_head_epochs=args.teacher_head_epochs,
        teacher_finetune_epochs=args.teacher_finetune_epochs,
        student_epochs=args.student_epochs,
        distillation_epochs=args.distillation_epochs,
        patience=args.patience,
        pretrained=not args.no_pretrained,
        use_amp=not args.no_amp,
    )
    if args.quick:
        config.teacher_head_epochs = 1
        config.teacher_finetune_epochs = 1
        config.student_epochs = 1
        config.distillation_epochs = 1
        config.patience = 1
        config.max_train_samples = 2000
        config.max_eval_samples = 500
    return config


def run_single_seed(
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
    experiment_root: Path,
) -> dict:
    seed_output = experiment_root / f"seed_{seed}"
    config = build_config(args, seed, seed_output)
    set_seed(config.seed)
    paths = ensure_directories(config.output_dir)
    save_json(config.to_dict(), paths["root"] / "config.json")
    data = build_dataloaders(config)

    print("\n" + "=" * 72)
    print(f"SEMILLA {seed} | resultados: {seed_output}")
    print("=" * 72)

    teacher_checkpoint = paths["checkpoints"] / "resnet50_teacher.pt"
    teacher_history_path = paths["history"] / "resnet50_teacher.csv"
    teacher = build_teacher(config.num_classes, config.pretrained).to(device)
    if args.force or not teacher_checkpoint.exists():
        print("\n[1/3] Entrenando profesor ResNet50")
        freeze_teacher_backbone(teacher)
        teacher_history = train_supervised(
            teacher,
            data.train,
            data.validation,
            device,
            config.teacher_head_epochs,
            config.learning_rate_head,
            config.weight_decay,
            config.patience,
            teacher_checkpoint,
            config.use_amp,
        )
        unfreeze_model(teacher)
        teacher_history = train_supervised(
            teacher,
            data.train,
            data.validation,
            device,
            config.teacher_finetune_epochs,
            config.learning_rate_finetune,
            config.weight_decay,
            config.patience,
            teacher_checkpoint,
            config.use_amp,
            initial_history=teacher_history,
        )
        save_history(teacher_history, teacher_history_path)
    else:
        load_checkpoint(teacher, teacher_checkpoint, device)
        print("Profesor recuperado desde checkpoint.")

    baseline_checkpoint = paths["checkpoints"] / "mobilenetv3_baseline.pt"
    baseline_history_path = paths["history"] / "mobilenetv3_baseline.csv"
    set_seed(config.seed + 10)
    baseline_data = build_dataloaders(config)
    baseline = build_student(config.num_classes, config.pretrained).to(device)
    if args.force or not baseline_checkpoint.exists():
        print("\n[2/3] Entrenando estudiante convencional")
        baseline_history = train_supervised(
            baseline,
            baseline_data.train,
            baseline_data.validation,
            device,
            config.student_epochs,
            config.learning_rate_student,
            config.weight_decay,
            config.patience,
            baseline_checkpoint,
            config.use_amp,
        )
        save_history(baseline_history, baseline_history_path)
    else:
        load_checkpoint(baseline, baseline_checkpoint, device)
        print("Estudiante convencional recuperado desde checkpoint.")

    distilled_checkpoint = paths["checkpoints"] / "mobilenetv3_distilled.pt"
    distilled_history_path = paths["history"] / "mobilenetv3_distilled.csv"
    set_seed(config.seed + 10)
    distilled_data = build_dataloaders(config)
    distilled = build_student(config.num_classes, config.pretrained).to(device)
    if args.force or not distilled_checkpoint.exists():
        print("\n[3/3] Entrenando estudiante con destilación")
        distilled_history = train_distillation(
            teacher,
            distilled,
            distilled_data.train,
            distilled_data.validation,
            device,
            config.distillation_epochs,
            config.learning_rate_student,
            config.weight_decay,
            config.patience,
            config.temperature,
            config.alpha,
            distilled_checkpoint,
            config.use_amp,
        )
        save_history(distilled_history, distilled_history_path)
    else:
        load_checkpoint(distilled, distilled_checkpoint, device)
        print("Estudiante destilado recuperado desde checkpoint.")

    print("\nEvaluando modelos en el conjunto de prueba...")
    metrics = [
        evaluate_model(
            "ResNet50_profesor",
            teacher,
            data.test,
            data.classes,
            config.image_size,
            device,
            paths["metrics"],
        ),
        evaluate_model(
            "MobileNetV3_base",
            baseline,
            data.test,
            data.classes,
            config.image_size,
            device,
            paths["metrics"],
        ),
        evaluate_model(
            "MobileNetV3_destilado",
            distilled,
            data.test,
            data.classes,
            config.image_size,
            device,
            paths["metrics"],
        ),
    ]
    save_comparison(metrics, paths["metrics"])

    print("Comparación pareada (McNemar) base vs destilado...")
    mcnemar = paired_mcnemar_analysis(
        {
            "ResNet50_profesor": teacher,
            "MobileNetV3_base": baseline,
            "MobileNetV3_destilado": distilled,
        },
        data.test,
        device,
        paths["metrics"],
        baseline_name="MobileNetV3_base",
        distilled_name="MobileNetV3_destilado",
    )
    print(
        f"  Pares discordantes: {mcnemar['discordant_pairs']} "
        f"(solo base: {mcnemar['only_a_correct']}, "
        f"solo destilado: {mcnemar['only_b_correct']}) | "
        f"p = {mcnemar['p_value']:.2e} ({mcnemar['method']})"
    )
    for history_path, name in [
        (teacher_history_path, "Profesor ResNet50"),
        (baseline_history_path, "MobileNetV3 convencional"),
        (distilled_history_path, "MobileNetV3 destilado"),
    ]:
        if history_path.exists():
            plot_history(history_path, paths["figures"] / f"{history_path.stem}.png", name)

    summary = {
        "seed": seed,
        "models": metrics,
        "distillation_gain_accuracy": metrics[2]["accuracy"] - metrics[1]["accuracy"],
        "distillation_gain_macro_f1": metrics[2]["macro_f1"] - metrics[1]["macro_f1"],
        "compression_ratio_teacher_to_student": metrics[0]["size_mb"] / metrics[2]["size_mb"],
        "mcnemar_base_vs_distilled": mcnemar,
    }
    save_json(summary, paths["metrics"] / "resumen_experimento.json")
    print("\nResultado de la semilla:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def save_aggregate_results(
    summaries: list[dict],
    seeds: list[int],
    experiment_root: Path,
) -> None:
    aggregate_dir = experiment_root / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    model_rows: list[dict] = []
    gain_rows: list[dict] = []
    for summary in summaries:
        seed = summary["seed"]
        model_rows.extend({"seed": seed, **metrics} for metrics in summary["models"])
        mcnemar = summary.get("mcnemar_base_vs_distilled", {})
        gain_rows.append(
            {
                "seed": seed,
                "distillation_gain_accuracy": summary["distillation_gain_accuracy"],
                "distillation_gain_macro_f1": summary["distillation_gain_macro_f1"],
                "compression_ratio_teacher_to_student": summary[
                    "compression_ratio_teacher_to_student"
                ],
                "mcnemar_discordant_pairs": mcnemar.get("discordant_pairs"),
                "mcnemar_only_base_correct": mcnemar.get("only_a_correct"),
                "mcnemar_only_distilled_correct": mcnemar.get("only_b_correct"),
                "mcnemar_p_value": mcnemar.get("p_value"),
            }
        )

    model_frame = pd.DataFrame(model_rows)
    gain_frame = pd.DataFrame(gain_rows)
    model_frame.to_csv(aggregate_dir / "resultados_por_semilla.csv", index=False)
    gain_frame.to_csv(aggregate_dir / "ganancias_por_semilla.csv", index=False)

    numeric_columns = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "parameters",
        "size_mb",
        "latency_ms_batch1",
    ]
    model_aggregate = (
        model_frame.groupby("model", sort=False)[numeric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    model_aggregate.columns = [
        column if isinstance(column, str) else "_".join(item for item in column if item)
        for column in model_aggregate.columns
    ]
    model_aggregate.to_csv(aggregate_dir / "resumen_media_desviacion.csv", index=False)

    gain_metric_columns = [
        "distillation_gain_accuracy",
        "distillation_gain_macro_f1",
        "compression_ratio_teacher_to_student",
    ]
    gain_aggregate = gain_frame[gain_metric_columns].agg(["mean", "std"])
    gain_aggregate.to_csv(aggregate_dir / "ganancias_media_desviacion.csv")

    mcnemar_by_seed = [
        {
            "seed": summary["seed"],
            **summary.get("mcnemar_base_vs_distilled", {}),
        }
        for summary in summaries
    ]

    aggregate_json = {
        "seeds": seeds,
        "number_of_repetitions": len(seeds),
        "mcnemar_base_vs_distilled_by_seed": mcnemar_by_seed,
        "models_mean_std": json.loads(model_aggregate.to_json(orient="records")),
        "gains_mean_std": {
            column: {
                "mean": float(gain_aggregate.loc["mean", column]),
                "std": float(gain_aggregate.loc["std", column]),
            }
            for column in gain_aggregate.columns
        },
    }
    save_json(aggregate_json, aggregate_dir / "resumen_multisemilla.json")

    print("\n" + "=" * 72)
    print("RESUMEN MULTISEMILLA (media ± desviación estándar)")
    print("=" * 72)
    for _, row in model_aggregate.iterrows():
        print(
            f"{row['model']}: accuracy={row['accuracy_mean']:.4f} ± "
            f"{row['accuracy_std']:.4f} | F1 macro={row['macro_f1_mean']:.4f} ± "
            f"{row['macro_f1_std']:.4f}"
        )
    print(f"\nArchivos agregados guardados en: {aggregate_dir}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    seeds = [args.seeds[0]] if args.quick else args.seeds
    selected_output_dir = f"{args.output_dir}_quick" if args.quick else args.output_dir
    experiment_root = Path(selected_output_dir)
    experiment_root.mkdir(parents=True, exist_ok=True)

    save_json(
        {
            "seeds": seeds,
            "teacher_head_epochs": 1 if args.quick else args.teacher_head_epochs,
            "teacher_finetune_epochs": 1 if args.quick else args.teacher_finetune_epochs,
            "student_epochs": 1 if args.quick else args.student_epochs,
            "distillation_epochs": 1 if args.quick else args.distillation_epochs,
            "patience": 1 if args.quick else args.patience,
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "num_workers": args.workers,
        },
        experiment_root / "config_multiseed.json",
    )

    device = select_device()
    print(f"Dispositivo: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Semillas: {seeds}")

    summaries = []
    for seed in seeds:
        summaries.append(run_single_seed(args, seed, device, experiment_root))
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(summaries) > 1:
        save_aggregate_results(summaries, seeds, experiment_root)
    else:
        print("\nSolo se ejecutó una semilla; no se calculó desviación estándar.")


if __name__ == "__main__":
    main()

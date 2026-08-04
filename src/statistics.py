"""Comparación pareada de predicciones mediante la prueba de McNemar.

La prueba de McNemar evalúa si dos clasificadores, medidos sobre las mismas
imágenes de prueba, difieren en su tasa de acierto. Solo utiliza los pares
discordantes: imágenes que un modelo acierta y el otro falla. Con menos de
25 pares discordantes se usa la versión binomial exacta; en caso contrario,
la aproximación chi-cuadrado con corrección de continuidad de Edwards.
"""

import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch import nn
from torch.utils.data import DataLoader

from .evaluation import predict


def mcnemar_test(
    targets: np.ndarray, predictions_a: np.ndarray, predictions_b: np.ndarray
) -> dict:
    """Prueba de McNemar entre dos vectores de predicciones pareadas.

    ``a`` y ``b`` se comparan contra las mismas etiquetas verdaderas.
    Devuelve la tabla de concordancia, el estadístico y el valor p bilateral.
    """
    correct_a = predictions_a == targets
    correct_b = predictions_b == targets
    both_correct = int(np.sum(correct_a & correct_b))
    both_wrong = int(np.sum(~correct_a & ~correct_b))
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    discordant = only_a + only_b

    if discordant == 0:
        method = "sin_pares_discordantes"
        statistic = 0.0
        p_value = 1.0
    elif discordant < 25:
        method = "binomial_exacta"
        statistic = float(min(only_a, only_b))
        p_value = float(
            stats.binomtest(min(only_a, only_b), discordant, 0.5).pvalue
        )
    else:
        method = "chi2_correccion_continuidad"
        statistic = float((abs(only_a - only_b) - 1) ** 2 / discordant)
        p_value = float(stats.chi2.sf(statistic, df=1))

    return {
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "discordant_pairs": discordant,
        "method": method,
        "statistic": statistic,
        "p_value": p_value,
    }


@torch.inference_mode()
def paired_mcnemar_analysis(
    models: dict[str, nn.Module],
    loader: DataLoader,
    device: torch.device,
    output_dir: str | Path,
    baseline_name: str,
    distilled_name: str,
) -> dict:
    """Guarda predicciones por imagen y aplica McNemar base vs destilado.

    Produce ``predicciones_prueba.npz`` (etiquetas y predicciones de cada
    modelo, alineadas por imagen) y ``mcnemar_base_vs_destilado.json``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions: dict[str, np.ndarray] = {}
    targets_reference: np.ndarray | None = None
    for name, model in models.items():
        targets, model_predictions = predict(model, loader, device)
        if targets_reference is None:
            targets_reference = targets
        elif not np.array_equal(targets, targets_reference):
            raise RuntimeError(
                "El orden del conjunto de prueba cambió entre modelos; "
                "la comparación pareada requiere el mismo orden."
            )
        predictions[name] = model_predictions

    assert targets_reference is not None
    np.savez_compressed(
        output_dir / "predicciones_prueba.npz",
        targets=targets_reference,
        **predictions,
    )

    result = mcnemar_test(
        targets_reference, predictions[baseline_name], predictions[distilled_name]
    )
    result = {
        "model_a": baseline_name,
        "model_b": distilled_name,
        **result,
    }
    with (output_dir / "mcnemar_base_vs_destilado.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
    return result

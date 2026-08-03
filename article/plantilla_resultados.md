# Plantilla para completar después del entrenamiento

## Tabla principal

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | Parámetros | Tamaño (MB) | Latencia (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet50 profesor | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE |
| MobileNetV3 base | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE |
| MobileNetV3 destilado | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE | PENDIENTE |

## Cálculos

- Ganancia de destilación = F1 destilado − F1 base = **PENDIENTE**.
- Razón de compresión = tamaño profesor / tamaño estudiante = **PENDIENTE**.
- Reducción porcentual de tamaño = `(1 − tamaño estudiante/tamaño profesor) × 100` = **PENDIENTE**.
- Diferencia de latencia = latencia profesor − latencia estudiante = **PENDIENTE**.

## Redacción de resultados

> El modelo profesor ResNet50 alcanzó un F1 macro de [valor]. MobileNetV3-Small entrenado convencionalmente obtuvo [valor], mientras que la versión destilada alcanzó [valor]. Esto representa una variación de [valor] puntos porcentuales atribuible a la destilación. El modelo estudiante conservó [valor] % menos tamaño que el profesor y presentó una latencia de [valor] ms por imagen en el hardware evaluado.

## Redacción de conclusión según el resultado

### Si la destilación mejora claramente

> La destilación permitió incrementar el rendimiento del estudiante sin modificar su arquitectura, tamaño ni costo de inferencia de manera sustancial.

### Si la mejora es mínima

> La destilación produjo una mejora limitada, lo que sugiere que la transferencia de logits no siempre garantiza una ganancia importante y depende de la capacidad del profesor, la temperatura y el peso de las pérdidas.

### Si el rendimiento disminuye

> En la configuración evaluada, la destilación no superó el entrenamiento convencional. Este resultado puede relacionarse con la calibración del profesor, la selección de temperatura o una transferencia inadecuada de probabilidades suaves. El resultado sigue siendo científicamente válido y debe reportarse sin alteraciones.


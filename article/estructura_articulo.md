# Estructura propuesta del artículo

## Título

**Evaluación de la destilación de conocimiento de ResNet50 hacia MobileNetV3-Small para la clasificación eficiente de imágenes**

## Resumen

Redactar entre 150 y 250 palabras al finalizar el experimento. Debe incluir:

1. Problema: los modelos precisos suelen requerir más memoria y cómputo.
2. Objetivo: evaluar si la destilación mejora un modelo ligero.
3. Método: CIFAR-10, ResNet50, MobileNetV3-Small, entrenamiento convencional y destilado.
4. Resultados principales con cifras reales.
5. Conclusión y posible uso en dispositivos con recursos limitados.

## Palabras clave

Destilación de conocimiento; aprendizaje profundo; compresión de modelos; MobileNetV3; ResNet50; Edge AI.

## 1. Introducción

- Crecimiento del costo computacional de las redes profundas.
- Dificultad de desplegar modelos grandes en celulares y equipos de borde.
- MobileNetV3 como arquitectura eficiente.
- Destilación de conocimiento como transferencia profesor-estudiante.
- Vacío abordado: evaluar bajo un protocolo común la ganancia de rendimiento frente a tamaño y latencia.
- Pregunta, objetivo e hipótesis.

### Pregunta de investigación

¿En qué medida la destilación de conocimiento de ResNet50 mejora el rendimiento de MobileNetV3-Small sin incrementar su tamaño ni su latencia de inferencia?

### Objetivo general

Evaluar el efecto de la destilación de conocimiento de ResNet50 hacia MobileNetV3-Small sobre el rendimiento predictivo y la eficiencia computacional en la clasificación de imágenes de CIFAR-10.

### Objetivos específicos

1. Ajustar una ResNet50 como modelo profesor sobre CIFAR-10.
2. Entrenar MobileNetV3-Small de forma convencional.
3. Entrenar MobileNetV3-Small mediante destilación basada en logits.
4. Comparar accuracy, F1 macro, parámetros, tamaño y latencia.
5. Determinar el beneficio y las limitaciones de la destilación en el escenario estudiado.

### Hipótesis

La destilación de conocimiento incrementará el F1 macro de MobileNetV3-Small respecto a su entrenamiento convencional, manteniendo el mismo número de parámetros y una latencia similar.

## 2. Trabajos relacionados

Organizar en cuatro partes:

1. Arquitecturas CNN grandes y transferencia de aprendizaje.
2. Redes ligeras: MobileNet y EfficientNet.
3. Fundamentos de destilación de conocimiento.
4. Estudios recientes sobre destilación, atención, poda y Edge AI.

No enumerar artículos sin relacionarlos. Comparar profesor, estudiante, dataset, técnica y métricas de cada antecedente.

## 3. Materiales y métodos

### 3.1 Diseño

Investigación aplicada, enfoque cuantitativo y diseño experimental comparativo.

### 3.2 Dataset

- CIFAR-10: 60 000 imágenes RGB y 10 clases.
- Entrenamiento: 45 000.
- Validación: 5 000.
- Prueba: 10 000.
- Redimensionamiento a 96×96.

### 3.3 Preprocesamiento

- Normalización de ImageNet.
- Recorte aleatorio con relleno.
- Reflejo horizontal.
- Variación leve de color.
- Sin aumentos aleatorios durante validación y prueba.

### 3.4 Arquitecturas

- Profesor: ResNet50 con pesos ImageNet.
- Estudiante: MobileNetV3-Small con pesos ImageNet.
- Capa final reemplazada para 10 clases.

### 3.5 Destilación

Explicar logits, temperatura, etiquetas suaves, entropía cruzada y divergencia KL. Reportar `T=4` y `α=0.5`, salvo que se modifiquen.

### 3.6 Entrenamiento

- AdamW.
- Precisión mixta FP16.
- Early stopping.
- Semilla fija.
- Igual inicialización para ambos estudiantes.

### 3.7 Métricas

- Accuracy.
- Precision, recall y F1 macro.
- Número de parámetros.
- Tamaño del archivo de pesos.
- Latencia de inferencia con batch 1.

### 3.8 Hardware

Registrar el equipo real utilizado: NVIDIA RTX 3050 6 GB, Intel Core i5-12400F, 16 GB RAM, versiones de Python, PyTorch, CUDA y sistema operativo.

## 4. Resultados

Incluir:

1. Curvas de pérdida y exactitud.
2. Matrices de confusión.
3. Tabla comparativa principal.
4. Ganancia del estudiante destilado.
5. Razón de compresión y diferencia de latencia frente al profesor.

No inventar resultados. Completar esta sección con los archivos generados en `outputs/metrics`.

## 5. Discusión

- Explicar si la destilación mejoró o no al estudiante.
- Analizar clases con mayor confusión.
- Comparar con antecedentes sin afirmar equivalencia cuando los protocolos sean distintos.
- Discutir el efecto de la brecha de capacidad profesor-estudiante.
- Diferenciar reducción de tamaño del modelo y mejora de precisión.

## 6. Limitaciones

- CIFAR-10 contiene imágenes pequeñas y no representa todos los escenarios reales.
- Se utiliza una sola arquitectura profesor y una estudiante.
- La latencia depende del hardware y del framework.
- No se mide consumo eléctrico directamente.
- Una sola semilla no permite estimar variabilidad; idealmente repetir tres veces.

## 7. Conclusiones

Responder directamente:

1. Si la destilación mejoró el F1 macro.
2. Cuánto se redujo el tamaño frente al profesor.
3. Qué modelo tuvo menor latencia.
4. Si MobileNetV3-Small destilado ofrece un mejor equilibrio.

## 8. Trabajo futuro

- Repetir con varias semillas.
- Comparar destilación de logits y características.
- Agregar cuantización INT8.
- Probar en un teléfono Android o dispositivo de borde.
- Evaluar otro dataset con imágenes reales.

## Referencias iniciales que debes verificar y formatear

- Hinton, Vinyals y Dean: *Distilling the Knowledge in a Neural Network*.
- He et al.: *Deep Residual Learning for Image Recognition*.
- Howard et al.: *Searching for MobileNetV3*.
- Krizhevsky: documentación de CIFAR-10.
- Revisiones recientes de destilación y compresión de modelos.


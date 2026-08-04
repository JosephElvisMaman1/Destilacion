# Destilación de conocimiento: ResNet50 → MobileNetV3-Small

Proyecto experimental para comparar un modelo profesor, un estudiante entrenado de forma convencional y el mismo estudiante entrenado mediante destilación de conocimiento sobre CIFAR-10.

**Autores:** Jhoel Yovani Ticona Erquinigo · Joseph Elvis Mamani Mendoza
(Escuela Profesional de Ingeniería de Sistemas, Universidad Nacional del Altiplano, Puno, Perú)

## Artículo (formato IEEE)

El manuscrito en formato IEEE Journal/Transactions se encuentra en [`paper/`](paper/):

- `paper/main.tex` — artículo completo en LaTeX (IEEEtran, español).
- `paper/referencias.bib` — bibliografía en BibTeX (30 referencias).
- `paper/figures/` — figuras del experimento.

Compilación local (requiere MiKTeX o TeX Live):

```bash
cd paper
latexmk -pdf main.tex
```

También puede subirse la carpeta `paper/` directamente a Overleaf.

## Pregunta de investigación

¿En qué medida la destilación de conocimiento de ResNet50 mejora el rendimiento de MobileNetV3-Small sin incrementar su tamaño ni su latencia de inferencia?

## Experimentos

1. **Profesor:** ResNet50 preentrenada en ImageNet y ajustada a CIFAR-10.
2. **Estudiante base:** MobileNetV3-Small entrenada solo con las etiquetas verdaderas.
3. **Estudiante destilado:** MobileNetV3-Small entrenada con etiquetas verdaderas y las probabilidades suavizadas del profesor.

La pérdida de destilación es:

`L = α · CE(y, z_s) + (1 − α) · T² · KL(softmax(z_t/T), softmax(z_s/T))`

- `CE`: entropía cruzada con las etiquetas reales.
- `KL`: divergencia de Kullback-Leibler entre profesor y estudiante.
- `T`: temperatura; por defecto 4.
- `α`: peso de las etiquetas reales; por defecto 0.5.

## Estructura

```text
destilacion_conocimiento/
├── article/
│   ├── estructura_articulo.md
│   └── plantilla_resultados.md
├── src/
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── models.py
│   ├── trainers.py
│   └── utils.py
├── run_experiment.py
├── run_full_windows.bat
├── run_5_seeds_windows.bat
├── smoke_test.py
├── requirements.txt
└── README.md
```

Durante la ejecución se crean automáticamente:

```text
outputs/
├── checkpoints/  # pesos de los tres modelos
├── figures/      # curvas de entrenamiento
├── history/      # métricas por época en CSV
└── metrics/      # matrices de confusión, JSON y comparación final
```

## Ejecución local en Windows con RTX 3050

Se recomienda Python 3.11 o 3.12. Desde PowerShell, dentro de la carpeta del proyecto:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Instala PyTorch con CUDA siguiendo el selector oficial de PyTorch. Después instala el resto:

```powershell
pip install -r requirements.txt
```

Verifica que PyTorch reconoce la GPU:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Primero ejecuta la prueba rápida:

```powershell
python run_experiment.py --quick
```

También puedes hacer doble clic en `run_quick_windows.bat` después de activar e instalar el entorno.
La prueba rápida guarda sus archivos en `outputs_quick`, por lo que no sobrescribe ni reutiliza los modelos del experimento completo.

Después ejecuta el experimento completo con tres semillas:

```powershell
python run_experiment.py --seeds 42 123 2026 --teacher-head-epochs 3 --teacher-finetune-epochs 9 --student-epochs 20 --distillation-epochs 20 --patience 6 --image-size 96 --batch-size 32 --workers 2 --output-dir outputs_multiseed
```

El archivo `run_full_windows.bat` ejecuta esta configuración automáticamente.
Cada semilla se almacena por separado (`outputs_multiseed/seed_42`,
`seed_123` y `seed_2026`), por lo que no sobrescribe el experimento anterior
guardado en `outputs`.

Si aparece un error de memoria CUDA:

```powershell
python run_experiment.py --seeds 42 123 2026 --batch-size 16 --output-dir outputs_multiseed
```

Para repetir todos los entrenamientos desde cero:

```powershell
python run_experiment.py --seeds 42 123 2026 --output-dir outputs_multiseed --force
```

Para ejecutar cinco semillas, si luego se requiere mayor evidencia:

```powershell
python run_experiment.py --seeds 42 123 2026 31415 27182 --output-dir outputs_5seeds
```

También se puede usar `run_5_seeds_windows.bat`. Para la primera versión del
artículo se recomiendan tres semillas; cinco pueden utilizarse si el revisor o
docente solicita mayor estabilidad.

La prueba rápida utiliza únicamente la primera semilla y una época por etapa,
aunque se hayan indicado varias semillas.

## Ejecución en Google Colab

1. Selecciona **Entorno de ejecución → Cambiar tipo de entorno → GPU**.
2. Sube el ZIP del proyecto y descomprímelo.
3. Ejecuta:

```python
%cd /content/destilacion_conocimiento
!pip install -q -r requirements.txt
!python run_experiment.py --quick --workers 2
```

Si la prueba finaliza correctamente:

```python
!python run_experiment.py --image-size 96 --batch-size 64 --workers 2
```

No se recomienda TPU para este experimento, porque el ciclo profesor-estudiante personalizado exigiría adaptar el código a `TPUStrategy`. La GPU es suficiente y más directa.

## Protocolo experimental recomendado

- Semillas independientes: 42, 123 y 2026.
- División: 45 000 entrenamiento, 5 000 validación y 10 000 prueba.
- Resolución: 96×96.
- Aumento: recorte aleatorio, reflejo horizontal y variación leve de color.
- Profesor: 3 épocas con backbone congelado y hasta 9 de ajuste completo.
- Estudiantes: hasta 20 épocas.
- Optimizador: AdamW.
- Early stopping: paciencia de 6 épocas.
- Precisión mixta FP16: habilitada cuando existe CUDA.

## Resultados generados

El archivo `outputs/metrics/comparacion_modelos.csv` contiene:

- Accuracy.
- Precision macro.
- Recall macro.
- F1 macro.
- Parámetros.
- Tamaño en MB.
- Latencia por imagen.

El archivo `outputs/metrics/resumen_experimento.json` calcula además:

- Ganancia de F1 del estudiante destilado frente al estudiante base.
- Razón de compresión entre profesor y estudiante.
- Resultado de la prueba de McNemar entre estudiante base y destilado.

Cada semilla también genera:

- `predicciones_prueba.npz`: etiquetas y predicciones por imagen de los
  tres modelos, alineadas para análisis pareado.
- `mcnemar_base_vs_destilado.json`: tabla de concordancia, pares
  discordantes, estadístico y valor p de la prueba de McNemar.

En el protocolo multisemilla, cada subcarpeta conserva esos mismos archivos.
Además, `outputs_multiseed/aggregate/` contiene:

- `resultados_por_semilla.csv`: métricas completas de cada repetición.
- `resumen_media_desviacion.csv`: media y desviación estándar por modelo.
- `ganancias_por_semilla.csv`: mejora de la destilación en cada semilla.
- `ganancias_media_desviacion.csv`: media y desviación de las mejoras.
- `resumen_multisemilla.json`: resumen listo para usar en el artículo.

## Interpretación correcta

La destilación es beneficiosa si el estudiante destilado mejora al estudiante base manteniendo prácticamente el mismo tamaño y latencia. No se debe afirmar que funciona mejor antes de ejecutar el experimento; también es válido obtener una mejora pequeña o nula y discutir sus causas.

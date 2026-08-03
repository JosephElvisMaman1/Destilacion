@echo off
setlocal
cd /d "%~dp0"
python system_info.py
python run_experiment.py --seeds 42 123 2026 31415 27182 --teacher-head-epochs 3 --teacher-finetune-epochs 9 --student-epochs 20 --distillation-epochs 20 --patience 6 --image-size 96 --batch-size 32 --workers 2 --output-dir outputs_5seeds
pause

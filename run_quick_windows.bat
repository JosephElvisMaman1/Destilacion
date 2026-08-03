@echo off
setlocal
cd /d "%~dp0"
python system_info.py
python run_experiment.py --quick --image-size 96 --batch-size 16 --workers 2
pause


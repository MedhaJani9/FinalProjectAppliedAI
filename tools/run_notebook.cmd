@echo off
rem Rebuilds and executes the notebook end to end (local Windows run). Log: notebooks\run.log
cd /d %~dp0..
set HF_HOME=%CD%\hf_cache
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1
if exist notebooks\results rmdir /s /q notebooks\results
.venv\Scripts\python tools\build_notebook.py notebooks\IDP_Final_Project.ipynb > notebooks\run.log 2>&1
cd notebooks
echo START %DATE% %TIME% >> run.log
..\.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=9000 --ExecutePreprocessor.startup_timeout=300 IDP_Final_Project.ipynb >> run.log 2>&1
echo EXIT %ERRORLEVEL% %DATE% %TIME% >> run.log

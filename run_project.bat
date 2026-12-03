@echo off
:: Set cache locations to E: drive
set PIP_CACHE_DIR=E:\pip_cache
set TORCH_HOME=E:\torch_cache
set YOLO_CONFIG_DIR=E:\yolo_config
set STREAMLIT_CONFIG_DIR=E:\streamlit_config

:: Activate environment
call venv\Scripts\activate

:: Run whatever command you pass to this script
%*
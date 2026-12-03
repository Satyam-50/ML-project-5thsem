@echo off
setlocal
cd /d "%~dp0"
if not defined LESION_CRC_DATA_ROOT set "LESION_CRC_DATA_ROOT=D:\cs1503-data"
set "PY=%LESION_CRC_DATA_ROOT%\crc-cuda-venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo Streamlit is not installed in "%PY%".
    echo Install dependencies with: "%PY%" -m pip install -r requirements.txt
    exit /b 1
)
"%PY%" -m streamlit run app.py --server.address localhost --server.port 8501

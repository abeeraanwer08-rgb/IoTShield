@echo off
REM ============================================================
REM  IoTShield - double-click to start.
REM  First run: creates a private Python environment (.venv) and
REM  installs the packages (needs internet, takes a few minutes).
REM  Later runs start in seconds and open your browser.
REM ============================================================
setlocal
cd /d "%~dp0"
title IoTShield
echo.
echo   IoTShield - IoT intrusion detection
echo   ------------------------------------

if not exist .venv\Scripts\python.exe (
    echo   First run: setting up Python environment ...
    py -3.13 -m venv .venv 2>nul
    if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv 2>nul
    if not exist .venv\Scripts\python.exe python -m venv .venv 2>nul
    if not exist .venv\Scripts\python.exe goto :nopython
)
call .venv\Scripts\activate.bat
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)"
if errorlevel 1 goto :oldpython

if not exist .venv\.iotshield_ready (
    echo   Installing packages ^(one time only^) ...
    python -m pip install --quiet --upgrade pip
    pip install --quiet -r requirements.txt
    if errorlevel 1 goto :error
    echo ok> .venv\.iotshield_ready
)

echo.
echo   Starting the app. Your browser will open at http://localhost:8501
echo   Close this window (or press Ctrl+C) to stop IoTShield.
echo.
streamlit run app\streamlit_app.py --server.port 8501
if errorlevel 1 goto :error
goto :eof

:nopython
echo.
echo   Python was not found.
echo   Install Python 3.13 (or 3.12) from https://www.python.org/downloads/ and tick
echo   "Add python.exe to PATH", then double-click this file again.
pause
exit /b 1

:oldpython
echo.
echo   This environment uses a Python older than 3.12. IoTShield needs Python 3.12 or 3.13,
echo   because its saved models need scikit-learn 1.10.0, which does not exist for older Python.
echo   1. Install Python 3.13 from https://www.python.org/downloads/
echo   2. Delete the folder  .venv  next to this file
echo   3. Double-click this file again
pause
exit /b 1

:error
echo.
echo   Something went wrong - see the messages above.
echo   If port 8501 is busy, close other IoTShield windows and try again.
pause
exit /b 1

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
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 goto :nopython
)
call .venv\Scripts\activate.bat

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
echo   Python 3.10 or newer was not found.
echo   Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH",
echo   then double-click this file again.
pause
exit /b 1

:error
echo.
echo   Something went wrong - see the messages above.
echo   If port 8501 is busy, close other IoTShield windows and try again.
pause
exit /b 1

@echo off
REM Starts the PREVIOUS (pre-redesign) interface from backups\ui_v1 on port 8502.
REM Same models, data and predictions - only the look differs.
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Run Start_IoTShield.bat once first to set up the environment.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat
cd backups\ui_v1
echo Starting the previous interface at http://localhost:8502
streamlit run app\streamlit_app.py --server.port 8502
if errorlevel 1 pause

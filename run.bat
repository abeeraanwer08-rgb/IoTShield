@echo off
REM IoTShield launcher for Windows.
REM   run.bat           install dependencies (first run) and start the app
REM   run.bat test      run the test suite
REM   run.bat rebuild   download data, rerun the benchmark, export models, redraw figures (~1 h)
setlocal
cd /d "%~dp0"

if not exist .venv\Scripts\python.exe (
    echo [IoTShield] Creating virtual environment in .venv ...
    py -3.13 -m venv .venv 2>nul
    if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv 2>nul
    if not exist .venv\Scripts\python.exe python -m venv .venv 2>nul
    if not exist .venv\Scripts\python.exe goto :nopython
    call .venv\Scripts\activate.bat
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)"
    if errorlevel 1 goto :oldpython
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 goto :error
) else (
    call .venv\Scripts\activate.bat
)

if /i "%~1"=="test" (
    python -m pytest
    goto :eof
)
if /i "%~1"=="rebuild" goto :rebuild
if not exist models\registry.json goto :rebuild
goto :app

:rebuild
echo [IoTShield] Building the sample, running the benchmark and exporting models ...
python scripts\prepare_data.py || goto :error
python scripts\run_experiments.py || goto :error
python scripts\train_final.py || goto :error
python scripts\make_figures.py || goto :error

:app
echo [IoTShield] Starting the app at http://localhost:8501
streamlit run app\streamlit_app.py
goto :eof

:nopython
echo [IoTShield] Python was not found. Install Python 3.13 (or 3.12) from python.org and tick "Add to PATH".
exit /b 1

:oldpython
echo [IoTShield] IoTShield needs Python 3.12 or 3.13 (the saved models need scikit-learn 1.10.0).
echo [IoTShield] Delete the .venv folder, install Python 3.13 and run this file again.
exit /b 1

:error
echo [IoTShield] A step failed - see the messages above.
exit /b 1

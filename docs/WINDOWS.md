# Running IoTShield on Windows

## Which Python? (important)

**Use Python 3.13 (tested) or Python 3.12 (tested).** Python 3.11 and older do not work.

Why: the saved models are scikit-learn **1.10.0** pickles. They can only be loaded by that exact
version, and scikit-learn 1.10.0 exists only for Python 3.12 and newer. On Python 3.11 an unpinned
install gets an older scikit-learn and the models fail to load (`TypeError: __cinit__() takes exactly
3 positional arguments`); this was reproduced, which is why `requirements.txt` now pins
`scikit-learn==1.10.0`. Python 3.14 has not been tested.

## 1. One-time setup

1. Install Python 3.13 from <https://www.python.org/downloads/windows/>. In the installer tick
   **"Add python.exe to PATH"** (and keep the default **py launcher**).
2. On GitHub press **Code → Download ZIP**, then right-click the ZIP → **Extract All**
   (for example to `C:\IoTShield`). The folder you want is the one that contains `requirements.txt`.

## 2. Easiest way

Double-click **`Start_IoTShield.bat`**. The first run creates a private environment in `.venv`
(it picks Python 3.13, then 3.12), installs the packages (internet needed, a few minutes) and opens
<http://localhost:8501>. Later runs start in seconds. If your Python is too old, the window says so and
what to do. To stop the app close the window or press Ctrl+C.

## 3. Same thing by hand (PowerShell)

```powershell
cd C:\IoTShield
py -0p                                   # lists installed Pythons: 3.13 or 3.12 must appear
py -3.13 -m venv .venv                   # or: py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version                         # must say Python 3.13.x (or 3.12.x)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import sklearn; print(sklearn.__version__)"    # must print 1.10.0
python -m pytest -o addopts=             # last line: 61 passed
streamlit run app\streamlit_app.py       # opens http://localhost:8501
```

Command Prompt (cmd.exe) instead of PowerShell: use `.venv\Scripts\activate.bat` for the activation line.

## Problems

| Message or symptom | What to do |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again; or use Command Prompt and `activate.bat`. |
| The launcher says the Python is older than 3.12 | Install Python 3.13, delete the `.venv` folder (`rmdir /s /q .venv`), start again. |
| `No matching distribution found for scikit-learn==1.10.0` | Your Python is 3.11 or older. Same fix as above. |
| `py` is not recognised | Reinstall Python and keep the **py launcher** option, or use `python` instead of `py -3.13` after checking `python --version`. |
| Port 8501 is busy | Close other IoTShield windows, or run `streamlit run app\streamlit_app.py --server.port 8502`. |
| The sklearn line prints something other than 1.10.0 | Delete `.venv` and repeat; do not install scikit-learn by hand. |

## What was tested

Fresh virtual environments on Linux with `pip install -r requirements.txt`: Python 3.13 and Python 3.12
both install scikit-learn 1.10.0 and pass all 61 tests; Python 3.11 is refused by pip. The two `.bat`
launchers were edited for this and **were not run on Windows** by the author of these instructions; the
same steps in section 3 are the manual equivalent.

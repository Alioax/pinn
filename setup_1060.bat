@echo off
setlocal
REM ============================================================
REM  setup_1060.bat - one-time setup of the GTX 1060 PC for jobs_1060.txt.
REM
REM  Before this, once, on the 1060 PC:
REM    1) Install Git for Windows (git-scm.com) and Python 3.12 or 3.13
REM       (python.org). Keep the NVIDIA driver up to date.
REM    2) NVIDIA Control Panel, Manage 3D settings, CUDA - Sysmem Fallback Policy:
REM       choose Prefer No Sysmem Fallback, then Apply.
REM    3) In a terminal:   git clone --depth 1 https://github.com/Alioax/pinn.git
REM       (sign in to GitHub when the window opens), then:   cd pinn
REM  Then:  setup_1060.bat   (10-20 min, mostly the PyTorch download; it ends with
REM         "All checks passed")   and start the batch with:   run_1060.bat
REM
REM  The Python environment goes to %USERPROFILE%\venvs\pinn, outside the repo,
REM  so the runner's automatic commits never pick it up.
REM ============================================================
cd /d "%~dp0"
set "VENV=%USERPROFILE%\venvs\pinn"

echo [1/4] Python
set "PY="
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if not defined PY (
  python -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo Python was not found. Install Python 3.12 or 3.13 from python.org, then run this again.
  exit /b 1
)
%PY% -c "import sys; print(sys.version)"

echo [2/4] Python environment in %VENV%
if not exist "%VENV%\Scripts\python.exe" %PY% -m venv "%VENV%"
if not exist "%VENV%\Scripts\python.exe" (
  echo Could not create the Python environment in %VENV%.
  exit /b 1
)
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip

echo [3/4] PyTorch, CUDA 12.6 build, the last builds that support the GTX 1060, and the other packages
"%VENV%\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 exit /b 1
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt tqdm
if errorlevel 1 exit /b 1

echo [4/4] Checks
"%VENV%\Scripts\python.exe" automation\check_machine.py
exit /b %errorlevel%

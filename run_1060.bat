@echo off
setlocal
REM ============================================================
REM  run_1060.bat - start the batch in jobs_1060.txt on the GTX 1060 PC (one command).
REM
REM  Unattended: a failed job does not stop the others, results are pushed to GitHub
REM  after every job, and the PC is kept awake while it runs. Leave this window open;
REM  AnyDesk can disconnect. If the PC restarts or freezes, start run_1060.bat again:
REM  the jobs that already finished are skipped. On the laptop: git pull, any time.
REM ============================================================
cd /d "%~dp0"
set "VENV=%USERPROFILE%\venvs\pinn"
if not exist "%VENV%\Scripts\python.exe" (
  echo Python environment not found in %VENV%. Run setup_1060.bat first.
  exit /b 1
)
"%VENV%\Scripts\python.exe" automation\runner.py jobs_1060.txt --unattended

@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -c "from importlib.metadata import version; version('Flask'); version('ultralytics'); version('Pillow')" >nul 2>nul
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)
echo Open http://127.0.0.1:8501/
".venv\Scripts\python.exe" web.py
if errorlevel 1 goto failed
exit /b 0

:failed
echo Start failed. Check the message above and verify Python 3.12 is installed.
pause
exit /b 1

@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Setting up the Python environment...
  py -3.13 -m venv .venv
  if errorlevel 1 (echo Python not found. Install Python 3.13.& call :waitForKey & exit /b 1)
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (echo Dependency installation failed.& call :waitForKey & exit /b 1)
".venv\Scripts\python.exe" -m streamlit run "%~dp0app.py"
call :waitForKey
exit /b

:waitForKey
echo Press any key to continue...
pause >nul
exit /b

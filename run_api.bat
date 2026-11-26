@echo off
echo Starte OverTurbo API Server...
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Fehler: Python in %PYTHON% nicht gefunden.
  pause
  exit /b 1
)
"%PYTHON%" -m uvicorn api.main:app --reload --reload-dir api --reload-dir engine --reload-dir config
pause
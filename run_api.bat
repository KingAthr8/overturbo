@echo off
echo Starte OverTurbo API Server (Stylized Mode)...
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Fehler: Python in %PYTHON% nicht gefunden.
  pause
  exit /b 1
)
if not defined OVERTURBO_FACE_MODE set "OVERTURBO_FACE_MODE=stylized"
if not defined OVERTURBO_BLENDER_EXE (
  if exist "C:\tools\Blender Foundation\Blender 5.0\blender.exe" (
    set "OVERTURBO_BLENDER_EXE=C:\tools\Blender Foundation\Blender 5.0\blender.exe"
  )
)
if exist "C:\tools\ffmpeg\bin\ffmpeg.exe" (
  if not defined OVERTURBO_FFMPEG_EXE set "OVERTURBO_FFMPEG_EXE=C:\tools\ffmpeg\bin\ffmpeg.exe"
  set "PATH=C:\tools\ffmpeg\bin;%PATH%"
)
echo [ENV] OVERTURBO_FACE_MODE=%OVERTURBO_FACE_MODE%
if defined OVERTURBO_BLENDER_EXE echo [ENV] OVERTURBO_BLENDER_EXE=%OVERTURBO_BLENDER_EXE%
if defined OVERTURBO_FFMPEG_EXE echo [ENV] OVERTURBO_FFMPEG_EXE=%OVERTURBO_FFMPEG_EXE%
"%PYTHON%" -m uvicorn api.main:app --reload --reload-dir api --reload-dir engine --reload-dir config
pause
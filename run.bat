@echo off
REM Run the Phase 1 detector on one room image (fully local, no internet needed).
REM
REM   run.bat "C:\path\to\frame.png"           basic mode: result.json only
REM   run.bat "C:\path\to\frame.png" debug     debug mode: + the three debug images
REM
REM Optional 3rd argument: room folder (default: rooms\don_pablo\lab)
REM Results go to the "out" folder next to this file.
setlocal
if "%~1"=="" (
  echo Usage: run.bat "C:\path\to\frame.png" [debug] [room folder]
  exit /b 1
)
set "IMG=%~1"
set "ROOM=%~dp0rooms\don_pablo\lab"
if not "%~3"=="" set "ROOM=%~3"
set "DBG="
if /i "%~2"=="debug" set "DBG=--debug"

set "PY=python"
where py >nul 2>nul && set "PY=py -3"

%PY% "%~dp0phase1\detect.py" --image "%IMG%" --config "%ROOM%" --out "%~dp0out" %DBG%
endlocal

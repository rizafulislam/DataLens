@echo off
setlocal
title DataLens
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (where python >nul 2>nul && set "PY=python")
if not defined PY (
    echo.
    echo  Python was not found on this computer.
    echo  Install it from https://www.python.org/downloads/ and tick
    echo  "Add python.exe to PATH" during setup, then run this file again.
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo  First start: creating a private Python environment for DataLens ...
    %PY% -m venv ".venv"
    if errorlevel 1 goto :fail
)

if not exist ".venv\installed.ok" (
    echo  Installing the libraries DataLens needs. This happens once and needs internet ^(a few minutes^) ...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>nul
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto :fail
    echo ok> ".venv\installed.ok"
)

echo  Starting DataLens ...
".venv\Scripts\python.exe" launch.py
if errorlevel 1 pause
exit /b 0

:fail
echo.
echo  Setup did not finish. Check your internet connection and run this file again.
echo.
pause
exit /b 1

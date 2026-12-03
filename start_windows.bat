@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "APP_VER=2.1.0"
if exist "VERSION" set /p APP_VER=<VERSION

echo ==============================================================
echo   ConceptLab v%APP_VER% - Smart Windows Launcher
echo ==============================================================

set "FRESH_MODE=0"
if /I "%~1"=="--fresh" set "FRESH_MODE=1"

set "PY_CMD="
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -c "import sys" >nul 2>nul
    if %errorlevel%==0 set "PY_CMD=py -3"
)
if not defined PY_CMD (
    where python >nul 2>nul
    if %errorlevel%==0 set "PY_CMD=python"
)

if not defined PY_CMD (
    echo [ERROR] Python 3.10+ was not found on PATH.
    echo Please install Python from https://www.python.org/downloads/windows/ and check "Add Python to PATH".
    pause
    exit /b 1
)

if "%FRESH_MODE%"=="1" (
    if exist ".venv" (
        echo [FRESH] Removing existing .venv for clean reinstall...
        rmdir /s /q ".venv"
    )
)

if exist ".venv\Scripts\python.exe" (
    echo [1/3] [SKIP] Virtual environment ^(.venv^) already exists.
) else (
    echo [1/3] [INSTALL] Creating virtual environment in .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

:: Compute SHA-256 of requirements_windows.txt to detect newly added/updated dependencies
set "NEED_PIP=1"
set "CUR_HASH="
for /f "delims=" %%H in ('".venv\Scripts\python.exe" -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('requirements_windows.txt').read_bytes()).hexdigest())" 2^>nul') do set "CUR_HASH=%%H"
set "SAVED_HASH="
if exist ".venv\.requirements.sha256" set /p SAVED_HASH=<".venv\.requirements.sha256"

if "%FRESH_MODE%"=="0" (
    if defined CUR_HASH (
        if "!CUR_HASH!"=="!SAVED_HASH!" (
            ".venv\Scripts\python.exe" -c "import numpy, pandas, scipy, starlette, uvicorn, multipart, openpyxl, networkx" >nul 2>nul
            if !errorlevel!==0 set "NEED_PIP=0"
        )
    )
)

if "!NEED_PIP!"=="0" (
    echo [2/3] [SKIP] Python packages are already installed and up to date.
) else (
    echo [2/3] [INSTALL] Installing/updating Python dependencies...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements_windows.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
    if defined CUR_HASH echo !CUR_HASH!>".venv\.requirements.sha256"
)

echo [3/3] Checking Rscript.exe ^(optional, for R Package Console ^& R learners^)...
where Rscript >nul 2>nul
if %errorlevel%==0 (
    echo   [OK] Rscript found on PATH.
) else (
    echo   [INFO] Rscript not on PATH; ConceptLab will auto-scan C:\Program Files\R\ or use built-in learners.
)

echo.
echo Starting ConceptLab v%APP_VER% at http://127.0.0.1:8765 ...
".venv\Scripts\python.exe" run.py --open-browser
pause

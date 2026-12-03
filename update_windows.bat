@echo off
setlocal
cd /d "%~dp0"

echo ==============================================================
echo   ConceptLab - Smart Installer ^& In-Place Updater ^(Windows^)
echo ==============================================================
echo.
echo - Enter the path to an EXISTING ConceptLab folder to UPDATE it
echo   ^(your .venv, saved projects/models, and R packages are preserved
echo   and already-installed steps are skipped^).
echo - Or enter a NEW folder path to install from scratch.
echo - Or press ENTER to setup/update THIS current folder.
echo.

set "TARGET_DIR=%~1"
if "%TARGET_DIR%"=="" (
    set /p "TARGET_DIR=Target folder (press Enter for current folder): "
)

if "%TARGET_DIR%"=="" (
    powershell -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1"
) else (
    powershell -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" -TargetDir "%TARGET_DIR%"
)

pause

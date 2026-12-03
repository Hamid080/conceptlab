# ConceptLab Smart Idempotent Windows Setup & Updater
# - Skips already completed tasks (.venv, unchanged Python deps, existing R libs)
# - If -TargetDir points to an existing ConceptLab folder, updates code in-place
#   while preserving .venv, data/projects, and data/r_libs.
# - If -TargetDir does not exist yet, performs a clean fresh install there.
# - Pass -Fresh to rebuild .venv from scratch.

param(
    [string]$TargetDir = "",
    [switch]$Fresh,
    [switch]$Launch
)

$ErrorActionPreference = "Stop"
$SourceDir = $PSScriptRoot
$NewVersion = if (Test-Path (Join-Path $SourceDir "VERSION")) { (Get-Content (Join-Path $SourceDir "VERSION") -Raw).Trim() } else { "2.1.0" }

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  ConceptLab v$NewVersion -- Smart Windows Setup & Updater" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan

# Optional: Copy/Update into another target installation directory
if ($TargetDir -and ($TargetDir.Trim() -ne "")) {
    $ResolvedTarget = [System.IO.Path]::GetFullPath($TargetDir.Trim())
    $ResolvedSource = [System.IO.Path]::GetFullPath($SourceDir)

    if ($ResolvedTarget -ne $ResolvedSource) {
        if (Test-Path $ResolvedTarget) {
            $OldVerFile = Join-Path $ResolvedTarget "VERSION"
            $OldVer = if (Test-Path $OldVerFile) { (Get-Content $OldVerFile -Raw).Trim() } else { "previous" }
            Write-Host "[UPDATE] Existing installation detected at '$ResolvedTarget' (v$OldVer -> v$NewVersion)." -ForegroundColor Yellow
            Write-Host "         Preserving .venv, data\projects, and data\r_libs..." -ForegroundColor Yellow
        } else {
            Write-Host "[NEW] Creating fresh installation directory at '$ResolvedTarget'..." -ForegroundColor Green
            New-Item -ItemType Directory -Path $ResolvedTarget -Force | Out-Null
        }

        $ItemsToSync = @(
            "backend",
            "frontend",
            "tests",
            "run.py",
            "requirements.txt",
            "requirements_windows.txt",
            "start_windows.bat",
            "setup_windows.ps1",
            "update_windows.bat",
            "README.md",
            "README_FA.md",
            "VERSION"
        )
        foreach ($item in $ItemsToSync) {
            $srcPath = Join-Path $ResolvedSource $item
            $dstPath = Join-Path $ResolvedTarget $item
            if (-not (Test-Path $srcPath)) { continue }
            if (Test-Path $srcPath -PathType Container) {
                if (Test-Path $dstPath) {
                    Remove-Item -Path $dstPath -Recurse -Force
                }
                Copy-Item -Path $srcPath -Destination $dstPath -Recurse -Force
            } else {
                Copy-Item -Path $srcPath -Destination $dstPath -Force
            }
        }
        Write-Host "[OK] Application files synced to '$ResolvedTarget'." -ForegroundColor Green
        Set-Location $ResolvedTarget
    } else {
        Set-Location $SourceDir
    }
} else {
    Set-Location $SourceDir
}

# Step 1: Locate Python 3.10+
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) {
    $pyCmd = "py"
    $pyArgs = @("-3")
} else {
    $py = Get-Command python -ErrorAction SilentlyContinue
    if (-not $py) {
        Write-Host "[ERROR] Python 3.10+ was not found on PATH." -ForegroundColor Red
        Write-Host "Install Python from https://www.python.org/downloads/windows/ and check 'Add Python to PATH'."
        exit 1
    }
    $pyCmd = "python"
    $pyArgs = @()
}

# Step 2: Virtual Environment (.venv) -- skip if already present unless -Fresh
$venvPy = ".\.venv\Scripts\python.exe"
if ($Fresh -and (Test-Path ".\.venv")) {
    Write-Host "[FRESH] Removing existing .venv for clean reinstall..." -ForegroundColor Yellow
    Remove-Item -Path ".\.venv" -Recurse -Force
}

if (Test-Path $venvPy) {
    Write-Host "[SKIP] Virtual environment (.venv) already exists." -ForegroundColor DarkGreen
} else {
    Write-Host "[INSTALL] Creating Python virtual environment in .venv..." -ForegroundColor Cyan
    & $pyCmd @pyArgs -m venv .venv
}

# Step 3: Python dependencies -- skip if requirements hash matches AND all imports succeed
$reqFile = ".\requirements_windows.txt"
$stampFile = ".\.venv\.requirements.sha256"
$curHash = (Get-FileHash -Path $reqFile -Algorithm SHA256).Hash
$savedHash = if (Test-Path $stampFile) { (Get-Content $stampFile -Raw).Trim() } else { "" }

$importsOk = $false
if (($curHash -eq $savedHash) -and (-not $Fresh)) {
    & $venvPy -c "import numpy, pandas, scipy, starlette, uvicorn, multipart, openpyxl, networkx" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $importsOk = $true
    }
}

if ($importsOk) {
    Write-Host "[SKIP] Python packages already installed and match requirements_windows.txt." -ForegroundColor DarkGreen
} else {
    Write-Host "[INSTALL] Installing/updating Python dependencies from requirements_windows.txt..." -ForegroundColor Cyan
    & $venvPy -m pip install --upgrade pip
    & $venvPy -m pip install -r $reqFile
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] pip dependency installation failed." -ForegroundColor Red
        exit 1
    }
    Set-Content -Path $stampFile -Value $curHash -Encoding UTF8
    Write-Host "[OK] Python dependencies installed and verified." -ForegroundColor Green
}

# Step 4: Check R installation & local R library (preserves already installed CRAN packages)
Write-Host "`nChecking R runtime & local R package library..." -ForegroundColor Cyan
$rFound = Get-Command Rscript.exe -ErrorAction SilentlyContinue
$rPath = if ($rFound) { $rFound.Source } else { "" }
if (-not $rPath) {
    $rCandidates = Get-ChildItem "C:\Program Files\R\R-*\bin\x64\Rscript.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
    if ($rCandidates) {
        $rPath = $rCandidates[0].FullName
    }
}

$rLibsDir = ".\data\r_libs"
if (-not (Test-Path $rLibsDir)) {
    New-Item -ItemType Directory -Path $rLibsDir -Force | Out-Null
}

if ($rPath) {
    Write-Host "[OK] Rscript detected: $rPath" -ForegroundColor Green
    $localPkgs = Get-ChildItem $rLibsDir -Directory -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name
    if ($localPkgs) {
        Write-Host "[SKIP] Existing local R packages preserved in data\r_libs: $($localPkgs -join ', ')" -ForegroundColor DarkGreen
    } else {
        Write-Host "       Install CRAN packages (e.g. glmnet, ranger, xgboost, mgcv) inside the app's 'R Packages' console." -ForegroundColor Gray
    }
} else {
    Write-Host "[INFO] R not detected (optional). Install R from https://cran.r-project.org/bin/windows/base/ to enable R packages." -ForegroundColor Yellow
}

Write-Host "`nSetup complete (ConceptLab v$NewVersion)!" -ForegroundColor Green
if ($Launch) {
    & $venvPy run.py --open-browser
} else {
    Write-Host "Double-click start_windows.bat anytime to launch ConceptLab." -ForegroundColor Cyan
}

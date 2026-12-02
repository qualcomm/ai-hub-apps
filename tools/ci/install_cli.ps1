# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
#
# Installs the qai-hub-apps CLI from one of several sources:
#   source  -> editable install from the checked-out repo (cli/); no version needed
#   s3      -> published wheel from the self-hosted dev wheel index
#   staging -> published wheel from test.pypi.org
#   prod    -> published wheel from pypi.org
#
# With -Venv, installs into that venv's python; otherwise
# installs into the active environment.
#
# With -WheelDir, also leaves the installed version's wheel in that directory:
# published sources download it and install from it; source builds it from cli/.
#
# With -Extras (e.g. dev), also installs those optional dependency groups.
#
# Usage:
#   . install_cli.ps1 -Source source [-Venv <path>] [-WheelDir <dir>] [-Extras <extras>]
#   . install_cli.ps1 -Source {s3|staging|prod} -Version <version> [-Venv <path>] [-WheelDir <dir>] [-Extras <extras>]

param(
    [Parameter(Mandatory = $true)][ValidateSet("source", "s3", "staging", "prod")][string]$Source,
    [string]$Version = "",
    [string]$Venv = "",
    [string]$WheelDir = "",
    [string]$Extras = ""
)

$ErrorActionPreference = "Stop"

. "$PSScriptRoot\common.ps1"

# Tool-specific extra args (e.g. trusting a plain-HTTP index); set per source below.
$PipExtraArgs = @()
$UvExtraArgs = @()

# Install into a specific venv's python when -Venv is given, else the active env.
function Invoke-PipInstall {
    $uvAvailable = Get-Command uv -ErrorAction SilentlyContinue
    if ($Venv -ne "") {
        if ($uvAvailable) { uv pip install --no-cache --python "$Venv\Scripts\python.exe" @UvExtraArgs @args }
        else { & "$Venv\Scripts\pip.exe" install --no-cache-dir @PipExtraArgs @args }
    } else {
        if ($uvAvailable) { uv pip install --no-cache @UvExtraArgs @args }
        else { pip install --no-cache-dir @PipExtraArgs @args }
    }
}

$ExtrasSuffix = if ($Extras -ne "") { "[$Extras]" } else { "" }

$Python = if ($Venv -ne "") { "$Venv\Scripts\python.exe" } else { "python" }

if ($WheelDir -ne "") {
    New-Item -ItemType Directory -Path $WheelDir -Force | Out-Null
    $WheelDir = (Resolve-Path $WheelDir).Path
    Remove-Item -Path "$WheelDir\qai_hub_apps-*.whl" -ErrorAction SilentlyContinue
}

if ($Source -eq "source") {
    if ($WheelDir -ne "") {
        Write-Host "Building qai-hub-apps wheel from cli/ into $WheelDir"
        Push-Location (Get-RepoRoot)
        try { & $Python tools\ci\build_cli_wheel.py $WheelDir } finally { Pop-Location }
        if ($LASTEXITCODE -ne 0) { throw "Failed to build the qai-hub-apps wheel" }
    }
    Write-Host "Installing qai-hub-apps (editable) from cli/"
    Invoke-PipInstall -e "$(Get-RepoRoot)\cli\$ExtrasSuffix"
    return
}

switch ($Source) {
    "s3" {
        $indexHost = "qaihub-public-python-wheels.s3-website-us-west-2.amazonaws.com"
        $IndexUrl = "http://$indexHost/"
        # pip/uv ignore a plain-HTTP index unless the host is explicitly trusted.
        $PipExtraArgs = @("--trusted-host", $indexHost)
        $UvExtraArgs = @("--allow-insecure-host", $indexHost)
    }
    "staging" { $IndexUrl = "https://test.pypi.org/simple/" }
    "prod"    { $IndexUrl = "https://pypi.org/simple/" }
}

if ($Version -eq "") { throw "-Version is required for source '$Source'" }

$v = $Version -replace '^v', ''
Write-Host "Installing qai-hub-apps==$v from $Source ($IndexUrl)"
# Download the wheel with pip (uv has no download command), then install that exact
# file; its dependencies resolve from PyPI.
function Install-Published {
    if ($WheelDir -eq "") {
        Invoke-PipInstall --pre --index-url $IndexUrl --extra-index-url "https://pypi.org/simple/" "qai-hub-apps$ExtrasSuffix==$v"
        return
    }
    & $Python -m pip download --no-cache-dir --no-deps --only-binary=:all: --pre `
        --index-url $IndexUrl @PipExtraArgs --dest $WheelDir "qai-hub-apps==$v"
    if ($LASTEXITCODE -ne 0) { return }
    $wheel = (Get-ChildItem "$WheelDir\qai_hub_apps-*.whl" | Select-Object -First 1).FullName
    Invoke-PipInstall "$wheel$ExtrasSuffix"
}

for ($i = 1; $i -le 10; $i++) {
    Install-Published
    if ($LASTEXITCODE -eq 0) { break }
    Write-Host "Attempt $i failed, retrying in 60s..."
    Start-Sleep -Seconds 60
    if ($i -eq 10) {
        Write-Error "Failed to install qai-hub-apps==$v after 10 attempts"
        exit 1
    }
}

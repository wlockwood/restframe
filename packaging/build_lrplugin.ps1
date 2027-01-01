<#
.SYNOPSIS
    Builds the Restframe CLI engine and packages the complete Adobe Lightroom Classic plugin bundle.
.DESCRIPTION
    Compiles `restframe-cli.exe` in release mode and constructs the `RestframePanogif.lrplugin` bundle
    under `target/RestframePanogif.lrplugin` ready to install via Lightroom's Plugin Manager.
#>

param(
    [switch]$DebugBuild
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$RepoRoot = Split-Path -Parent $ScriptDir
. (Join-Path $ScriptDir "private_paths.ps1")

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Restframe - Adobe Lightroom Classic Plugin Builder        " -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

$ProfileArg = if ($DebugBuild) { "" } else { "--release" }
$BuildType = if ($DebugBuild) { "debug" } else { "release" }

Write-Host "`n[1/3] Building restframe-cli executable ($BuildType)..." -ForegroundColor Yellow
Push-Location $RepoRoot
try {
    if ($DebugBuild) {
        cargo build --bin restframe-cli --features cli
    } else {
        Invoke-PrivateBuild $RepoRoot { cargo build --release --bin restframe-cli --features cli }
    }
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}

$CliExe = Join-Path $RepoRoot "target\$BuildType\restframe-cli.exe"
if (-not (Test-Path $CliExe)) {
    Write-Error "Failed to locate compiled binary at $CliExe"
    exit 1
}
if (-not $DebugBuild) { Assert-NoPrivatePaths $CliExe $RepoRoot }

Write-Host "`n[2/3] Assembling RestframePanogif.lrplugin bundle..." -ForegroundColor Yellow
$PluginSrc = Join-Path $ScriptDir "lightroom\RestframePanogif.lrplugin"
$DistDir = Join-Path $RepoRoot "target\RestframePanogif.lrplugin"

if (Test-Path $DistDir) {
    Remove-Item -Recurse -Force $DistDir
}
New-Item -ItemType Directory -Path $DistDir -Force | Out-Null

# Copy Lua plugin files
Get-ChildItem -Path $PluginSrc -Filter "*.lua" | ForEach-Object {
    Copy-Item -Path $_.FullName -Destination $DistDir -Force
    Write-Host "  + Copied $($_.Name)" -ForegroundColor Gray
}

# Copy compiled CLI binary to bin/win/
$BinWinDir = Join-Path $DistDir "bin\win"
New-Item -ItemType Directory -Path $BinWinDir -Force | Out-Null
Copy-Item -Path $CliExe -Destination $BinWinDir -Force
Write-Host "  + Bundled restframe-cli.exe in bin\win\" -ForegroundColor Gray

Write-Host "`n[3/3] Plugin bundle created successfully!" -ForegroundColor Green
Write-Host "Location: $DistDir`n" -ForegroundColor White

Write-Host "--------------------------------------------------------" -ForegroundColor Cyan
Write-Host "INSTALLATION INSTRUCTIONS FOR LIGHTROOM CLASSIC:" -ForegroundColor Cyan
Write-Host "1. Open Adobe Photoshop Lightroom Classic."
Write-Host "2. Go to: File > Plugin Manager..."
Write-Host "3. Click the 'Add' button in the bottom-left corner."
Write-Host "4. Select the folder: $DistDir"
Write-Host "5. Ensure the Status shows 'Installed and running'."
Write-Host "6. In the Library Grid, select your burst photos or video clip,"
Write-Host "   then click: Library > Plugin Extras > Create PanoGIF with Restframe..."
Write-Host "--------------------------------------------------------`n" -ForegroundColor Cyan

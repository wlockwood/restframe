<#
.SYNOPSIS
    Build Restframe and assemble/install the .ofx.bundle on Windows.

.DESCRIPTION
    OFX hosts do not load a bare DLL. They scan for directories named
    *.ofx.bundle and look for Contents/<Arch>/<Name>.ofx inside. On Windows the
    architecture directory is Win64 and the .ofx file is an ordinary DLL with a
    different extension.

.PARAMETER Destination
    Where to install. Defaults to the system-wide OFX plugin directory, which
    needs an elevated shell. Pass -Destination "$env:USERPROFILE\OFX" and set
    OFX_PLUGIN_PATH to install without admin rights.

.PARAMETER SkipBuild
    Assemble the bundle from an existing target\release\restframe.dll.

.EXAMPLE
    # System-wide (run from an elevated PowerShell):
    .\packaging\install.ps1

.EXAMPLE
    # Per-user, no admin needed:
    .\packaging\install.ps1 -Destination "$env:USERPROFILE\OFX"
    [Environment]::SetEnvironmentVariable('OFX_PLUGIN_PATH', "$env:USERPROFILE\OFX", 'User')
#>
[CmdletBinding()]
param(
    [string]$Destination = "$env:CommonProgramFiles\OFX\Plugins",
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$bundleName = 'Restframe.ofx.bundle'

if (-not $SkipBuild) {
    Write-Host "Building release cdylib..." -ForegroundColor Cyan
    Push-Location $root
    $flags = $env:RUSTFLAGS
    try {
        # x86-64-v2 (SSE4.2) is a safe floor for any machine running Resolve. Set
        # RUSTFLAGS to '-C target-cpu=native' for a build only this machine runs.
        if (-not $env:RUSTFLAGS -and $env:PROCESSOR_ARCHITECTURE -ne 'ARM64') {
            $env:RUSTFLAGS = '-C target-cpu=x86-64-v2'
        }
        # The plugin only does border fill, so it leaves out the default ML feature.
        cargo build --release --no-default-features
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
        $env:RUSTFLAGS = $flags
    }
}

$dll = Join-Path $root 'target\release\restframe.dll'
if (-not (Test-Path $dll)) { throw "Not found: $dll (build first, or drop -SkipBuild)" }

# --- Assemble the bundle in a staging directory -------------------------------
$stage = Join-Path $root "target\bundle\$bundleName"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
$binDir = Join-Path $stage 'Contents\Win64'
New-Item -ItemType Directory -Force -Path $binDir | Out-Null
Copy-Item $dll (Join-Path $binDir 'Restframe.ofx') -Force

# Info.plist is only required on macOS, but hosts tolerate it everywhere and it
# keeps the three platform bundles byte-identical apart from the binary.
Copy-Item (Join-Path $PSScriptRoot 'Info.plist') (Join-Path $stage 'Contents\Info.plist') -Force

Write-Host "Staged bundle at $stage" -ForegroundColor Green

# --- Install ------------------------------------------------------------------
$target = Join-Path $Destination $bundleName
try {
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    if (Test-Path $target) { Remove-Item -Recurse -Force $target }
    Copy-Item -Recurse $stage $target -Force
} catch {
    Write-Error @"
Could not write to $Destination.

$($_.Exception.Message)

Either re-run this script from an elevated PowerShell, or install per-user:
    .\packaging\install.ps1 -Destination "`$env:USERPROFILE\OFX"
and then point Resolve at it:
    [Environment]::SetEnvironmentVariable('OFX_PLUGIN_PATH', "`$env:USERPROFILE\OFX", 'User')
"@
    exit 1
}

Write-Host ""
Write-Host "Installed to $target" -ForegroundColor Green
Write-Host "Restart DaVinci Resolve; the effect appears in the OpenFX library under 'Restframe'."

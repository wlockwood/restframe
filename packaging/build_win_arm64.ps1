<#
.SYNOPSIS
    Build Restframe GUI and CLI for Windows ARM64 and stage optional ONNX Runtime DLLs.

.DESCRIPTION
    Compiles `restframe-gui.exe` and `restframe-cli.exe` for `aarch64-pc-windows-msvc`
    (with default `ml` support enabled) and copies them into `-OutDir`.
    Optionally copies an extracted ONNX Runtime directory (`-RuntimeDir`) or
    extracts ARM64 native DLLs from NuGet `.nupkg` archives (`-Nupkg`).

.PARAMETER OutDir
    Staging directory for the Windows ARM64 binaries and runtime DLLs.
    Defaults to `<repo>\target\win-arm64`.

.PARAMETER RuntimeDir
    Optional folder containing extracted Windows ARM64 ONNX Runtime DLLs
    (QNN or DirectML) to copy next to the executables.

.PARAMETER Nupkg
    Optional NuGet `.nupkg` archive paths (for example
    `Microsoft.ML.OnnxRuntime.QNN.*.nupkg`,
    `Microsoft.ML.OnnxRuntime.DirectML.*.nupkg`, or
    `Microsoft.AI.DirectML.*.nupkg`). Extracts files under
    `runtimes/win-arm64/native/` and `bin/arm64-win/` into `-OutDir`.

.PARAMETER SkipBuild
    Stage from an existing `target\aarch64-pc-windows-msvc\release` build.

.EXAMPLE
    .\packaging\build_win_arm64.ps1

.EXAMPLE
    .\packaging\build_win_arm64.ps1 -Nupkg Microsoft.ML.OnnxRuntime.QNN.1.24.2.nupkg

.EXAMPLE
    .\packaging\build_win_arm64.ps1 -Nupkg Microsoft.ML.OnnxRuntime.DirectML.1.24.2.nupkg,Microsoft.AI.DirectML.1.15.4.nupkg
#>
[CmdletBinding()]
param(
    [string]$OutDir = '',
    [string]$RuntimeDir = '',
    [string[]]$Nupkg = @(),
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'private_paths.ps1')
$targetTriple = 'aarch64-pc-windows-msvc'
if (-not $OutDir) {
    $OutDir = Join-Path $root 'target\win-arm64'
}
# .NET resolves a relative path against the folder PowerShell was started in.
$OutDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)

$installedTargets = rustup target list --installed
if ($LASTEXITCODE -ne 0) {
    throw "Failed to run 'rustup target list --installed'"
}
if ($installedTargets -notcontains $targetTriple) {
    throw "Rust target '$targetTriple' is not installed. Run: rustup target add $targetTriple"
}

if (-not $SkipBuild) {
    Write-Host "Building Restframe GUI and CLI for $targetTriple..." -ForegroundColor Cyan
    Push-Location $root
    try {
        Invoke-PrivateBuild $root { cargo build --release --target $targetTriple --features gui --bin restframe-gui --bin restframe-cli }
        if ($LASTEXITCODE -ne 0) {
            if ($env:PROCESSOR_ARCHITECTURE -ne 'ARM64') {
                Write-Warning "When cross-compiling from x64, install the Visual Studio component: 'MSVC v143 - VS 2022 C++ ARM64/ARM64EC build tools' (or the matching ARM64 build tools for your VS version)."
            }
            throw "cargo build failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
}

$binSrc = Join-Path $root "target\$targetTriple\release"
$guiExe = Join-Path $binSrc 'restframe-gui.exe'
$cliExe = Join-Path $binSrc 'restframe-cli.exe'
foreach ($exe in @($guiExe, $cliExe)) {
    if (-not (Test-Path $exe)) {
        throw "Not found: $exe (build first, or drop -SkipBuild)"
    }
    Assert-NoPrivatePaths $exe $root
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Copy-Item -Path $guiExe, $cliExe -Destination $OutDir -Force
Write-Host "Staged executables in $OutDir" -ForegroundColor Green

if ($RuntimeDir) {
    if (-not (Test-Path $RuntimeDir -PathType Container)) {
        throw "RuntimeDir not found: $RuntimeDir"
    }
    Copy-Item -Path (Join-Path $RuntimeDir '*') -Destination $OutDir -Recurse -Force
    Write-Host "Copied runtime files from $RuntimeDir" -ForegroundColor Green
}

if ($Nupkg.Count -gt 0) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $prefixes = @(
        'runtimes/win-arm64/native/',
        'bin/arm64-win/'
    )
    foreach ($pkg in $Nupkg) {
        $resolvedPkg = (Resolve-Path $pkg).Path
        Write-Host "Extracting ARM64 native files from $resolvedPkg..." -ForegroundColor Cyan
        $zip = [System.IO.Compression.ZipFile]::OpenRead($resolvedPkg)
        try {
            $extracted = 0
            foreach ($entry in $zip.Entries) {
                $norm = $entry.FullName -replace '\\', '/'
                if ($norm.EndsWith('/')) { continue }
                $matched = $false
                foreach ($prefix in $prefixes) {
                    if ($norm.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                        $rel = $norm.Substring($prefix.Length)
                        if ($rel) {
                            $destPath = Join-Path $OutDir ($rel -replace '/', '\')
                            $destDir = Split-Path -Parent $destPath
                            New-Item -ItemType Directory -Force -Path $destDir | Out-Null
                            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $destPath, $true)
                            $extracted++
                        }
                        $matched = $true
                        break
                    }
                }
                if ($matched) { continue }
            }
            if ($extracted -eq 0) {
                Write-Warning "No ARM64 native files found under runtimes/win-arm64/native/ or bin/arm64-win/ in $resolvedPkg"
            } else {
                Write-Host "  + Extracted $extracted file(s)" -ForegroundColor Gray
            }
        } finally {
            $zip.Dispose()
        }
    }
}

Write-Host ""
Write-Host "Windows ARM64 bundle staged at: $OutDir" -ForegroundColor Green
Write-Host "Next steps on a Windows ARM64 machine:"
Write-Host "Restframe downloads DirectML, ONNX Runtime and the AI models by itself. To use others:"
Write-Host "  1. Place Windows ARM64 ONNX Runtime DLLs in $OutDir (or set ORT_DYLIB_PATH):"
Write-Host "     - Qualcomm Snapdragon NPU/GPU (QNN): onnxruntime.dll, QnnHtp.dll, QnnGpu.dll, QnnSystem.dll, QnnHtpPrepare.dll, QnnHtpV*"
Write-Host "     - DirectML (DX12 GPU): onnxruntime.dll + DirectML.dll"
Write-Host "  2. Put your own disk.onnx, lightglue_disk.onnx, and modnet.onnx in %LOCALAPPDATA%\restframe\models (or pass --ml-models-dir / RESTFRAME_MODELS_DIR)."
Write-Host "  3. Optional: set RESTFRAME_ML_DEVICE to auto, npu, gpu, qnn, qnn-gpu, directml, directml-npu, or cpu."

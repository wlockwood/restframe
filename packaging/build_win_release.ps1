<#
.SYNOPSIS
    Build one zip that runs Restframe on both x64 and Arm64 Windows.

.DESCRIPTION
    Compiles `restframe-gui.exe` and `restframe-cli.exe` for both processors and
    packs them with a launcher that starts the right one. The Visual C++ runtime
    is linked in, so the other computer does not need it installed.
    FFmpeg is not included. ONNX Runtime and the ML models are included if you name them.

.PARAMETER OutDir
    Where to write the zip and its unpacked folder.
    Defaults to `<repo>\target\windows-release`.

.PARAMETER ModelsDir
    Folder with superpoint.onnx, lightglue_sp.onnx and modnet.onnx to include.
    Needs `-Nupkg` too. The zip's name then ends in `-ml`. Check each model's
    license before you give such a zip to anybody else.

.PARAMETER Nupkg
    NuGet packages with ONNX Runtime for both processors:
    `Microsoft.ML.OnnxRuntime.DirectML.*.nupkg` and `Microsoft.AI.DirectML.*.nupkg`.

.EXAMPLE
    .\packaging\build_win_release.ps1

.EXAMPLE
    .\packaging\build_win_release.ps1 -ModelsDir "$env:LOCALAPPDATA\restframe\models" -Nupkg (Get-ChildItem .\nupkg\*.nupkg)
#>
[CmdletBinding()]
param(
    [string]$OutDir = '',
    [string]$ModelsDir = '',
    [string[]]$Nupkg = @()
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $OutDir) { $OutDir = Join-Path $root 'target\windows-release' }
# .NET resolves a relative path against the folder PowerShell was started in.
$OutDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)

# Folder in the zip, Rust target, and the machine type its programs must have.
$builds = @(
    @{ Folder = 'x64';   Target = 'x86_64-pc-windows-msvc';  Machine = 0x8664 }
    @{ Folder = 'arm64'; Target = 'aarch64-pc-windows-msvc'; Machine = 0xAA64 }
)
$programs = 'restframe-gui', 'restframe-cli'

$models = 'superpoint.onnx', 'lightglue_sp.onnx', 'modnet.onnx'
if ([bool]$ModelsDir -ne [bool]$Nupkg.Count) { throw 'Give both -ModelsDir and -Nupkg, or neither.' }
if ($ModelsDir) {
    foreach ($model in $models) {
        if (-not (Test-Path (Join-Path $ModelsDir $model))) { throw "Not found: $(Join-Path $ModelsDir $model)" }
    }
    $Nupkg = (Resolve-Path $Nupkg).Path
    # ONNX Runtime needs the Visual C++ runtime, which a clean computer lacks.
    $redist = @{}
    foreach ($build in $builds) {
        $redist[$build.Folder] = Get-ChildItem "${env:ProgramFiles}\Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\$($build.Folder)\Microsoft.VC*.CRT",
            "${env:ProgramFiles(x86)}\Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\$($build.Folder)\Microsoft.VC*.CRT" -Directory -ErrorAction SilentlyContinue |
            Sort-Object { [version]$_.Parent.Parent.Name } | Select-Object -Last 1
        if (-not $redist[$build.Folder]) { throw "No Visual C++ redistributable files for $($build.Folder). Add its C++ build tools in the Visual Studio Installer." }
    }
}

$installed = rustup target list --installed
foreach ($build in $builds) {
    if ($installed -notcontains $build.Target) {
        throw "Rust target '$($build.Target)' is not installed. Run: rustup target add $($build.Target)"
    }
}

function Assert-Machine([string]$Path, [int]$Expected) {
    $bytes = [IO.File]::ReadAllBytes($Path)
    $machine = [BitConverter]::ToUInt16($bytes, [BitConverter]::ToInt32($bytes, 0x3C) + 4)
    if ($machine -ne $Expected) { throw ('{0} is for machine type {1:X4}, not {2:X4}' -f $Path, $machine, $Expected) }
}

$manifest = Join-Path $root 'Cargo.toml'
$buildDir = Join-Path $OutDir 'build'
$flags = $env:RUSTFLAGS
$env:RUSTFLAGS = "$flags -C target-feature=+crt-static".Trim()
try {
    cargo build --release --manifest-path $manifest --target-dir $buildDir --features gui `
        --bin $programs[0] --bin $programs[1] --target $builds[0].Target --target $builds[1].Target
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE. Building for the other processor needs its C++ build tools from the Visual Studio Installer."
    }
} finally {
    $env:RUSTFLAGS = $flags
}

$version = (Select-String -Path $manifest -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
$name = "restframe-$version-windows$(if ($ModelsDir) { '-ml' })"
$stage = Join-Path $OutDir $name
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }

foreach ($build in $builds) {
    $folder = Join-Path $stage $build.Folder
    New-Item -ItemType Directory -Force $folder | Out-Null
    foreach ($program in $programs) {
        $exe = Join-Path $folder "$program.exe"
        Copy-Item (Join-Path $buildDir "$($build.Target)\release\$program.exe") $exe
        Assert-Machine $exe $build.Machine
    }
}
$extras = Join-Path $PSScriptRoot 'windows'
Copy-Item (Join-Path $extras 'Restframe.cmd') $stage
$notes = if ($ModelsDir) { 'ml.txt' } else { 'no-ml.txt' }
Get-Content (Join-Path $extras 'README.txt'), (Join-Path $extras $notes) | Set-Content (Join-Path $stage 'README.txt')

if ($ModelsDir) {
    Copy-Item (Join-Path $extras 'Restframe (AI on CPU).cmd'), (Join-Path $extras 'Check AI devices.cmd') $stage
    $folder = Join-Path $stage 'models'
    New-Item -ItemType Directory $folder | Out-Null
    foreach ($model in $models) { Copy-Item (Join-Path $ModelsDir $model) $folder }

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $licenses = Join-Path $stage 'licenses'
    foreach ($package in $Nupkg) {
        $notices = Join-Path $licenses ([IO.Path]::GetFileNameWithoutExtension($package))
        New-Item -ItemType Directory -Force $notices | Out-Null
        $archive = [IO.Compression.ZipFile]::OpenRead($package)
        try {
            foreach ($entry in $archive.Entries) {
                $to = switch -Regex ($entry.FullName) {
                    '^(runtimes/win-(x64|arm64)/native|bin/(x64|arm64)-win)/(onnxruntime|onnxruntime_providers_shared|DirectML)\.dll$' {
                        Join-Path $stage "$($Matches[2])$($Matches[3])"
                    }
                    '^(LICENSE|ThirdPartyNotices)[^/]*$' { $notices }
                }
                if ($to) { [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $to $entry.Name), $true) }
            }
        } finally {
            $archive.Dispose()
        }
    }
    foreach ($build in $builds) {
        $folder = Join-Path $stage $build.Folder
        Copy-Item (Join-Path $redist[$build.Folder] '*') $folder -Include 'msvcp140.dll', 'msvcp140_1.dll', 'vcruntime140.dll'
        # Only x64 code uses this one. The copy in the arm64 folder is for x64 as well.
        if ($build.Folder -eq 'x64') { Copy-Item (Join-Path $redist.x64 'vcruntime140_1.dll') $folder }
        foreach ($library in 'onnxruntime.dll', 'DirectML.dll', 'msvcp140.dll', 'msvcp140_1.dll', 'vcruntime140.dll') {
            if (-not (Test-Path (Join-Path $folder $library))) { throw "$library for $($build.Folder) is in none of the packages." }
        }
        foreach ($library in Get-ChildItem $folder -Filter *.dll) { Assert-Machine $library.FullName $build.Machine }
    }
}

$zip = Join-Path $OutDir "$name.zip"
Compress-Archive -Path $stage -DestinationPath $zip -Force
Write-Host "Release: $zip" -ForegroundColor Green

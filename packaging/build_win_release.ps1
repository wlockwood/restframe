<#
.SYNOPSIS
    Build the Windows downloads of Restframe, for x64 and Arm64.

.DESCRIPTION
    Compiles `restframe-gui.exe` and `restframe-cli.exe` for both processors and
    writes `restframe-windows-x64.zip` and `restframe-windows-arm64.zip`. The
    Visual C++ runtime is linked in, so the other computer does not need it
    installed. FFmpeg is not included.

    With `-ModelsDir` and `-Nupkg` it instead writes one zip with both versions,
    ONNX Runtime and the ML models, for use on your own computers.

    To publish a version, commit everything, run this in a fresh clone, then:
    gh release create v<version> restframe-windows-x64.zip restframe-windows-arm64.zip
    The website links to those two names in the latest release.

.PARAMETER OutDir
    Where to write the zips and their unpacked folders.
    Defaults to `<repo>\target\windows-release`.

.PARAMETER ModelsDir
    Folder with superpoint.onnx, lightglue_sp.onnx and modnet.onnx to include.
    Needs `-Nupkg` too. Do not publish that zip: SuperPoint's license allows
    only noncommercial research and does not let you pass it on.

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
. (Join-Path $PSScriptRoot 'private_paths.ps1')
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
Invoke-PrivateBuild $root -Flags '-C', 'target-feature=+crt-static' {
    cargo build --release --manifest-path $manifest --target-dir $buildDir --features gui `
        --bin $programs[0] --bin $programs[1] --target $builds[0].Target --target $builds[1].Target
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE. Building for the other processor needs its C++ build tools from the Visual Studio Installer."
    }
}

function Copy-Programs($Build, [string]$Folder) {
    New-Item -ItemType Directory -Force $Folder | Out-Null
    foreach ($program in $programs) {
        $exe = Join-Path $Folder "$program.exe"
        Copy-Item (Join-Path $buildDir "$($Build.Target)\release\$program.exe") $exe
        Assert-Machine $exe $Build.Machine
        Assert-NoPrivatePaths $exe $root
    }
}

# Windows line endings, whatever Git checked the files out with.
function Copy-Text([string]$Name, [string]$Folder, [string]$As = $Name) {
    $text = [IO.File]::ReadAllText((Join-Path $PSScriptRoot "windows\$Name")).Replace("`r`n", "`n")
    [IO.File]::WriteAllText((Join-Path $Folder $As), $text.Replace("`n", "`r`n"))
}

function New-Zip([string]$Stage, [string]$Name) {
    $zip = Join-Path $OutDir "$Name.zip"
    Compress-Archive -Path $Stage -DestinationPath $zip -Force
    Write-Host "Release: $zip" -ForegroundColor Green
}

$version = (Select-String -Path $manifest -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches[0].Groups[1].Value

if (-not $ModelsDir) {
    foreach ($build in $builds) {
        $stage = Join-Path $OutDir "Restframe $version ($($build.Folder))"
        if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
        Copy-Programs $build $stage
        Copy-Text 'README.txt' $stage
        Copy-Text 'Install FFmpeg.cmd' $stage
        $licenses = New-Item -ItemType Directory (Join-Path $stage 'licenses')
        & (Join-Path $PSScriptRoot 'third_party_licenses.ps1') -OutFile (Join-Path $licenses 'Packages.txt') -Target $build.Target
        Copy-Item (Join-Path (rustc --print sysroot) 'share\doc\rust\COPYRIGHT-library.html') (Join-Path $licenses 'Rust standard library.html')
        # No version in the name, so that a link to the latest release keeps working.
        New-Zip $stage "restframe-windows-$($build.Folder)"
    }
    return
}

$name = "restframe-$version-windows-ml"
$stage = Join-Path $OutDir $name
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
foreach ($build in $builds) { Copy-Programs $build (Join-Path $stage $build.Folder) }
Copy-Text 'README-ml.txt' $stage 'README.txt'
foreach ($launcher in 'Restframe.cmd', 'Restframe (AI on CPU).cmd', 'Check AI devices.cmd') { Copy-Text $launcher $stage }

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

New-Zip $stage $name

<#
.SYNOPSIS
    Build the Windows downloads of Restframe, for x64 and Arm64.

.DESCRIPTION
    Compiles `restframe-gui.exe` and `restframe-cli.exe` for both processors and
    writes `restframe-windows-x64.zip` and `restframe-windows-arm64.zip`. The
    Visual C++ runtime comes with them, so the other computer does not need it
    installed. FFmpeg is not included. Restframe downloads its AI models itself.

    With `-ModelsDir` and `-Nupkg` it also writes `restframe-windows-x64-ai.zip`
    and `restframe-windows-arm64-ai.zip`, which add ONNX Runtime and the AI models,
    for computers without internet access.

    To publish a version, commit everything, run this in a fresh clone, then:
    gh release create v<version> (Get-Item restframe-windows-*.zip)
    The website links to those names in the latest release.

.PARAMETER OutDir
    Where to write the zips and their unpacked folders.
    Defaults to `<repo>\target\windows-release`.

.PARAMETER ModelsDir
    Folder with the files that `restframe-cli --ml-download` gets. Needs
    `-Nupkg` too. SuperPoint is never included, because its license does not let you
    pass it on.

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

# The same files as in src/engine/downloads.rs. windows/AI-models-license.txt describes these exact files.
$models = [ordered]@{
    'disk.onnx'           = 'f02f18e254bd52d978981c715a4e7961f15afaa23290379b9b357f6745df12c4'
    'lightglue_disk.onnx' = '2528772049c4d745102a389cb87ad0326d30bb3f4dbdf6520fee4fa04786e029'
    'modnet.onnx'         = '07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9'
}
if ([bool]$ModelsDir -ne [bool]$Nupkg.Count) { throw 'Give both -ModelsDir and -Nupkg, or neither.' }
if ($ModelsDir) {
    foreach ($model in $models.Keys) {
        $path = Join-Path $ModelsDir $model
        if ((Get-FileHash $path).Hash -ne $models[$model]) { throw "$path is not the file that restframe-cli --ml-download gets." }
    }
    $Nupkg = (Resolve-Path $Nupkg).Path
}
# ONNX Runtime needs the Visual C++ runtime, which a clean computer lacks.
$redist = @{}
foreach ($build in $builds) {
    $redist[$build.Folder] = Get-ChildItem "${env:ProgramFiles}\Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\$($build.Folder)\Microsoft.VC*.CRT",
        "${env:ProgramFiles(x86)}\Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\$($build.Folder)\Microsoft.VC*.CRT" -Directory -ErrorAction SilentlyContinue |
        Sort-Object { [version]$_.Parent.Parent.Name } | Select-Object -Last 1
    if (-not $redist[$build.Folder]) { throw "No Visual C++ redistributable files for $($build.Folder). Add its C++ build tools in the Visual Studio Installer." }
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
Invoke-PrivateBuild $root, $buildDir -Flags '-C', 'target-feature=+crt-static' {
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
        Assert-NoPrivatePaths $exe $root, $buildDir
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

function Assert-Libraries([string]$Folder, $Build, [string[]]$Names) {
    foreach ($name in $Names) {
        if (-not (Test-Path (Join-Path $Folder $name))) { throw "$name for $($Build.Folder) is missing." }
    }
    foreach ($library in Get-ChildItem $Folder -Filter *.dll) { Assert-Machine $library.FullName $Build.Machine }
}

# Everything both downloads have. Returns the folder.
function New-Stage($Build, [string]$Readme, [string]$Note = '') {
    $stage = Join-Path $OutDir "Restframe $version ($($Build.Folder)$Note)"
    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    Copy-Programs $Build $stage
    $arch = $Build.Folder
    Copy-Item (Join-Path $redist[$arch] '*') $stage -Include 'msvcp140.dll', 'msvcp140_1.dll', 'vcruntime140.dll'
    # Only x64 code uses this one. The copy in the arm64 folder is for x64 as well.
    if ($arch -eq 'x64') { Copy-Item (Join-Path $redist.x64 'vcruntime140_1.dll') $stage }
    Assert-Libraries $stage $Build 'msvcp140.dll', 'msvcp140_1.dll', 'vcruntime140.dll'
    Copy-Text $Readme $stage 'README.txt'
    foreach ($script in 'Install FFmpeg.cmd', 'Restframe (AI on CPU).cmd', 'Check AI devices.cmd') { Copy-Text $script $stage }
    $licenses = New-Item -ItemType Directory (Join-Path $stage 'licenses')
    & (Join-Path $PSScriptRoot 'third_party_licenses.ps1') -OutFile (Join-Path $licenses 'Packages.txt') -Target $Build.Target
    Copy-Item (Join-Path (rustc --print sysroot) 'share\doc\rust\COPYRIGHT-library.html') (Join-Path $licenses 'Rust standard library.html')
    $stage
}

# No version in the names, so that links to the latest release keep working.
foreach ($build in $builds) { New-Zip (New-Stage $build 'README.txt') "restframe-windows-$($build.Folder)" }
if (-not $ModelsDir) { return }

Add-Type -AssemblyName System.IO.Compression.FileSystem
foreach ($build in $builds) {
    $arch = $build.Folder
    $stage = New-Stage $build 'README-ai.txt' ', with AI'
    $licenses = Join-Path $stage 'licenses'
    Copy-Text 'AI-models-license.txt' $licenses 'AI models.txt'
    $folder = New-Item -ItemType Directory (Join-Path $stage 'models')
    foreach ($model in $models.Keys) { Copy-Item (Join-Path $ModelsDir $model) $folder }

    foreach ($package in $Nupkg) {
        $notices = New-Item -ItemType Directory (Join-Path $licenses ([IO.Path]::GetFileNameWithoutExtension($package)))
        $archive = [IO.Compression.ZipFile]::OpenRead($package)
        try {
            foreach ($entry in $archive.Entries) {
                $to = switch -Regex ($entry.FullName) {
                    "^(runtimes/win-$arch/native|bin/$arch-win)/(onnxruntime|onnxruntime_providers_shared|DirectML)\.dll$" { $stage }
                    '^(LICENSE|ThirdPartyNotices)[^/]*$' { $notices }
                }
                if ($to) { [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $to $entry.Name), $true) }
            }
        } finally {
            $archive.Dispose()
        }
    }
    Assert-Libraries $stage $build 'onnxruntime.dll', 'DirectML.dll'
    New-Zip $stage "restframe-windows-$arch-ai"
}

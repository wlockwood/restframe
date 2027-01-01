<#
.SYNOPSIS
    Writes the license texts of everything compiled into Restframe to one file.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutFile,
    [Parameter(Mandatory)][string]$Target
)

$ErrorActionPreference = 'Stop'
$manifest = Join-Path (Split-Path -Parent $PSScriptRoot) 'Cargo.toml'
$metadata = cargo metadata --format-version 1 --features gui --filter-platform $Target --manifest-path $manifest | Out-String
if ($LASTEXITCODE -ne 0) { throw "cargo metadata failed with exit code $LASTEXITCODE" }
$packages = ($metadata | ConvertFrom-Json).packages | Where-Object source | Sort-Object name, version

$texts = [ordered]@{}  # license text -> the packages that use it
$list = foreach ($package in $packages) {
    $name = "$($package.name) $($package.version)"
    $folder = Split-Path -Parent $package.manifest_path
    $files = @(Get-ChildItem $folder -File | Where-Object Name -Match '^(licen[sc]e|copying|notice|unlicense|copyright)')
    # egui's fonts have licenses of their own.
    $files += @(Get-ChildItem (Join-Path $folder 'fonts') -Filter *.txt -File -ErrorAction SilentlyContinue)
    foreach ($file in $files) {
        $text = [IO.File]::ReadAllText($file.FullName).Replace("`r`n", "`n").Trim()
        if (-not $texts.Contains($text)) { $texts[$text] = [Collections.Generic.List[string]]::new() }
        if (-not $texts[$text].Contains($name)) { $texts[$text].Add($name) }
    }
    "$name ($($package.license)) $($package.repository)".Trim()
}

$rule = '=' * 78
$out = @('Restframe contains the following open-source packages. Their license texts follow.', '') + $list
foreach ($text in $texts.Keys) { $out += '', $rule, "Used by: $($texts[$text] -join ', ')", $rule, '', $text }
[IO.File]::WriteAllText($OutFile, (($out -join "`n") + "`n").Replace("`n", "`r`n"))

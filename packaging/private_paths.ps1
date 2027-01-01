<#
.SYNOPSIS
    Keeps this computer's folder names, and so your user name, out of built programs.

.DESCRIPTION
    Rust stores the path of each source file in the programs it builds. Load this
    with `. .\private_paths.ps1`, build inside `Invoke-PrivateBuild`, and pass
    each finished program to `Assert-NoPrivatePaths`. `$Root` is the source
    folder, and the build folder too if that can be somewhere else.
#>

function Get-PrivateFolders([string[]]$Root) {
    # When several match, the compiler uses the last one.
    $folders = [ordered]@{
        $env:USERPROFILE = 'home'
        $(if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $env:USERPROFILE '.rustup' }) = 'rustup'
        $(if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }) = 'cargo'
    }
    foreach ($folder in $Root) { $folders[$folder] = 'restframe' }
    $folders
}

# Runs $Build with compiler flags that replace private folders. $Flags are extra compiler flags.
function Invoke-PrivateBuild([string[]]$Root, [scriptblock]$Build, [string[]]$Flags = @()) {
    $encoded = $env:CARGO_ENCODED_RUSTFLAGS
    $all = if ($encoded) { $encoded -split [char]0x1f } else { "$env:RUSTFLAGS" -split '\s+' | Where-Object { $_ } }
    $folders = Get-PrivateFolders $Root
    $remap = foreach ($folder in $folders.Keys) { "--remap-path-prefix=$folder=$($folders[$folder])" }
    # Unlike RUSTFLAGS, this may hold paths with spaces.
    $env:CARGO_ENCODED_RUSTFLAGS = (@($all) + $Flags + $remap | Where-Object { $_ }) -join [char]0x1f
    try { & $Build } finally { $env:CARGO_ENCODED_RUSTFLAGS = $encoded }
}

function Assert-NoPrivatePaths([string]$Path, [string[]]$Root) {
    $text = [Text.Encoding]::GetEncoding(28591).GetString([IO.File]::ReadAllBytes($Path))
    $user = Split-Path -Leaf $env:USERPROFILE
    foreach ($private in @((Get-PrivateFolders $Root).Keys) + "\Users\$user") {
        foreach ($form in $private, $private.Replace('\', '/'), $private.Replace('\', '\\')) {
            # Windows programs also store text with two bytes per letter.
            foreach ($bytes in [Text.Encoding]::UTF8.GetBytes($form), [Text.Encoding]::Unicode.GetBytes($form)) {
                $find = [Text.Encoding]::GetEncoding(28591).GetString($bytes)
                if ($text.IndexOf($find, [StringComparison]::OrdinalIgnoreCase) -ge 0) { throw "$Path contains the private path $form" }
            }
        }
    }
}

# Fetch the CUDA toolkit pieces the engine build needs (NVIDIA redist zips, no driver, no installer) and merge them
# into one toolkit directory (bin, include, lib\x64, nvvm, ...). Versions and hashes: pins.env.
# Usage: pwsh packaging/windows/fetch_cuda.ps1 -Dest C:\cuda [-Platform windows-x86_64] [-Components a,b] [-Cache dir]
param(
    [Parameter(Mandatory = $true)][string]$Dest,
    [string]$Platform = "windows-x86_64",
    [string]$Components = "",
    [string]$Cache = ""
)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
$pins = Read-Pins (Join-Path $PSScriptRoot "pins.env")
$ver = $pins.CUDA_VERSION
$base = "https://developer.download.nvidia.com/compute/cuda/redist"
if (-not $Cache) { $Cache = Join-Path ([IO.Path]::GetTempPath()) "qe-cuda-dl" }
New-Item -ItemType Directory -Force -Path $Cache, $Dest | Out-Null

$manifest = Join-Path $Cache "redistrib_$ver.json"
Get-Checked "$base/redistrib_$ver.json" $manifest $pins.CUDA_REDIST_SHA256
$m = Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json

$list = if ($Components) { $Components } else { $pins.CUDA_COMPONENTS }
foreach ($c in ($list -split ',' | Where-Object { $_ })) {
    $entry = $m.$c
    if (-not $entry) { throw "CUDA $ver has no component '$c'" }
    $p = $entry.$Platform
    if (-not $p) { throw "component '$c' has no $Platform build" }
    $zip = Join-Path $Cache (Split-Path -Leaf $p.relative_path)
    Get-Checked "$base/$($p.relative_path)" $zip $p.sha256
    # each zip holds one top directory (<component>-<platform>-<version>-archive); merge its contents into $Dest
    $tmp = Join-Path $Cache ("x_" + [IO.Path]::GetFileNameWithoutExtension($zip))
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
    Expand-Archive -LiteralPath $zip -DestinationPath $tmp
    foreach ($top in Get-ChildItem -LiteralPath $tmp -Directory) {
        Copy-Item -Path (Join-Path $top.FullName "*") -Destination $Dest -Recurse -Force
    }
    Remove-Item -LiteralPath $tmp -Recurse -Force
    Write-Host ("  {0,-20} {1}" -f $c, $entry.version)
}
Write-Host "CUDA $ver toolkit pieces in $Dest"

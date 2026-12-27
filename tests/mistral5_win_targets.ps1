# Run in a Windows x64 developer shell with nvcc, Ninja and CMake on PATH.
# Use a new directory. Configures only, no GPU or checkpoint needed.
param([Parameter(Mandatory = $true)][string]$Build)
$ErrorActionPreference = "Stop"
$src = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (Test-Path -LiteralPath $Build) { throw "use an empty new build path" }
foreach ($mode in "default", "ON", "OFF") {
    $flags = @("-DCMAKE_CUDA_ARCHITECTURES=86")
    if ($mode -ne "default") { $flags += "-DQE_BUILD_M5_ONE=$mode" }
    & cmake -S $src -B $Build -G Ninja @flags
    if ($LASTEXITCODE) { throw "configure failed" }
    $targets = & ninja -C $Build -t targets all
    if ($LASTEXITCODE) { throw "target listing failed" }
    foreach ($name in "qmistral5", "qmistral5_2", "qmistral5_4", "qmistral5_1") {
        $want = $name -ne "qmistral5_1" -or $mode -eq "ON"
        $found = [bool]($targets -match "^$name[.]dll:")
        if ($found -ne $want) { throw "unexpected target selection for $name in $mode" }
    }
}

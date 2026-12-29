# Run in a Windows x64 developer shell with nvcc, Ninja and CMake on PATH.
# Use a new directory. Configures only, no GPU or checkpoint needed: Mistral 5 Nano is one library for every number of cards.
param([Parameter(Mandatory = $true)][string]$Build)
$ErrorActionPreference = "Stop"
$src = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (Test-Path -LiteralPath $Build) { throw "use an empty new build path" }
& cmake -S $src -B $Build -G Ninja "-DCMAKE_CUDA_ARCHITECTURES=86"
if ($LASTEXITCODE) { throw "configure failed" }
$found = & ninja -C $Build -t targets all | Select-String "^qmistral5[^.:]*[.]dll:"
if ($LASTEXITCODE) { throw "target listing failed" }
if (@($found).Count -ne 1 -or "$found" -notmatch "^qmistral5[.]dll:") { throw "expected qmistral5.dll alone, got: $found" }

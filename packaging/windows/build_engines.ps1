# Build the Windows engine DLLs (qflash.dll Flash-Next, qflash_q35.dll Qwen4, qengine.dll 27B, qmistral5.dll /
# qmistral5_2.dll / qmistral5_4.dll Mistral 5 Nano on 3 / 2 / 4 cards, qglimmer.dll Muse Glimmer 1.5: pins.env ENGINE_TARGETS) with MSVC + nvcc and Ninja, and collect them
# with cudart64_13.dll and qe_build.txt into one directory (the package's build\).
# Runs on Windows (the GitHub windows runner or a local machine with VS 2022 Build Tools / VS).
# Usage: pwsh packaging/windows/build_engines.ps1 -Cuda C:\cuda -Out out\engine [-Src .] [-Build build-win]
#        [-Archs "86;89;120"] [-VcvarsVer 14.44] [-AllowUnsupportedCompiler] [-MistralOneOnly]
param(
    [Parameter(Mandatory = $true)][string]$Cuda,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Src = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path,
    [string]$Build = "",
    [string]$Archs = "",
    [string]$VcvarsVer = "",
    [switch]$AllowUnsupportedCompiler,
    [switch]$MistralOneOnly
)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
$pins = Read-Pins (Join-Path $PSScriptRoot "pins.env")
if (-not $Archs) { $Archs = $pins.CUDA_ARCHS }
if (-not $Build) { $Build = Join-Path $Src "build-win" }
$targets = $pins.ENGINE_TARGETS -split ','
$m5One = "OFF"  # reset a reused CMake cache on a normal build
if ($MistralOneOnly) {
    $targets = @("qmistral5_1")
    $m5One = "ON"
}

# ---- MSVC x64 environment: run vcvars64.bat once and import its variables into this process
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $vswhere)) { throw "vswhere.exe not found: install Visual Studio 2022 or its Build Tools" }
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "no Visual Studio with the x64 C++ tools found" }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
$vcarg = if ($VcvarsVer) { "-vcvars_ver=$VcvarsVer" } else { "" }
Write-Host "MSVC: $vcvars $vcarg"
# (through a small .cmd file: no quoting of a path with spaces on the cmd.exe command line)
$envCmd = Join-Path ([IO.Path]::GetTempPath()) "qe-vcvars-env.cmd"
Set-Content -LiteralPath $envCmd -Encoding ascii -Value "@call `"$vcvars`" $vcarg >nul`r`n@if errorlevel 1 exit /b 1`r`n@set"
$vcEnv = & cmd.exe /d /c $envCmd
if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat failed" }
foreach ($line in $vcEnv) {
    if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2]) }
}
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw "cl.exe not on PATH after vcvars64.bat" }

# ---- CUDA from the redist directory (fetch_cuda.ps1)
$nvcc = Join-Path $Cuda "bin\nvcc.exe"
if (-not (Test-Path -LiteralPath $nvcc)) { throw "nvcc.exe not found under $Cuda\bin (run fetch_cuda.ps1 first)" }
$env:CUDA_PATH = $Cuda
$env:PATH = "$Cuda\bin;$Cuda\bin\x64;$env:PATH"
& $nvcc --version
& cl.exe 2>&1 | Select-Object -First 1

# ---- configure + build only the engine libraries
$cudaFlags = if ($AllowUnsupportedCompiler) { "-allow-unsupported-compiler" } else { "" }
$cmakeArgs = @("-S", $Src, "-B", $Build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DQE_BUILD_M5_ONE=$m5One",
    "-DCMAKE_CUDA_ARCHITECTURES=$Archs", "-DCMAKE_CUDA_COMPILER=$($nvcc -replace '\\', '/')",
    "-DCUDAToolkit_ROOT=$($Cuda -replace '\\', '/')")
if ($cudaFlags) { $cmakeArgs += "-DCMAKE_CUDA_FLAGS=$cudaFlags" }
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed" }
& cmake --build $Build --target @targets "--" "-k" "0"   # after an error the rest is built too: one run shows every error
if ($LASTEXITCODE -ne 0) { throw "engine build failed" }

# ---- collect: the DLLs, cudart next to them (ctypes does not search PATH for a DLL's dependencies), the build id
New-Item -ItemType Directory -Force -Path $Out | Out-Null
foreach ($t in $targets) {
    $dll = Join-Path $Build "$t.dll"
    if (-not (Test-Path -LiteralPath $dll)) { throw "missing $dll" }
    Copy-Item -LiteralPath $dll -Destination $Out -Force
}
$cudart = Get-ChildItem -LiteralPath $Cuda -Recurse -Filter "cudart64_*.dll" | Select-Object -First 1
if (-not $cudart) { throw "cudart64_*.dll not found under $Cuda" }
Copy-Item -LiteralPath $cudart.FullName -Destination $Out -Force
Copy-Item -LiteralPath (Join-Path $Build "qe_build.txt") -Destination $Out -Force
# the driver's own DLLs (nvml.dll, nvcuda.dll) must never be shipped
foreach ($bad in "nvml.dll", "nvcuda.dll") {
    if (Test-Path -LiteralPath (Join-Path $Out $bad)) { throw "$bad must not be in the package" }
}
Get-ChildItem -LiteralPath $Out | Format-Table Name, Length -AutoSize | Out-String | Write-Host

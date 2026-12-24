# Checks of the PowerShell parts without a GPU (pwsh on Linux or Windows): the scripts parse, the nvidia-smi header's CUDA
# version is read in the old ("CUDA Version") and the new ("CUDA UMD Version") layout by the launcher and the installer's
# GPU page, and the launcher's RAM warning keeps the panel's 1.5 GB of slack.
# Usage: pwsh packaging/windows/panel_tests/launcher_check.ps1 [-Work dir]
# Prints PASS / FAIL per check and 'N of M passed'; exit 1 on any failure.
param([string]$Work = "")
$ErrorActionPreference = "Stop"
Set-StrictMode -Version 2
$here = $PSScriptRoot
$win = Join-Path $here ".."
$launcher = Join-Path $win "payload/launcher/qengine.ps1"
$gpucheck = Join-Path $win "installer_gpucheck.ps1"
if (-not $Work) { $Work = Join-Path ([IO.Path]::GetTempPath()) "qe-launcher-check" }
if (Test-Path -LiteralPath $Work) { Remove-Item -LiteralPath $Work -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Work | Out-Null
$script:n = 0; $script:passed = 0
function Check([bool]$cond, [string]$what) {
    $script:n++
    if ($cond) { $script:passed++; Write-Host "  PASS  $what" } else { Write-Host "  FAIL  $what" }
}
$onWin = [Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT

Write-Host "== syntax"
$ps1 = @(Get-ChildItem -LiteralPath $win -Recurse -Filter "*.ps1" | Sort-Object FullName)
foreach ($f in $ps1) {
    $tok = $null; $err = $null
    [System.Management.Automation.Language.Parser]::ParseFile($f.FullName, [ref]$tok, [ref]$err) | Out-Null
    Check ($err.Count -eq 0) ("parses: {0}{1}" -f $f.Name, $(if ($err.Count) { " ($($err[0].Message) line $($err[0].Extent.StartLineNumber))" } else { "" }))
}

# a stand-in nvidia-smi: no argument -> the header, any argument -> the card rows
function New-FakeSmi([string]$name, [string]$header, [string]$rows) {
    $d = Join-Path $Work $name
    New-Item -ItemType Directory -Force -Path $d | Out-Null
    Set-Content -LiteralPath (Join-Path $d "header.txt") -Value $header
    Set-Content -LiteralPath (Join-Path $d "rows.txt") -Value $rows
    if ($onWin) {
        $smi = Join-Path $d "nvidia-smi.cmd"
        Set-Content -LiteralPath $smi -Encoding ascii -Value "@echo off`r`nif `"%~1`"==`"`" (type `"%~dp0header.txt`") else (type `"%~dp0rows.txt`")"
    } else {
        $smi = Join-Path $d "nvidia-smi"
        Set-Content -LiteralPath $smi -Value "#!/bin/sh`nd=`$(dirname `"`$0`")`nif [ -z `"`$1`" ]; then cat `"`$d/header.txt`"; else cat `"`$d/rows.txt`"; fi"
        & chmod +x $smi
    }
    return $smi
}

# nvidia-smi headers: new layout = real output of driver 615.71.09 (Linux) and of driver 621.47 (Windows, issue #114);
# old layout = the one drivers printed before the KMD / UMD names ("Driver Version", "CUDA Version")
$sep = "+-----------------------------------------------------------------------------------------+"
$cases = @(
    @{ name = "old-13.1"; drv = "591.86"; want = "13.1"
       hdr = "$sep`n| NVIDIA-SMI 591.86                 Driver Version: 591.86         CUDA Version: 13.1     |`n$sep" },
    @{ name = "old-12.3"; drv = "546.33"; want = "12.3"
       hdr = "$sep`n| NVIDIA-SMI 546.33                 Driver Version: 546.33         CUDA Version: 12.3     |`n$sep" },
    @{ name = "umd-615"; drv = "615.71.09"; want = "13.4"
       hdr = "$sep`n| NVIDIA-SMI 615.71.09              KMD Version: 615.71.09     CUDA UMD Version: 13.4     |`n$sep" },
    @{ name = "umd-621"; drv = "621.47"; want = "13.5"
       hdr = "$sep`n| NVIDIA-SMI 621.47                 KMD Version: 621.47        CUDA UMD Version: 13.5     |`n$sep" },
    @{ name = "none"; drv = "621.47"; want = ""
       hdr = "$sep`n| NVIDIA-SMI 621.47                 KMD Version: 621.47                                     |`n$sep" }
)

Write-Host "== launcher: qengine check reads the driver's CUDA version"
$env:LOCALAPPDATA = Join-Path $Work "localappdata"
foreach ($c in $cases) {
    $env:QE_NVIDIA_SMI = New-FakeSmi ("smi-" + $c.name) $c.hdr "00000000:01:00.0, NVIDIA GeForce RTX 3060, 12288, Disabled, $($c.drv)"
    $out = (& pwsh -NoProfile -File $launcher check 2>&1 6>&1 | Out-String)
    if ($c.want -eq "") {
        Check ($out -match "could not read its CUDA version") "$($c.name): no CUDA version -> 'could not read' warning"
    } elseif ([version]$c.want -lt [version]"13.1") {
        Check ($out -match [regex]::Escape("supports CUDA $($c.want); QEngine needs CUDA 13.1")) "$($c.name): CUDA $($c.want) -> driver too old"
    } else {
        Check (($out -match [regex]::Escape("[ok]   driver $($c.drv) (CUDA $($c.want))")) -and -not ($out -match "could not read")) "$($c.name): [ok] driver $($c.drv) (CUDA $($c.want))"
    }
}

Write-Host "== installer GPU page reads the driver's CUDA version"
$env:QE_GPU_NAMES = "NVIDIA GeForce RTX 3060"
foreach ($c in $cases) {
    $env:QE_NVIDIA_SMI = Join-Path (Join-Path $Work ("smi-" + $c.name)) $(if ($onWin) { "nvidia-smi.cmd" } else { "nvidia-smi" })
    Set-Content -LiteralPath (Join-Path (Split-Path $env:QE_NVIDIA_SMI) "rows.txt") -Value "NVIDIA GeForce RTX 3060, 12288, 8.6"
    $out = (& pwsh -NoProfile -File $gpucheck 2>&1 | Out-String).Trim()
    if ($c.want -eq "") { $ok = $out -match "^WARN\|.*could not be read" }
    elseif ([version]$c.want -lt [version]"13.1") { $ok = $out -match "^WARN\|.*supports CUDA $([regex]::Escape($c.want))" }
    else { $ok = $out -match "^OK  \|.*driver for CUDA $([regex]::Escape($c.want))" }
    Check $ok "$($c.name): $out"
}
Remove-Item Env:QE_GPU_NAMES, Env:QE_NVIDIA_SMI

Write-Host "== launcher: config for 3 cards with a display card, Mistral 5 (params.json + tekken.json)"
$env:QE_NVIDIA_SMI = New-FakeSmi "smi-3x" "$sep`n| NVIDIA-SMI 610.88   KMD Version: 610.88   CUDA UMD Version: 13.4 |`n$sep" (@(
    "00000000:41:00.0, NVIDIA GeForce RTX 3090, 24576, Disabled, 610.88", "00000000:81:00.0, NVIDIA GeForce RTX 3090, 24576, Enabled, 610.88",
    "00000000:82:00.0, NVIDIA GeForce RTX 3090, 24576, Disabled, 610.88") -join "`n")
$mdir = Join-Path $Work "models"
$m5 = Join-Path $mdir "Mistral-5-Nano"
New-Item -ItemType Directory -Force -Path $m5 | Out-Null
Set-Content -LiteralPath (Join-Path $m5 "params.json") -Value "{}"
$out = (& pwsh -NoProfile -File $launcher config -ModelsDir $mdir -Listen "127.0.0.1:19293" 2>&1 6>&1 | Out-String)
Check ($out -match "Mistral 5 Nano: not found") "params.json alone is not the model"
Set-Content -LiteralPath (Join-Path $m5 "tekken.json") -Value "{}"
$cfgFile = Join-Path $env:LOCALAPPDATA "QEngine/config.yaml"
function Get-Profile([string]$name) {   # the lines of one profile of the generated config
    $t = Get-Content -LiteralPath $cfgFile -Raw
    if ($t -match "(?ms)^  $([regex]::Escape($name)):\r?\n(.*?)(?=^  \S|\z)") { return $Matches[1] }
    return ""
}
$out = (& pwsh -NoProfile -File $launcher config 2>&1 6>&1 | Out-String)
$p2 = Get-Profile "qe-m5-2c-262k"
Check ($out -match "\[ok\]\s+Mistral 5 Nano:") "params.json + tekken.json: the model is found"
Check ($p2 -match 'CUDA_VISIBLE_DEVICES=0,2"' -and $p2 -match 'build/qmistral5_2\.dll"' -and $p2 -match 'Mistral-5-Nano"' -and (Get-Profile "qe-m5-3c-262k") -eq "") "2 cards: GPU 0,2 with the 2-card DLL, no 3-card profile without the opt-in"
$gl = Join-Path $mdir "Muse-Glimmer-1.5-30B-INT4"
New-Item -ItemType Directory -Force -Path $gl | Out-Null
Set-Content -LiteralPath (Join-Path $gl "config.json") -Value "{}"
$out = (& pwsh -NoProfile -File $launcher config 2>&1 6>&1 | Out-String)
$g1 = Get-Profile "qe-gl-262k"; $g2 = Get-Profile "qe-gl-2c-262k"
Check ($out -match "\[ok\]\s+Muse Glimmer 1\.5:" -and $out -match "its assistant .* is not at") "Muse Glimmer 1.5: found, its missing assistant is named"
Check ($g1 -match 'CUDA_VISIBLE_DEVICES=0"' -and $g2 -match 'CUDA_VISIBLE_DEVICES=0,2"' -and $g1 -match 'build/qglimmer\.dll"' -and $g2 -match 'build/qglimmer\.dll"' -and $g1 -match '--devices 0\s' -and
    -not ($g1 -match 'GLIMMER_SLOTS=') -and (Get-Profile "qe-gl-3c-262k") -eq "") "Muse Glimmer 1.5: one DLL on 1 and 2 cards, no 3-card profile without the opt-in"
& pwsh -NoProfile -File $launcher config -AllowDisplayCard -MaxConversations 4 -Quiet | Out-Null
$g3 = Get-Profile "qe-gl-3c-262k"
Check ($g3 -match 'CUDA_VISIBLE_DEVICES=0,1,2"' -and $g3 -match 'GLIMMER_SLOTS=4"') "Muse Glimmer 1.5 on 3 cards: conversations from the settings"
$p3 = Get-Profile "qe-m5-3c-262k"
Check ($p3 -match 'CUDA_VISIBLE_DEVICES=0,1,2"' -and $p3 -match 'build/qmistral5\.dll"' -and $p3 -match 'QE_RESERVE_GB=0\.8,1\.5,0\.8"' -and $p3 -match 'M5_SLOTS=4"') "3 cards with the display card: 1.5 GB kept free on it, M5_SLOTS from the settings"
$p1m = Get-Profile "qe-m5-3c-1m"
Check ($p1m -match 'max-ctx 1M' -and $p1m -match '"M5_KV=ram"' -and $p1m -match 'QE_RESERVE_GB=0\.8,1\.5,0\.8"' -and $p1m -match 'build/qmistral5\.dll"' -and -not ($p3 -match 'M5_KV=')) "3 cards, 1M: K/V rows in host RAM, the same reserve; the 262K profile keeps them in VRAM"
Check ((Get-Profile "qe-m5-4c-262k") -eq "") "3 cards: no 4-card profile"
$env:QE_NVIDIA_SMI = New-FakeSmi "smi-4x" "$sep`n| NVIDIA-SMI 610.88   KMD Version: 610.88   CUDA UMD Version: 13.4 |`n$sep" (@(
    "00000000:41:00.0, NVIDIA GeForce RTX 5080, 16303, Disabled, 610.88", "00000000:42:00.0, NVIDIA GeForce RTX 5080, 16303, Enabled, 610.88",
    "00000000:43:00.0, NVIDIA GeForce RTX 5080, 16303, Disabled, 610.88", "00000000:44:00.0, NVIDIA GeForce RTX 5080, 16303, Disabled, 610.88") -join "`n")
& pwsh -NoProfile -File $launcher config -AllowDisplayCard -Quiet | Out-Null
$p4 = Get-Profile "qe-m5-4c-262k"
Check ($p4 -match 'CUDA_VISIBLE_DEVICES=0,1,2,3"' -and $p4 -match '--devices 0,1,2,3' -and $p4 -match 'build/qmistral5_4\.dll"' -and $p4 -match 'QE_RESERVE_GB=0\.8,1\.5,0\.8,0\.8"') "4 cards with the display card: the 4-card DLL on all four, 1.5 GB kept free on the display card"
Check ((Get-Profile "qe-m5-3c-262k") -match 'CUDA_VISIBLE_DEVICES=0,2,3"') "4 cards, one with the display: the 3-card profile takes the other three"
& pwsh -NoProfile -File $launcher config -NoDisplayCard -Quiet | Out-Null
Check ((Get-Profile "qe-m5-4c-262k") -eq "") "4 cards without the opt-in: no 4-card profile"
Remove-Item Env:QE_NVIDIA_SMI

Write-Host "== launcher: RAM warning with 1.5 GB of slack"
$tok = $null; $err = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path $launcher).Path, [ref]$tok, [ref]$err)
$fn = $ast.Find({ param($a) $a -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $a.Name -eq "Get-RamWarning" }, $true)
Check ($null -ne $fn) "Get-RamWarning is defined"
if ($fn) {
    . ([scriptblock]::Create($fn.Extent.Text))
    foreach ($r in @(@{ ram = 127.9; want = "" }, @{ ram = 128.0; want = "" }, @{ ram = 126.6; want = "" },
                     @{ ram = 126.4; want = "less than 128" }, @{ ram = 95.9; want = "less than 128" },
                     @{ ram = 63.8; want = "less than 128" }, @{ ram = 62.4; want = "less than 64" },
                     @{ ram = 31.8; want = "less than 64" })) {
        $w = Get-RamWarning $r.ram
        $ok = if ($r.want) { $w.StartsWith($r.want + " GB of RAM") } else { $w -eq "" }
        Check $ok ("RAM {0} GB -> {1}" -f $r.ram, $(if ($w) { $w } else { "no warning" }))
    }
}

Write-Host ("{0} of {1} passed" -f $script:passed, $script:n)
if ($script:passed -ne $script:n) { exit 1 }
exit 0

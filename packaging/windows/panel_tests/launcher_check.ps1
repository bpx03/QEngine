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
        # (display_attached: from attached.txt when there is one, else the exit code of a driver that does not know the field)
        Set-Content -LiteralPath $smi -Encoding ascii -Value ("@echo off`r`nif `"%~1`"==`"`" goto hdr`r`necho %*| findstr /c:display_attached >nul && goto att`r`n" +
            "type `"%~dp0rows.txt`"`r`nexit /b 0`r`n:hdr`r`ntype `"%~dp0header.txt`"`r`nexit /b 0`r`n:att`r`nif not exist `"%~dp0attached.txt`" exit /b 2`r`ntype `"%~dp0attached.txt`"`r`n")
    } else {
        $smi = Join-Path $d "nvidia-smi"
        Set-Content -LiteralPath $smi -Value ("#!/bin/sh`nd=`$(dirname `"`$0`")`nif [ -z `"`$1`" ]; then cat `"`$d/header.txt`"; " +
            "elif [ `"`$1`" = `"--query-gpu=pci.bus_id,display_attached`" ]; then [ -f `"`$d/attached.txt`" ] || exit 2; cat `"`$d/attached.txt`"; else cat `"`$d/rows.txt`"; fi")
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
# no list of cards: "not installed" only when nothing speaks for a driver (issue 235)
$env:QE_NVIDIA_SMI = New-FakeSmi "smi-norows" "$sep`n| NVIDIA-SMI 621.47   CUDA UMD Version: 13.5 |`n$sep" ""
$env:QE_GPU_DRIVER = "32.0.16.2147"
$out = (& pwsh -NoProfile -File $gpucheck 2>&1 | Out-String).Trim()
Check ($out -match "^WARN\|.*driver is there.*32\.0\.16\.2147.*gave no list" -and $out -notmatch "not installed") "nvidia-smi without a list: $out"
$env:QE_NVIDIA_SMI = "none"
$out = (& pwsh -NoProfile -File $gpucheck 2>&1 | Out-String).Trim()
Check ($out -match "^WARN\|.*driver is there.*was not found" -and $out -notmatch "not installed") "no nvidia-smi, but a driver in Windows: $out"
Remove-Item Env:QE_GPU_DRIVER
$out = (& pwsh -NoProfile -File $gpucheck 2>&1 | Out-String).Trim()
Check ($out -match "^WARN\|.*driver is not installed") "no nvidia-smi and no driver: $out"
if (-not $onWin) {   # as the 32-bit setup sees Windows: nothing in System32, the driver's nvidia-smi in Sysnative
    $root = Join-Path $Work "winroot"; New-Item -ItemType Directory -Force -Path (Join-Path $root "System32"), (Join-Path $root "Sysnative") | Out-Null
    $fake = New-FakeSmi "smi-native" "$sep`n| NVIDIA-SMI 621.47   CUDA UMD Version: 13.5 |`n$sep" "NVIDIA GeForce RTX 3060, 12288, 8.6"
    Set-Content -LiteralPath (Join-Path $root "Sysnative/nvidia-smi.exe") -Value "#!/bin/sh`nexec '$fake' `"`$@`""
    & chmod +x (Join-Path $root "Sysnative/nvidia-smi.exe")
    Remove-Item Env:QE_NVIDIA_SMI; $env:SystemRoot = $root
    $out = (& pwsh -NoProfile -File $gpucheck 2>&1 | Out-String).Trim()
    Check ($out -match "^OK  \|.*driver for CUDA 13\.5") "nvidia-smi only in Sysnative: $out"
    Remove-Item Env:SystemRoot; $env:QE_NVIDIA_SMI = "none"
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
Check ($p2 -match 'CUDA_VISIBLE_DEVICES=0,2"' -and $p2 -match 'build/qmistral5\.dll"' -and $p2 -match 'Mistral-5-Nano"' -and (Get-Profile "qe-m5-3c-262k") -eq "") "2 cards: GPU 0,2 with the 2-card DLL, no 3-card profile without the opt-in"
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
Check ($g3 -match 'GLIMMER_KEEP_GB=0\.6,1\.5,0\.6"' -and -not ((Get-Profile "qe-gl-2c-262k") -match 'GLIMMER_KEEP_GB') -and -not ((Get-Profile "qe-gl-262k") -match 'GLIMMER_KEEP_GB')) "Muse Glimmer 1.5 on 3 cards with the display card: 1.5 GB kept free on it, nothing set without it"
$p3 = Get-Profile "qe-m5-3c-262k"
Check ($p3 -match 'CUDA_VISIBLE_DEVICES=0,1,2"' -and $p3 -match 'build/qmistral5\.dll"' -and $p3 -match 'QE_RESERVE_GB=0\.8,2\.1,0\.8"' -and $p3 -match 'M5_SLOTS=4"') "3 cards with the display card: 2.1 GB reserve there (1.5 GB free for the desktop beside Mistral's own buffers), M5_SLOTS from the settings"
$p1m = Get-Profile "qe-m5-3c-1m"
Check ($p1m -match 'max-ctx 1M' -and $p1m -match '"M5_KV=ram"' -and $p1m -match 'QE_RESERVE_GB=0\.8,2\.1,0\.8"' -and $p1m -match 'build/qmistral5\.dll"' -and -not ($p3 -match 'M5_KV=')) "3 cards, 1M: K/V rows in host RAM, the same reserve; the 262K profile keeps them in VRAM"
Check ((Get-Profile "qe-m5-4c-262k") -eq "") "3 cards: no 4-card profile"
$env:QE_NVIDIA_SMI = New-FakeSmi "smi-4x" "$sep`n| NVIDIA-SMI 610.88   KMD Version: 610.88   CUDA UMD Version: 13.4 |`n$sep" (@(
    "00000000:41:00.0, NVIDIA GeForce RTX 5080, 16303, Disabled, 610.88", "00000000:42:00.0, NVIDIA GeForce RTX 5080, 16303, Enabled, 610.88",
    "00000000:43:00.0, NVIDIA GeForce RTX 5080, 16303, Disabled, 610.88", "00000000:44:00.0, NVIDIA GeForce RTX 5080, 16303, Disabled, 610.88") -join "`n")
& pwsh -NoProfile -File $launcher config -AllowDisplayCard -Quiet | Out-Null
$p4 = Get-Profile "qe-m5-4c-262k"
Check ($p4 -match 'CUDA_VISIBLE_DEVICES=0,1,2,3"' -and $p4 -match '--devices 0,1,2,3' -and $p4 -match 'build/qmistral5\.dll"' -and $p4 -match 'QE_RESERVE_GB=0\.8,1\.5,0\.8,0\.8"') "4 cards with the display card: the 4-card DLL on all four, 1.5 GB kept free on the display card"
Check ((Get-Profile "qe-m5-3c-262k") -match 'CUDA_VISIBLE_DEVICES=0,2,3"') "4 cards, one with the display: the 3-card profile takes the other three"
& pwsh -NoProfile -File $launcher config -NoDisplayCard -Quiet | Out-Null
Check ((Get-Profile "qe-m5-4c-262k") -eq "") "4 cards without the opt-in: no 4-card profile"
Remove-Item Env:QE_NVIDIA_SMI

Write-Host "== launcher: commit (RAM + pagefile) warning"
# four 16 GB cards without the display card: 1 card needs about 20 GB of commit, 2 about 36, 3 about 52 (VRAM + 4 GB)
$env:QE_NVIDIA_SMI = Join-Path (Join-Path $Work "smi-4x") $(if ($onWin) { "nvidia-smi.cmd" } else { "nvidia-smi" })
$env:QE_COMMIT_FREE_GB = "40"
$out = (& pwsh -NoProfile -File $launcher check 2>&1 6>&1 | Out-String)
Check ($out -match "only 40[.,]0 GB of it is free: 3-card profiles about 52 GB" -and $out -notmatch "1-card profiles about" -and $out -match "pagefile system-managed or larger") "40 GB of commit free: the 3-card profile is named, the 1- and 2-card ones are not"
$env:QE_COMMIT_FREE_GB = "500"
$out = (& pwsh -NoProfile -File $launcher check 2>&1 6>&1 | Out-String)
Check ($out -notmatch "graphics memory a model uses against RAM") "500 GB of commit free: no warning"
Remove-Item Env:QE_COMMIT_FREE_GB

Write-Host "== launcher: the display card while the monitor sleeps (display_active Disabled, display_attached Yes)"
$env:QE_NVIDIA_SMI = New-FakeSmi "smi-3x-asleep" "$sep`n| NVIDIA-SMI 610.88   KMD Version: 610.88   CUDA UMD Version: 13.4 |`n$sep" (@(
    "00000000:41:00.0, NVIDIA GeForce RTX 3090, 24576, Disabled, 610.88", "00000000:81:00.0, NVIDIA GeForce RTX 3090, 24576, Disabled, 610.88",
    "00000000:82:00.0, NVIDIA GeForce RTX 3090, 24576, Disabled, 610.88") -join "`n")
Set-Content -LiteralPath (Join-Path (Split-Path $env:QE_NVIDIA_SMI) "attached.txt") -Value "00000000:41:00.0, No`n00000000:81:00.0, Yes`n00000000:82:00.0, No"
& pwsh -NoProfile -File $launcher config -AllowDisplayCard -Quiet | Out-Null
Check ((Get-Profile "qe-gl-2c-262k") -match 'CUDA_VISIBLE_DEVICES=0,2"' -and (Get-Profile "qe-gl-3c-262k") -match 'GLIMMER_KEEP_GB=0\.6,1\.5,0\.6"' -and (Get-Profile "qe-m5-3c-262k") -match 'QE_RESERVE_GB=0\.8,2\.1,0\.8"') "a monitor plugged into GPU 1 makes it the display card although display_active says Disabled"
Remove-Item -LiteralPath (Join-Path (Split-Path $env:QE_NVIDIA_SMI) "attached.txt")
& pwsh -NoProfile -File $launcher config -NoDisplayCard -Quiet | Out-Null
Check ((Get-Profile "qe-gl-2c-262k") -match 'CUDA_VISIBLE_DEVICES=0,1"') "a driver without display_attached: as before (display_active only)"

Write-Host "== launcher: a cable in a second card (display_attached Yes) while another card shows the desktop: as if it were not there"
function Set-Cards([string]$name, [string]$active, [string]$attached) {   # one 1 / 0 per card; $attached "": a driver that does not know the field
    $bus = "00000000:41:00.0", "00000000:81:00.0", "00000000:82:00.0"
    $rows = @(for ($i = 0; $i -lt $active.Length; $i++) { "{0}, NVIDIA GeForce RTX 3090, 24576, {1}, 610.88" -f $bus[$i], $(if ($active[$i] -eq '1') { "Enabled" } else { "Disabled" }) })
    $env:QE_NVIDIA_SMI = New-FakeSmi $name "$sep`n| NVIDIA-SMI 610.88   KMD Version: 610.88   CUDA UMD Version: 13.4 |`n$sep" ($rows -join "`n")
    if ($attached) { Set-Content -LiteralPath (Join-Path (Split-Path $env:QE_NVIDIA_SMI) "attached.txt") -Value (@(for ($i = 0; $i -lt $attached.Length; $i++) { "{0}, {1}" -f $bus[$i], $(if ($attached[$i] -eq '1') { "Yes" } else { "No" }) }) -join "`n") }
    return (& pwsh -NoProfile -File $launcher config 2>&1 6>&1 | Out-String)
}
$out = Set-Cards "smi-cable-3" "100" "110"
Check ((Get-Profile "qe-gl-262k") -match 'CUDA_VISIBLE_DEVICES=1"' -and (Get-Profile "qe-gl-2c-262k") -match 'CUDA_VISIBLE_DEVICES=1,2"') "3 cards, desktop on GPU 0, a cable in GPU 1: 1 card on GPU 1, 2 cards on 1,2"
$out = Set-Cards "smi-cable-2" "10" "11"
Check ((Get-Profile "qe-gl-262k") -match 'CUDA_VISIBLE_DEVICES=1"' -and (Get-Profile "qe-gl-2c-262k") -eq "") "2 cards, desktop on GPU 0, a cable in GPU 1: 1 card on GPU 1, no 2-card profile"
$out = Set-Cards "smi-one" "1" "1"
Check ((Get-Profile "qe-gl-262k") -match 'CUDA_VISIBLE_DEVICES=0"' -and $out -match "every card drives a display: using it anyway") "one card with its monitor: used, with the note"
$out = Set-Cards "smi-one-asleep" "0" "1"
Check ((Get-Profile "qe-gl-262k") -match 'CUDA_VISIBLE_DEVICES=0"' -and $out -match "every card drives a display: using it anyway") "one card, its monitor asleep: the same"
$out = Set-Cards "smi-one-bare" "0" "0"
Check ((Get-Profile "qe-gl-262k") -match 'CUDA_VISIBLE_DEVICES=0"' -and $out -notmatch "every card drives a display") "one card without a cable (a laptop): used, no note"
$out = Set-Cards "smi-old" "10" ""
Check ((Get-Profile "qe-gl-262k") -match 'CUDA_VISIBLE_DEVICES=1"') "a driver without the field, desktop on GPU 0: 1 card on GPU 1"
Remove-Item Env:QE_NVIDIA_SMI

Write-Host "== launcher: every profile's server log lies beside llama-swap's (a user name with a space and letters outside ASCII)"
$oldData = $env:LOCALAPPDATA
$env:LOCALAPPDATA = Join-Path $Work ("U" + [char]0x017C + "ytkownik " + [char]0x0141 + "ukasz")
$env:QE_NVIDIA_SMI = Join-Path (Join-Path $Work "smi-4x") $(if ($onWin) { "nvidia-smi.cmd" } else { "nvidia-smi" })
$inst = Join-Path $Work "inst"   # a copy of the launcher: a stand-in llama-swap beside it
New-Item -ItemType Directory -Force -Path (Join-Path $inst "llama-swap") | Out-Null
Copy-Item -LiteralPath (Split-Path $launcher) -Destination (Join-Path $inst "launcher") -Recurse
$launcher2 = Join-Path $inst "launcher/qengine.ps1"
& pwsh -NoProfile -File $launcher2 config -AllowDisplayCard -Listen "127.0.0.1:19294" -Quiet | Out-Null
$logs = Join-Path $env:LOCALAPPDATA "QEngine/logs"
$text = [IO.File]::ReadAllText((Join-Path $env:LOCALAPPDATA "QEngine/config.yaml"))
$names = @([regex]::Matches($text, '(?m)^  (qe-\S+):\r?$') | ForEach-Object { $_.Groups[1].Value })
$bad = @($names | Where-Object { $text -notmatch ('(?m)^      - "QE_LOG_FILE=' + [regex]::Escape(($logs -replace '\\', '/') + "/$_.log") + '"\r?$') })
Check ($names.Count -eq 16 -and $bad.Count -eq 0) ("QE_LOG_FILE=<data folder>/logs/<profile>.log in {0} of {1} profiles" -f ($names.Count - $bad.Count), $names.Count)
Check (([regex]::Matches($text, '(?m)^      - "QE_LOG_MB=16"\r?$')).Count -eq 16) "QE_LOG_MB=16 in every profile"

Write-Host "== launcher: the llama-swap logs of the last three runs stay"
$tok = $null; $err = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path $launcher).Path, [ref]$tok, [ref]$err)
$fn = $ast.Find({ param($a) $a -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $a.Name -eq "Move-OldLogs" }, $true)
Check ($null -ne $fn) "Move-OldLogs is defined"
function Read-Log([string]$p) { if (Test-Path -LiteralPath $p) { return ([IO.File]::ReadAllText($p)).Trim() } else { return "-" } }
if ($fn) {
    . ([scriptblock]::Create($fn.Extent.Text))
    $ld = Join-Path $Work "old [logs]"
    New-Item -ItemType Directory -Force -Path $ld | Out-Null
    $a = Join-Path $ld "llama-swap.log"
    Move-OldLogs @($a, "$a.err")
    Check (@(Get-ChildItem -LiteralPath $ld).Count -eq 0) "no log yet: nothing happens"
    foreach ($i in 1..5) {
        [IO.File]::WriteAllText($a, "run $i"); if ($i -ne 4) { [IO.File]::WriteAllText("$a.err", "err $i") }
        Move-OldLogs @($a, "$a.err")
    }
    $got = @(1..4 | ForEach-Object { Read-Log "$a.$_" }) + @(1..4 | ForEach-Object { Read-Log "$a.err.$_" }) -join ","
    Check ($got -eq "run 5,run 4,run 3,-,err 5,-,err 3,-") "five runs, three kept, out and err of a run under the same number: $got"
    if ($onWin) {   # a reader that does not let go of the file (the panel): copied instead of moved
        [IO.File]::WriteAllText($a, "run 6")
        $h = [IO.File]::Open($a, "Open", "Read", "ReadWrite")
        try { Move-OldLogs @($a, "$a.err") } finally { $h.Close() }
        Check ((Read-Log "$a.1") -eq "run 6") "a log that is being read is kept too"
    }
}
if (-not $onWin) {   # the start itself, with a llama-swap that says something and ends (Windows needs a real .exe)
    $exe = Join-Path $inst "llama-swap/llama-swap.exe"
    $env:QE_COMMIT_FREE_GB = "500"
    foreach ($i in 1..3) {
        [IO.File]::WriteAllText($exe, "#!/bin/sh`necho out $i`necho err $i >&2`nexit 1`n")
        & chmod +x $exe
        $out = (& pwsh -NoProfile -File $launcher2 start 2>&1 6>&1 | Out-String)
    }
    $l = Join-Path $logs "llama-swap.log"
    $got = (Read-Log $l), (Read-Log "$l.1"), (Read-Log "$l.2"), (Read-Log "$l.err"), (Read-Log "$l.err.1"), (Read-Log "$l.err.2") -join ","
    Check ($out -match "llama-swap exited" -and $got -eq "out 3,out 2,out 1,err 3,err 2,err 1") "three starts: $got"
    Remove-Item Env:QE_COMMIT_FREE_GB
}
$user = Join-Path $env:LOCALAPPDATA "QEngine/config.user.yaml"
[IO.File]::WriteAllText($user, "models: {}`n")
$out = (& pwsh -NoProfile -File $launcher2 start 2>&1 6>&1 | Out-String)
Check ((Read-Log $user) -eq "models: {}") "config.user.yaml stays as it is"
$out = (& pwsh -NoProfile -File $launcher2 status 2>&1 6>&1 | Out-String)
Check ($out -match "logs: .*QEngine.logs" -and $out -match "<profile>\.log") "qengine status names the logs"
Remove-Item Env:QE_NVIDIA_SMI
$env:LOCALAPPDATA = $oldData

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

Write-Host "== launcher: how much commit is left (the engine's rule: tests/win_commit_unit.cpp)"
foreach ($name in "Test-PagefileManaged", "Get-PagefileGrowthGB") {
    $fn = $ast.Find({ param($a) $a -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $a.Name -eq $name }, $true)
    Check ($null -ne $fn) "$name is defined"
    if ($fn) { . ([scriptblock]::Create($fn.Extent.Text)) }
}
foreach ($line in Get-Content -LiteralPath (Join-Path $here "../../../tests/win_commit_cases.txt")) {
    $f = @($line.Trim() -split '\s+')
    if ($f[0] -eq "left" -and $f[8] -eq "-") {   # (a job's limit is the engine's alone: the launcher is not in the server's job)
        $v = @($f[2], $f[3], $f[5], $f[6], $f[7], $f[9] | ForEach-Object { [double]::Parse($_, [Globalization.CultureInfo]::InvariantCulture) })
        $left = $v[1] + $(if ($f[4] -eq "managed") { Get-PagefileGrowthGB $v[0] $v[2] $v[3] $v[4] } else { 0 })
        Check ([math]::Abs($left - $v[5]) -lt 1e-6) ("{0}: {1} GB (want {2})" -f $f[1], $left, $f[9])
    } elseif ($f[0] -eq "managed") {
        $list = ($line.Trim() -split '\s+', 4)[3] -split ';'
        Check ((Test-PagefileManaged $list $f[1]) -eq ($f[2] -eq "yes")) ("pagefile of {0} managed: {1} ({2})" -f $f[1], $f[2], ($list -join "; "))
    }
}

Write-Host ("{0} of {1} passed" -f $script:passed, $script:n)
if ($script:passed -ne $script:n) { exit 1 }
exit 0

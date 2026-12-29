# QEngine for Windows: launcher (checks, llama-swap config, start / stop). Runs on Windows PowerShell 5.1 and
# PowerShell 7. It reads the system, it never changes a system setting.
#
# Usage (through qengine.bat in the install folder):
#   qengine                 checks, write the config if needed, start llama-swap in the background (same as start)
#   qengine check           only the checks (driver, HAGS, cards, RAM, model folders)
#   qengine config [-ModelsDir D:\models] [-Gpus 0,2] [-AllowDisplayCard] [-NoDisplayCard] [-Listen 127.0.0.1:9292]
#                  [-MaxConversations auto|1..32]
#                           save the settings and write %LOCALAPPDATA%\QEngine\config.yaml
#   qengine start           start llama-swap (hidden; log in %LOCALAPPDATA%\QEngine\logs)
#   qengine stop            stop the llama-swap this launcher started, with its model server
#   qengine status          what runs, where the files are
# Settings: %LOCALAPPDATA%\QEngine\settings.json. Your own llama-swap config instead of the generated one:
# %LOCALAPPDATA%\QEngine\config.user.yaml (used as it is).
param(
    [Parameter(Position = 0)][string]$Command = "start",
    [string]$ModelsDir = "",
    [string]$Gpus = "",
    [switch]$AllowDisplayCard,
    [switch]$NoDisplayCard,
    [string]$Listen = "",
    [string]$MaxConversations = "",
    [switch]$Quiet
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version 2

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path      # install folder
$Data = Join-Path $env:LOCALAPPDATA "QEngine"                   # settings, generated config, logs, server HOME
$SettingsFile = Join-Path $Data "settings.json"
$ConfigFile = Join-Path $Data "config.yaml"
$UserConfig = Join-Path $Data "config.user.yaml"
$PidFile = Join-Path $Data "llama-swap.pid"
$LogDir = Join-Path $Data "logs"
$MinCuda = [version]"13.1"
# model folders inside the models folder (the names the README's download commands use)
$ModelDirs = [ordered]@{
    MODEL_Q4 = @{ name = "Qwen4-35B-A3B-KF4-DenseINT8-QEngine"; hf = "bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine"; label = "Qwen4-35B-A3B (A-KF)" }
    MODEL_FN = @{ name = "Qwen3.8-Flash-Next-QE-INT4"; hf = "bpx03/Qwen3.8-Flash-Next-QEngine"; label = "Qwen3.8-Flash-Next" }
    MODEL_27 = @{ name = "Qwen3.8-27B-INT4"; hf = "RedHatAI/Qwen3.8-27B-INT4"; label = "Qwen3.8-27B" }
    MODEL_M5 = @{ name = "Mistral-5-Nano"; hf = "mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"; label = "Mistral 5 Nano" }
    MODEL_GL = @{ name = "Muse-Glimmer-1.5-30B-INT4"; hf = "meta-models/Muse-Glimmer-1.5-30B-INT4 --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf"; label = "Muse Glimmer 1.5" }
}

$script:Warnings = 0
$script:Errors = 0
function Say([string]$s) { if (-not $Quiet) { Write-Host $s } }
function Ok([string]$s) { Say "  [ok]   $s" }
function Info([string]$s) { Say "  [info] $s" }
function Warn([string]$s) { $script:Warnings++; Write-Host "  [warn] $s" -ForegroundColor Yellow }
function Fail([string]$s) { $script:Errors++; Write-Host "  [FAIL] $s" -ForegroundColor Red }
function Slash([string]$p) { return ($p -replace '\\', '/').TrimEnd('/') }

function Write-Utf8([string]$path, [string]$text) {
    # UTF-8 without a BOM (Windows PowerShell 5.1's -Encoding utf8 writes one)
    [IO.File]::WriteAllText($path, $text, (New-Object Text.UTF8Encoding $false))
}

function Read-Settings {
    $s = [ordered]@{ modelsDir = (Join-Path $Root "models"); gpus = ""; allowDisplayCard = $false; listen = "127.0.0.1:9292";
                     metricsPort = 9393; maxConversations = ""; models = [ordered]@{} }
    if (Test-Path -LiteralPath $SettingsFile) {
        $j = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json
        foreach ($p in $j.PSObject.Properties) {
            if ($p.Name -eq "models") {
                foreach ($q in $p.Value.PSObject.Properties) { $s.models[$q.Name] = $q.Value }
            } else { $s[$p.Name] = $p.Value }
        }
    }
    return $s
}

function Save-Settings($s) {
    New-Item -ItemType Directory -Force -Path $Data | Out-Null
    Write-Utf8 $SettingsFile ($s | ConvertTo-Json -Depth 4)
}

function Test-ModelDir([string]$p) {
    # config.json, or Mistral's own layout (params.json + tekken.json), as the panel's looks_like_model
    if (Test-Path -LiteralPath (Join-Path $p "config.json")) { return $true }
    return ((Test-Path -LiteralPath (Join-Path $p "params.json")) -and (Test-Path -LiteralPath (Join-Path $p "tekken.json")))
}

function Get-ModelPath($s, [string]$key) {
    if ($s.models.Contains($key) -and $s.models[$key]) { return [string]$s.models[$key] }
    return (Join-Path $s.modelsDir $ModelDirs[$key].name)
}

# ---------------------------------------------------------------- system facts (read only)
function Find-NvidiaSmi {
    if ($env:QE_NVIDIA_SMI) { return $env:QE_NVIDIA_SMI }   # tests: a stand-in that prints canned nvidia-smi output
    $c = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    $p = Join-Path $env:SystemRoot "System32\nvidia-smi.exe"
    if (Test-Path -LiteralPath $p) { return $p }
    return $null
}

function Get-Gpus([string]$smi) {
    # cards sorted by PCI bus id: the position is the CUDA device id under CUDA_DEVICE_ORDER=PCI_BUS_ID
    $rows = & $smi --query-gpu=pci.bus_id,name,memory.total,display_active,driver_version --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { return @() }
    $list = @()
    foreach ($r in $rows) {
        $f = $r -split ',\s*'
        if ($f.Count -lt 5) { continue }
        $list += [pscustomobject]@{ bus = $f[0].Trim(); name = $f[1].Trim(); memMiB = [int]$f[2].Trim();
                                   display = ($f[3].Trim() -eq "Enabled"); driver = $f[4].Trim() }
    }
    # display_active is "Disabled" on every card while the monitor sleeps (driver 610.88): then a card with a monitor plugged in
    # (display_attached, newer drivers; older ones refuse the field) is the display card. Only then: a cable in a second card, to a
    # TV that is off, does not make that one a display card too
    $att = @()
    if (-not ($list | Where-Object { $_.display })) { $att = & $smi --query-gpu=pci.bus_id,display_attached --format=csv,noheader,nounits 2>$null }
    if ($att -and $LASTEXITCODE -eq 0) {
        foreach ($r in $att) {
            $f = $r -split ',\s*'
            if ($f.Count -eq 2 -and $f[1].Trim() -eq "Yes") { foreach ($g in $list) { if ($g.bus -eq $f[0].Trim()) { $g.display = $true } } }
        }
    }
    $list = @($list | Sort-Object bus)
    for ($i = 0; $i -lt $list.Count; $i++) { $list[$i] | Add-Member -NotePropertyName id -NotePropertyValue $i }
    return $list
}

function Get-DriverCuda([string]$smi) {
    # the highest CUDA version the installed driver supports: nvidia-smi header "CUDA Version: 13.1" (older drivers) or
    # "CUDA UMD Version: 13.5" (newer drivers, next to "KMD Version")
    $out = (& $smi) -join "`n"
    if ($out -match 'CUDA(?:\s+UMD)?\s+Version:\s*([0-9]+\.[0-9]+)') { return [version]$Matches[1] }
    return $null
}

function Get-Hags {
    # Hardware-accelerated GPU scheduling: HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers HwSchMode = 2 is on
    try {
        $v = (Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" -Name HwSchMode -ErrorAction Stop).HwSchMode
        return [int]$v
    } catch { return $null }
}

function Get-RamGB {
    try { return [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1) } catch { return $null }
}

function Get-RamWarning([double]$ram) {
    # Windows reports a little less than the installed RAM (memory reserved by the hardware: a 128 GB machine shows
    # 127.9 GB): 1.5 GB of slack, as the panel's RAM_SLACK (panel/qepanel/catalog.py)
    $slack = 1.5
    if ($ram + $slack -lt 64) { return "less than 64 GB of RAM: only the 1-card Qwen4 / 27B profiles are likely to start" }
    if ($ram + $slack -lt 128) { return "less than 128 GB of RAM: the Flash-Next profiles are not likely to fit" }
    return ""
}

# Commit (RAM + pagefile) that is left, GB: WDDM charges every byte of card memory to it, so a profile that fills its cards needs about their
# VRAM + 4 GB of it, from the start on (Muse Glimmer measured 27.3 / 53.4 / 71.1 GB on 1 / 2 / 3 RTX 3090). A system-managed pagefile grows
# when it is needed, so its growth counts too. The engine has the same rule (src/compat/win/qe_win_commit.h, with the source of the
# numbers); both must pass tests/win_commit_cases.txt.
# Is the pagefile of this drive managed by the system? $entries: PagingFiles of the registry ("?:\pagefile.sys": Windows chooses the drive)
function Test-PagefileManaged([string[]]$entries, [string]$drive) {
    foreach ($e in $entries) {
        if (-not $e -or ($e[0] -ne '?' -and [string]$e[0] -ne $drive)) { continue }
        $f = @($e.Trim() -split '\s+')
        return ($f.Count -lt 2 -or @($f[1..($f.Count - 1)] | Where-Object { $_ -ne "0" }).Count -eq 0)
    }
    return $false
}
# GB by which a managed pagefile can still grow: up to 3 x RAM or 4 GB, whichever is more, and an eighth of its disk; 10 GB of the disk stay free
function Get-PagefileGrowthGB([double]$ram, [double]$size, [double]$diskTotal, [double]$diskFree) {
    $most = [math]::Min([math]::Max(3 * $ram, 4.0), $diskTotal / 8)
    return [math]::Max(0.0, [math]::Min($most - $size, $diskFree - 10))
}
# QE_COMMIT_FREE_GB: tests
function Get-CommitFreeGB {
    if ($env:QE_COMMIT_FREE_GB) { return [double]$env:QE_COMMIT_FREE_GB }
    try { $os = Get-CimInstance Win32_OperatingSystem; $free = $os.FreeVirtualMemory / 1MB; $ram = $os.TotalVisibleMemorySize / 1MB } catch { return $null }
    $grow = 0.0   # of the pagefile that can grow most, if there are several
    try {
        $set = @((Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management" -Name PagingFiles).PagingFiles)
        foreach ($p in @(Get-CimInstance Win32_PageFileUsage)) {
            $drive = $p.Name.Substring(0, 1)
            if (-not (Test-PagefileManaged $set $drive)) { continue }
            $d = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='${drive}:'"
            $grow = [math]::Max($grow, (Get-PagefileGrowthGB $ram ($p.AllocatedBaseSize / 1024) ($d.Size / 1GB) ($d.FreeSpace / 1GB)))
        }
    } catch { }   # not to be told: what is there now
    return [math]::Round($free + $grow, 1)
}
# the warning for the profiles of this card plan whose cards' VRAM + 4 GB is more than the commit left; "" when all fit
function Get-CommitWarning([double]$free, $plan, $gpus) {
    $need = @()
    foreach ($k in "GPU1", "GPU2", "GPU3", "GPU4") {
        if (-not $plan[$k]) { continue }
        $ids = @(([string]$plan[$k] -split ',') | ForEach-Object { [int]$_ })
        $gb = 4 + (($gpus | Where-Object { $ids -contains $_.id } | Measure-Object -Property memMiB -Sum).Sum / 1024)
        if ($gb -gt $free) { $need += ("{0}-card profiles about {1:N0} GB" -f $ids.Count, $gb) }
    }
    if (-not $need) { return "" }
    return ("Windows counts every byte of graphics memory a model uses against RAM + pagefile, and only {0:N1} GB of it is free: {1}. " -f $free, ($need -join ", ")) +
           "Make the pagefile system-managed or larger (Settings > System > About > Advanced system settings > Performance > Advanced > Virtual memory; " +
           "a system-managed one, whose growth is counted here, needs free space on its disk), " +
           "or the model starts with less context or not at all"
}

# ---------------------------------------------------------------- card plan
function Get-CardPlan($s, $gpus) {
    # GPU1 / GPU2 / GPU3 / GPU4: the cards of the 1- / 2- / 3- / 4-card profiles (comma lists of CUDA ids, PCI bus order).
    # Default: cards that drive no display. allowDisplayCard: the 3- and 4-card profiles may also use a display card, which then
    # gets extra free VRAM (the desktop takes 1-1.8 GB and grows). gpus: an explicit list, used as given.
    $plan = [ordered]@{ GPU1 = ""; GPU2 = ""; GPU3 = ""; GPU4 = ""; FN3_EC_MARGIN = ""; Q27_3C_RESERVE = ""; M5_3C_RESERVE = ""; M5_4C_RESERVE = ""; GL_3C_KEEP = ""; note = "" }
    if ($s.gpus) {
        $pick = @(([string]$s.gpus -split ',') | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" } | ForEach-Object { [int]$_ })
        foreach ($i in $pick) { if (-not ($gpus | Where-Object { $_.id -eq $i })) { throw "GPU $i does not exist (ids 0..$($gpus.Count - 1))" } }
        $plan.note = "cards from the settings: $($pick -join ',')"
        $base = $pick
        $three = $pick
        $four = $pick
    } else {
        $base = @($gpus | Where-Object { -not $_.display } | ForEach-Object { $_.id })
        if ($base.Count -eq 0 -and $gpus.Count -gt 0) {
            # every card drives a display (one-card desktops, most laptops without an iGPU): use them, sharing VRAM
            # with the desktop (the engines size their pools from what is free)
            $base = @($gpus | ForEach-Object { $_.id })
            $plan.note = "every card drives a display: using it anyway (the desktop keeps 1-2 GB of its VRAM)"
        }
        $three = $base
        $four = $base
        if ($base.Count -lt 3 -and $s.allowDisplayCard) { $three = @($gpus | Select-Object -First 3 | ForEach-Object { $_.id }) }
        if ($base.Count -lt 4 -and $s.allowDisplayCard) { $four = @($gpus | Select-Object -First 4 | ForEach-Object { $_.id }) }
    }
    if ($base.Count -ge 1) { $plan.GPU1 = [string]$base[0] }
    if ($base.Count -ge 2) { $plan.GPU2 = ($base[0..1] -join ",") }
    if ($three.Count -ge 3) {
        $ids = $three[0..2]
        $plan.GPU3 = ($ids -join ",")
        $disp = @($ids | ForEach-Object { $id = $_; [bool]($gpus | Where-Object { $_.id -eq $id -and $_.display }) })
        if ($disp -contains $true) {
            $plan.FN3_EC_MARGIN = (($disp | ForEach-Object { if ($_) { "1536" } else { "256" } }) -join ",")
            $plan.Q27_3C_RESERVE = (($disp | ForEach-Object { if ($_) { "4" } else { "1.5" } }) -join ",")
            # Mistral 5: with 3 GB on the display card only 36,864 tokens of context fit, with 1.5 GB all 262,144. Its reserve holds its own graphs and buffers
            # behind the pool too (about 0.6 GB): 2.1 leaves 1.5 GB free for the desktop (measured: 1,531 MiB free, 262,144 tokens of context; 1.5 left 955 MiB)
            $plan.M5_3C_RESERVE = (($disp | ForEach-Object { if ($_) { "2.1" } else { "0.8" } }) -join ",")
            # Muse Glimmer 1.5: 1.5 GB free on the display card (its copies of old keys and K/V pool stop there), 0.6 GB (the engine's own margin) on the others
            $plan.GL_3C_KEEP = (($disp | ForEach-Object { if ($_) { "1.5" } else { "0.6" } }) -join ",")
        }
    }
    if ($four.Count -ge 4) {
        $ids = $four[0..3]
        $plan.GPU4 = ($ids -join ",")
        $disp = @($ids | ForEach-Object { $id = $_; [bool]($gpus | Where-Object { $_.id -eq $id -and $_.display }) })
        if ($disp -contains $true) { $plan.M5_4C_RESERVE = (($disp | ForEach-Object { if ($_) { "1.5" } else { "0.8" } }) -join ",") }
    }
    return $plan
}

# ---------------------------------------------------------------- checks
function Invoke-Checks($s) {
    Say "QEngine checks"
    $smi = Find-NvidiaSmi
    if (-not $smi) { Fail "nvidia-smi.exe not found: install the NVIDIA driver (it must support CUDA $MinCuda)"; return @() }
    $cuda = Get-DriverCuda $smi
    $gpus = @(Get-Gpus $smi)
    $drv = if ($gpus.Count) { $gpus[0].driver } else { "?" }
    if (-not $cuda) { Warn "driver $drv : could not read its CUDA version from nvidia-smi" }
    elseif ($cuda -lt $MinCuda) { Fail "driver $drv supports CUDA $cuda; QEngine needs CUDA $MinCuda or newer: update the NVIDIA driver" }
    else { Ok "driver $drv (CUDA $cuda)" }

    $h = Get-Hags
    if ($h -eq 2) { Ok "hardware-accelerated GPU scheduling (HAGS) is on" }
    else {
        Warn (("hardware-accelerated GPU scheduling (HAGS) is off or unknown (HwSchMode={0}): long-prompt prefill on 2 cards " -f $h) +
              "is about 35 % slower without it. Turn it on in Settings > System > Display > Graphics > Default graphics " +
              "settings (start ms-settings:display-advancedgraphics), then reboot. The launcher does not change it.")
    }

    if (-not $gpus.Count) { Fail "no NVIDIA GPU listed by nvidia-smi" ; return $gpus }
    foreach ($g in $gpus) {
        $d = if ($g.display) { "  drives a display (left out by default)" } else { "" }
        Info ("GPU {0}  {1}  {2}  {3:N1} GB{4}" -f $g.id, $g.bus, $g.name, ($g.memMiB / 1024), $d)
    }
    Info "WDDM keeps about 1 GB of every card for itself; the engines size their pools from what is really free."
    $plan = Get-CardPlan $s $gpus
    if ($plan.note) { Info $plan.note }
    if (-not $plan.GPU1) {
        Fail "no card left for QEngine (every card drives a display). Pick cards with: qengine config -Gpus 0"
    } else {
        Ok ("cards: 1-card profiles GPU {0}; 2-card {1}; 3-card {2}; 4-card {3}" -f $plan.GPU1, $(if ($plan.GPU2) { "GPU $($plan.GPU2)" } else { "none" }),
            $(if ($plan.GPU3) { "GPU $($plan.GPU3)" } else { "none" }), $(if ($plan.GPU4) { "GPU $($plan.GPU4)" } else { "none" }))
    }
    if ($plan.FN3_EC_MARGIN) { Warn "3-card profiles include the display card (opted in): it keeps extra VRAM free for the desktop" }
    elseif (-not $plan.GPU3 -and ($gpus | Where-Object { $_.display }) -and $gpus.Count -ge 3) {
        Info "3-card profiles would need the display card: opt in with  qengine config -AllowDisplayCard"
    }

    $ram = Get-RamGB
    if ($ram) {
        Info (("RAM {0} GB. The engines pin host memory (Flash-Next on 2 cards: about 85 GB at start). Windows (WDDM) lets one " -f $ram) +
              "process map about 200 GB of pinned memory summed over its cards; the engines cap themselves at 85-90 % of " +
              "that budget per card (QE_WIN_PIN_CAP_GB overrides).")
        $w = Get-RamWarning $ram
        if ($w) { Warn $w }
    }
    $cf = Get-CommitFreeGB
    if ($null -ne $cf -and $plan.GPU1) {
        Info ("RAM + pagefile: {0:N1} GB can still be used, the growth of a system-managed pagefile counted" -f $cf)
        $w = Get-CommitWarning $cf $plan $gpus
        if ($w) { Warn $w }
    }

    foreach ($k in $ModelDirs.Keys) {
        $p = Get-ModelPath $s $k
        if (Test-ModelDir $p) { Ok "$($ModelDirs[$k].label): $p" }
        else { Info "$($ModelDirs[$k].label): not found at $p (hf download $($ModelDirs[$k].hf) --local-dir `"$p`")" }
        # the drafter of Muse Glimmer lies beside the model; without it replies come one token at a time
        if ($k -eq "MODEL_GL" -and (Test-ModelDir $p) -and -not (Test-Path -LiteralPath (Join-Path "$p-assistant" "model.safetensors"))) {
            Info "Muse Glimmer 1.5: its assistant (drafts, faster replies) is not at $p-assistant (hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --revision 1966a87abdb368b106ae19d1382667ecf6d0b928 --local-dir `"$p-assistant`")"
        }
    }
    return $gpus
}

function Get-Slots($s) {
    $v = [string]$s.maxConversations
    if ($v -match '^\d+$' -and [int]$v -ge 1) { return [string][math]::Min([int]$v, 32) }
    return ""
}

# ---------------------------------------------------------------- config.yaml from the template
function Write-Config($s, $gpus) {
    $plan = Get-CardPlan $s $gpus
    $vals = @{ ROOT = (Slash $Root); DATA = (Slash $Data); METRICS_PORT = [string]$s.metricsPort }
    foreach ($k in $ModelDirs.Keys) { $vals[$k] = Slash (Get-ModelPath $s $k) }
    foreach ($k in "GPU1", "GPU2", "GPU3", "GPU4", "FN3_EC_MARGIN", "Q27_3C_RESERVE", "M5_3C_RESERVE", "M5_4C_RESERVE", "GL_3C_KEEP") { $vals[$k] = $plan[$k] }
    # "Max conversations at once": empty = the engine's own choice (the 27B 1-card profile keeps its 4)
    $slots = Get-Slots $s
    $vals["SLOTS"] = $slots
    $vals["SLOTS_27_1C"] = $(if ($slots) { $slots } else { "4" })
    $cards = @{ 1 = [bool]$plan.GPU1; 2 = [bool]$plan.GPU2; 3 = [bool]$plan.GPU3; 4 = [bool]$plan.GPU4 }

    $tpl = Get-Content -LiteralPath (Join-Path $PSScriptRoot "config.template.yaml")
    $out = New-Object System.Collections.Generic.List[string]
    $keep = $true
    $kept = @()
    foreach ($line in $tpl) {
        if ($line -match '^\s*# @profile (\S+) cards=(\d)') {
            $keep = $cards[[int]$Matches[2]]
            if ($keep) { $kept += $Matches[1] }
            continue
        }
        if (-not $keep) { continue }
        $hitEmpty = $false
        foreach ($m in [regex]::Matches($line, '\{\{([A-Z0-9_]+)\}\}')) {
            $v = $vals[$m.Groups[1].Value]
            if ($null -eq $v) { throw "template placeholder $($m.Value) has no value" }
            if ($v -eq "") { $hitEmpty = $true }
            $line = $line.Replace($m.Value, [string]$v)
        }
        if ($hitEmpty -and $line -match '^\s*- ') { continue }   # an env line without a value: left out
        $out.Add($line)
    }
    if (-not $kept.Count) { throw "no profile fits the cards of this machine" }
    $hdr = "# Written by qengine config from launcher/config.template.yaml; it is rewritten on every 'qengine config' / start.`r`n" +
           "# Your own config: put it at $UserConfig (used instead of this file).`r`n"
    New-Item -ItemType Directory -Force -Path $Data | Out-Null
    Write-Utf8 $ConfigFile ($hdr + ($out -join "`r`n") + "`r`n")
    Say "config: $ConfigFile ($($kept.Count) profiles: $($kept -join ', '))"
}

# ---------------------------------------------------------------- llama-swap
function Get-SwapUrl($s) { return "http://$($s.listen)" }
function Test-Swap($s) {
    try { Invoke-RestMethod -Uri "$(Get-SwapUrl $s)/v1/models" -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

function Get-OwnSwap {
    # the llama-swap process this launcher started (PID file), only if that PID still is llama-swap
    if (-not (Test-Path -LiteralPath $PidFile)) { return $null }
    $id = [int](Get-Content -LiteralPath $PidFile -Raw)
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -eq "llama-swap") { return $p }
    return $null
}

function Move-OldLogs([string[]]$files, [int]$keep = 3) {
    # a start empties llama-swap's log: the logs of the last runs stay as <file>.1 (the newest) to .3. All files of a run get the same number
    if (-not ($files | Where-Object { [IO.File]::Exists($_) })) { return }
    for ($i = $keep; $i -ge 1; $i--) {
        foreach ($f in $files) {
            $src = if ($i -eq 1) { $f } else { "$f.$($i - 1)" }
            try {
                [IO.File]::Delete("$f.$i")
                if ([IO.File]::Exists($src)) {
                    # (the panel may be reading it: then it cannot be moved, only copied)
                    try { [IO.File]::Move($src, "$f.$i") } catch { [IO.File]::Copy($src, "$f.$i", $true) }
                }
            } catch { Info "$src was not kept: $($_.Exception.Message)" }   # never a reason not to start
        }
    }
}

function Start-Swap($s) {
    if (Test-Swap $s) { Say "llama-swap already answers on $(Get-SwapUrl $s)"; return }
    $cfg = if (Test-Path -LiteralPath $UserConfig) { $UserConfig } else { $ConfigFile }
    New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
    $log = Join-Path $LogDir "llama-swap.log"
    $exe = Join-Path $Root "llama-swap\llama-swap.exe"
    Say "starting llama-swap on $(Get-SwapUrl $s) (config $cfg, log $log)"
    $sp = @{ FilePath = $exe; ArgumentList = @("-config", "`"$cfg`"", "-listen", $s.listen); PassThru = $true
             RedirectStandardOutput = $log; RedirectStandardError = "$log.err" }
    Move-OldLogs @($log, "$log.err")
    if ([Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT) { $sp.WindowStyle = "Hidden" }   # (tests run it on Linux too)
    $p = Start-Process @sp
    Set-Content -LiteralPath $PidFile -Value $p.Id -Encoding ascii
    $t0 = Get-Date
    while (-not (Test-Swap $s)) {
        if ($p.HasExited) { throw "llama-swap exited (code $($p.ExitCode)); see $log and $log.err" }
        if (((Get-Date) - $t0).TotalSeconds -gt 30) { throw "llama-swap did not answer within 30 s; see $log and $log.err" }
        Start-Sleep -Milliseconds 500
    }
    Say "llama-swap is up: OpenAI / Anthropic API at $(Get-SwapUrl $s)/v1 (a model starts on its first request)"
}

function Stop-Swap {
    $p = Get-OwnSwap
    if (-not $p) { Say "no llama-swap started by this launcher is running"; return }
    # /T: the model server (python) goes with it, so no process keeps a GPU
    & taskkill.exe /F /T /PID $p.Id | Out-Null
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    Say "stopped llama-swap (PID $($p.Id)) and its model server"
}

# ---------------------------------------------------------------- main
$s = Read-Settings
$changed = $false
if ($ModelsDir) { $s.modelsDir = (Resolve-Path -LiteralPath $ModelsDir).Path; $changed = $true }
if ($PSBoundParameters.ContainsKey("Gpus")) {
    # checked before it is saved: a wrong list would break every later start. -Gpus "" goes back to the automatic choice.
    $want = $Gpus -replace '\s', ''
    if ($want -and $want -notmatch '^\d+(,\d+)*$') { Write-Host "-Gpus takes card ids like 0,2 (qengine check lists them)"; exit 2 }
    $smiNow = Find-NvidiaSmi
    if ($want -and $smiNow) {
        $have = @(Get-Gpus $smiNow | ForEach-Object { $_.id })
        foreach ($i in ($want -split ',')) {
            if ($have -notcontains [int]$i) { Write-Host "GPU $i does not exist (ids 0..$($have.Count - 1)); settings unchanged"; exit 2 }
        }
    }
    $s.gpus = $want; $changed = $true
}
if ($AllowDisplayCard) { $s.allowDisplayCard = $true; $changed = $true }
if ($NoDisplayCard) { $s.allowDisplayCard = $false; $changed = $true }
if ($Listen) { $s.listen = $Listen; $changed = $true }
if ($MaxConversations) {
    if ($MaxConversations -eq "auto") { $s.maxConversations = "" }
    elseif ($MaxConversations -match '^\d+$' -and [int]$MaxConversations -ge 1 -and [int]$MaxConversations -le 32) { $s.maxConversations = [int]$MaxConversations }
    else { Write-Host "-MaxConversations takes auto or a number from 1 to 32"; exit 2 }
    $changed = $true
}
if ($changed) { Save-Settings $s }

switch ($Command.ToLower()) {
    "check" {
        Invoke-Checks $s | Out-Null
        Say ("{0} error(s), {1} warning(s)" -f $script:Errors, $script:Warnings)
        exit ([int]($script:Errors -gt 0))
    }
    "config" {
        $gpuList = @(Invoke-Checks $s)   # (not $gpus: that is the -Gpus parameter, a string)
        if (-not (Test-Path -LiteralPath $SettingsFile)) { Save-Settings $s }
        Write-Config $s $gpuList
        exit 0
    }
    "start" {
        $gpuList = @(Invoke-Checks $s)   # (not $gpus: that is the -Gpus parameter, a string)
        if ($script:Errors -gt 0) { Write-Host "not starting: fix the errors above"; exit 1 }
        if (-not (Test-Path -LiteralPath $UserConfig)) { Write-Config $s $gpuList }
        Start-Swap $s
        exit 0
    }
    "stop" { Stop-Swap; exit 0 }
    "status" {
        $p = Get-OwnSwap
        Say ("llama-swap: {0}" -f $(if (Test-Swap $s) { "answers on $(Get-SwapUrl $s)" } else { "not answering on $(Get-SwapUrl $s)" }))
        if ($p) { Say "  started by this launcher, PID $($p.Id)" }
        Say "install: $Root"
        Say "data:    $Data (settings.json, config.yaml, logs)"
        Say "logs:    $LogDir (<profile>.log = the model server, llama-swap.log; .1 to .3 are older)"
        Say "models:  $($s.modelsDir)"
        exit 0
    }
    default { Write-Host "unknown command '$Command' (check, config, start, stop, status)"; exit 2 }
}

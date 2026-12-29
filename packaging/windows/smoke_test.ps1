# Smoke test of the Windows package without a GPU (GitHub windows runner, or any Windows machine):
#   1. the zip: the embedded Python imports every server package, server/app.py and qetop.py answer --help,
#      the engine DLLs and cudart are there, no nvml.dll;
#   2. the launcher: `qengine config` against a stand-in nvidia-smi (3 cards, the middle one drives a display) writes a
#      config that llama-swap accepts (it starts and lists the profiles), `qengine stop` ends it;
#   3. the panel: started headless (no browser) from the package's Python, its API answers (machine facts, model list,
#      server status, settings, updates off), the static pages load, --quit ends it;
#   4. the installer (-Setup): silent install into a new folder, files and shortcuts present, silent uninstall removes them.
# Linux (pwsh) runs step 2 with the Linux llama-swap given by -LlamaSwap and step 3 with -PanelPython (a python3 with
# huggingface_hub); steps 1 and 4 need Windows.
# Usage: pwsh packaging/windows/smoke_test.ps1 -Zip QEngine-<v>-win-x64.zip [-Setup QEngine-<v>-win-x64-setup.exe]
#        [-Work dir] [-LlamaSwap path-to-llama-swap] [-Staged dir (an unpacked package instead of -Zip)] [-PanelPython py]
param(
    [string]$Zip = "",
    [string]$Staged = "",
    [string]$Setup = "",
    [string]$Work = "",
    [string]$LlamaSwap = "",
    [string]$PanelPython = ""
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version 2
$onWin = [Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT
if (-not $Work) { $Work = Join-Path ([IO.Path]::GetTempPath()) "qe-smoke" }
if (Test-Path -LiteralPath $Work) { Remove-Item -LiteralPath $Work -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Work | Out-Null
$fails = 0
function Check([bool]$cond, [string]$what) {
    if ($cond) { Write-Host "  PASS  $what" } else { Write-Host "  FAIL  $what" -ForegroundColor Red; $script:fails++ }
}

# ---- 1. the package files
if ($Staged) { $pkg = (Resolve-Path -LiteralPath $Staged).Path }
else {
    Expand-Archive -LiteralPath $Zip -DestinationPath (Join-Path $Work "zip")
    $pkg = (Get-ChildItem -LiteralPath (Join-Path $Work "zip") -Directory | Select-Object -First 1).FullName
}
Write-Host "package: $pkg"
foreach ($f in "build/qflash.dll", "build/qflash_q35.dll", "build/qengine.dll", "build/qmistral5.dll", "build/qmistral5_2.dll", "build/qmistral5_4.dll", "build/qglimmer.dll", "python/python.exe", "server/app.py",
               "server/qetop.py", "llama-swap/llama-swap.exe", "launcher/qengine.ps1", "launcher/claude-local.ps1",
               "launcher/config.template.yaml", "qengine.bat", "claude-local.bat", "qetop.bat", "VERSION",
               "panel/qengine_panel.py", "panel/models.json", "panel/qengine.ico", "panel/static/index.html",
               "panel/static/app.js", "panel/static/md.js", "panel/static/app.css") {
    Check (Test-Path -LiteralPath (Join-Path $pkg $f)) "file $f"
}
Check ([bool](Get-ChildItem -LiteralPath (Join-Path $pkg "build") -Filter "cudart64_*.dll")) "cudart64_*.dll next to the engine DLLs"
Check (-not (Get-ChildItem -LiteralPath $pkg -Recurse -Include "nvml.dll", "nvcuda.dll")) "no driver DLL (nvml.dll / nvcuda.dll)"
Check (-not (Get-ChildItem -LiteralPath $pkg -Recurse -File | Where-Object { $_.Extension -eq ".safetensors" -or $_.Length -gt 1GB })) "no model files"

if ($onWin) {
    $py = Join-Path $pkg "python\python.exe"
    $env:PYTHONUTF8 = "1"
    Check (Test-Path -LiteralPath (Join-Path $pkg "python\pythonw.exe")) "pythonw.exe (the panel shortcut runs without a console)"
    & $py -c "import fastapi, uvicorn, jinja2, tokenizers, numpy, llguidance, pynvml, rich, ctypes, sqlite3, ssl, huggingface_hub; print('imports ok')"
    Check ($LASTEXITCODE -eq 0) "embedded Python imports the server packages"
    $h = & $py (Join-Path $pkg "server\app.py") --help 2>&1 | Out-String
    Check (($LASTEXITCODE -eq 0) -and ($h -match "usage")) "server/app.py --help"
    $h = & $py (Join-Path $pkg "server\qetop.py") --help 2>&1 | Out-String
    Check (($LASTEXITCODE -eq 0) -and ($h -match "usage")) "server/qetop.py --help"
    # the engine DLL's imports resolve (cudart next to it) except the driver's nvcuda.dll, absent on a GPU-less runner:
    # load it with ctypes only where a driver is installed
    if (Test-Path -LiteralPath (Join-Path $env:SystemRoot "System32\nvcuda.dll")) {
        & $py -c "import ctypes,sys; [ctypes.CDLL(sys.argv[1] + '\\' + n) for n in ('qflash.dll','qflash_q35.dll','qengine.dll','qmistral5.dll','qmistral5_2.dll','qmistral5_4.dll','qglimmer.dll')]; print('dll load ok')" (Join-Path $pkg "build")
        Check ($LASTEXITCODE -eq 0) "engine DLLs load (driver present)"
    } else { Write-Host "  SKIP  engine DLL load (no NVIDIA driver on this machine)" }
}

# ---- 2. launcher + generated config + llama-swap
$fake = Join-Path $Work "fake-smi"
New-Item -ItemType Directory -Force -Path $fake | Out-Null
$rows = @("00000000:41:00.0, NVIDIA GeForce RTX 3090, 24576, Disabled, 591.86",
          "00000000:81:00.0, NVIDIA GeForce RTX 3090, 24576, Enabled, 591.86",
          "00000000:82:00.0, NVIDIA GeForce RTX 3090, 24576, Disabled, 591.86")
Set-Content -LiteralPath (Join-Path $fake "rows.txt") -Value $rows
Set-Content -LiteralPath (Join-Path $fake "header.txt") -Value "| NVIDIA-SMI 591.86   Driver Version: 591.86   CUDA Version: 13.1 |"
if ($onWin) {
    $smi = Join-Path $fake "nvidia-smi.cmd"
    Set-Content -LiteralPath $smi -Encoding ascii -Value "@echo off`r`nif `"%~1`"==`"`" (type `"%~dp0header.txt`") else (type `"%~dp0rows.txt`")"
} else {
    $smi = Join-Path $fake "nvidia-smi"
    Set-Content -LiteralPath $smi -Value "#!/bin/sh`nd=`$(dirname `"`$0`")`nif [ -z `"`$1`" ]; then cat `"`$d/header.txt`"; else cat `"`$d/rows.txt`"; fi"
    & chmod +x $smi
}
$env:QE_NVIDIA_SMI = $smi
$env:LOCALAPPDATA = Join-Path $Work "localappdata"
$models = Join-Path $Work "models dir"   # a space in the path on purpose
New-Item -ItemType Directory -Force -Path $models | Out-Null
$launcher = Join-Path $pkg "launcher\qengine.ps1"
$port = 19292
& $launcher config -ModelsDir $models -Listen "127.0.0.1:$port"
Check ($LASTEXITCODE -eq 0) "qengine config (fake 3 cards, display card in the middle)"
$cfgPath = Join-Path $env:LOCALAPPDATA "QEngine\config.yaml"
$cfg = Get-Content -LiteralPath $cfgPath -Raw
Check ($cfg -match 'CUDA_VISIBLE_DEVICES=0,2"') "2-card profiles skip the display card (0,2)"
Check (-not ($cfg -match 'qe-fn-3c-262k:')) "3-card profiles left out without the display-card opt-in"
Check (-not ($cfg -match '\{\{')) "no placeholder left"
Check (-not (($cfg -split "`n" | Where-Object { $_ -notmatch '^\s*#' }) -join "`n" -match '\\')) "forward slashes only (outside comments)"
Check (-not ($cfg -match 'FLASH_MAX_SEQS=') -and ($cfg -match 'QE_MAX_SEQS=4"')) "max conversations automatic: no slot line (27B 1 card keeps 4)"
& $launcher config -AllowDisplayCard -Quiet
$cfg = Get-Content -LiteralPath $cfgPath -Raw
Check ($cfg -match 'qe-fn-3c-262k:' -and $cfg -match 'FLASH_EC_MARGIN_MB=256,1536,256"' -and $cfg -match 'QE_RESERVE_GB=1.5,4,1.5"' -and $cfg -match 'QE_RESERVE_GB=0.8,2.1,0.8"' -and $cfg -match 'GLIMMER_KEEP_GB=0.6,1.5,0.6"') "display-card opt-in: 3-card profiles with its VRAM margins"
& $launcher config -MaxConversations 4 -Quiet
$cfg = Get-Content -LiteralPath $cfgPath -Raw
$nf = ([regex]::Matches($cfg, 'FLASH_MAX_SEQS=4"')).Count
$nq = ([regex]::Matches($cfg, 'QE_MAX_SEQS=4"')).Count
Check ($nf -eq 6 -and $nq -eq 3) "max conversations 4: FLASH_MAX_SEQS in 6 Qwen4 / Flash-Next profiles, QE_MAX_SEQS in 3 27B profiles ($nf, $nq)"
& $launcher config -MaxConversations auto -Quiet
$cfg = Get-Content -LiteralPath $cfgPath -Raw
Check (-not ($cfg -match 'FLASH_MAX_SEQS=')) "max conversations back to automatic"
# one card that drives the display (a typical single-card desktop): the 1-card profiles use it
$rowsAll = Get-Content -LiteralPath (Join-Path $fake "rows.txt")
Set-Content -LiteralPath (Join-Path $fake "rows.txt") -Value "00000000:01:00.0, NVIDIA GeForce RTX 4090, 24564, Enabled, 591.86"
& $launcher config -NoDisplayCard -Quiet
$cfg = Get-Content -LiteralPath $cfgPath -Raw
Check ($LASTEXITCODE -eq 0 -and $cfg -match 'qe-q4-262k:' -and $cfg -match 'CUDA_VISIBLE_DEVICES=0"' -and -not ($cfg -match 'qe-q4-2c-768k:')) "single display card: 1-card profiles use it"
Set-Content -LiteralPath (Join-Path $fake "rows.txt") -Value $rowsAll
& $launcher config -AllowDisplayCard -Quiet

if (-not $onWin -and $LlamaSwap) {
    # Linux: the Linux build of the same llama-swap version parses the same config
    Copy-Item -LiteralPath $LlamaSwap -Destination (Join-Path $pkg "llama-swap/llama-swap.exe") -Force
    & chmod +x (Join-Path $pkg "llama-swap/llama-swap.exe")
}
if ($onWin -or $LlamaSwap) {
    & $launcher start -Quiet
    Check ($LASTEXITCODE -eq 0) "qengine start (llama-swap accepts the generated config)"
    try { $ids = @((Invoke-RestMethod -Uri "http://127.0.0.1:$port/v1/models" -TimeoutSec 5).data | ForEach-Object { $_.id }) } catch { $ids = @() }
    Check ($ids -contains "qe-q4-262k" -and $ids -contains "qe-27b-3c-262k") "llama-swap lists the profiles ($($ids.Count))"
    if ($onWin) { & $launcher stop } else {
        $p = [int](Get-Content -LiteralPath (Join-Path $env:LOCALAPPDATA "QEngine\llama-swap.pid") -Raw)
        Stop-Process -Id $p
    }
    Start-Sleep -Seconds 1
    $up = $true; try { Invoke-RestMethod -Uri "http://127.0.0.1:$port/v1/models" -TimeoutSec 2 | Out-Null } catch { $up = $false }
    Check (-not $up) "llama-swap stopped"
}

# ---- 3. panel (headless)
$ppy = if ($onWin) { Join-Path $pkg "python\python.exe" } else { $PanelPython }
if ($ppy) {
    $pdata = Join-Path $Work "panel-data"
    New-Item -ItemType Directory -Force -Path $pdata | Out-Null
    $pport = 19390
    $swapPort = 19391     # nothing listens there: the panel must report the server as stopped
    $set = @{ modelsDir = (Join-Path $Work "panel models"); updateChecks = $false; listen = "127.0.0.1:$swapPort" }
    [IO.File]::WriteAllText((Join-Path $pdata "settings.json"), ($set | ConvertTo-Json))
    $env:QE_PANEL_DATA = $pdata
    $env:QE_PANEL_NO_REGISTRY = "1"   # the machine's own QEngine settings stay as they are
    $plog = Join-Path $Work "panel.log"
    $sp = @{ FilePath = $ppy; ArgumentList = @("`"$(Join-Path $pkg 'panel/qengine_panel.py')`"", "--no-browser", "--port", $pport)
             PassThru = $true; RedirectStandardOutput = $plog; RedirectStandardError = "$plog.err" }
    if ($onWin) { $sp.WindowStyle = "Hidden" }
    $pp = Start-Process @sp
    $base = "http://127.0.0.1:$pport"
    $up = $false
    for ($i = 0; $i -lt 60 -and -not $up; $i++) {
        Start-Sleep -Milliseconds 500
        try { $up = ((Invoke-RestMethod -Uri "$base/api/ping" -TimeoutSec 2).app -eq "qengine-panel") } catch { Start-Sleep -Milliseconds 1 }   # not up yet
    }
    Check $up "panel starts headless and answers /api/ping"
    if ($up) {
        $sys = Invoke-RestMethod -Uri "$base/api/system" -TimeoutSec 60
        Check ($sys.checks.Count -ge 1) "panel /api/system: $($sys.checks.Count) checks (card check: $(($sys.checks | Where-Object { $_.id -eq 'gpu' }).title))"
        $m = Invoke-RestMethod -Uri "$base/api/models" -TimeoutSec 60
        $grey = @($m.models | Where-Object { -not $_.runnable -and $_.reason })
        Check ($m.models.Count -ge 9 -and $grey.Count -eq @($m.models | Where-Object { -not $_.runnable }).Count) "panel /api/models: $($m.models.Count) models, every greyed-out one says why"
        $st = Invoke-RestMethod -Uri "$base/api/server" -TimeoutSec 10
        Check (-not $st.up -and $st.text -eq "Stopped.") "panel /api/server: Stopped."
        foreach ($ep in "/api/settings", "/api/updates", "/api/connect", "/api/chat/models", "/api/server/logs") {
            $ok = $true; try { Invoke-RestMethod -Uri "$base$ep" -TimeoutSec 20 | Out-Null } catch { $ok = $false }
            Check $ok "panel GET $ep"
        }
        foreach ($pg in "/", "/app.js", "/md.js", "/app.css", "/icon.svg") {
            $r = Invoke-WebRequest -Uri "$base$pg" -TimeoutSec 10 -UseBasicParsing
            Check ($r.StatusCode -eq 200 -and $r.Content.Length -gt 100) "panel page $pg"
        }
        $forbidden = $false
        try { Invoke-RestMethod -Uri "$base/api/settings" -Method Post -Body "{}" -ContentType "application/json" -TimeoutSec 5 | Out-Null }
        catch { $forbidden = $true }
        Check $forbidden "panel refuses a POST without its header"
        $s2 = Invoke-RestMethod -Uri "$base/api/settings" -Method Post -Body '{"maxConversations": 4}' -ContentType "application/json" -Headers @{ "X-QEngine-Panel" = "1" } -TimeoutSec 10
        $saved = Get-Content -LiteralPath (Join-Path $pdata "settings.json") -Raw | ConvertFrom-Json
        Check ($s2.ok -and $saved.maxConversations -eq 4) "panel saves max conversations (settings.json maxConversations = 4)"
    }
    & $ppy (Join-Path $pkg "panel/qengine_panel.py") --quit
    $gone = $pp.WaitForExit(15000)
    Check $gone "panel --quit ends it"
    if (-not $gone) { Stop-Process -Id $pp.Id -Force }
    Remove-Item Env:QE_PANEL_DATA, Env:QE_PANEL_NO_REGISTRY
} else { Write-Host "  SKIP  panel (no -PanelPython off Windows)" }

# ---- 4. installer
if ($Setup -and $onWin) {
    $dir = Join-Path $Work "install dir"
    $p = Start-Process -FilePath $Setup -ArgumentList @("/S", "/D=$dir") -Wait -PassThru
    Check ($p.ExitCode -eq 0) "silent install (exit $($p.ExitCode))"
    Check (Test-Path -LiteralPath (Join-Path $dir "build\qflash.dll")) "installed files"
    Check (Test-Path -LiteralPath (Join-Path $dir "uninstall.exe")) "uninstaller written"
    Check (Test-Path -LiteralPath (Join-Path $dir "panel\qengine_panel.py")) "panel installed"
    Check (Test-Path -LiteralPath (Join-Path ([Environment]::GetFolderPath("Desktop")) "QEngine.lnk")) "desktop shortcut QEngine"
    $sm = Join-Path ([Environment]::GetFolderPath("Programs")) "QEngine"
    Check ((Test-Path -LiteralPath (Join-Path $sm "QEngine.lnk")) -and (Test-Path -LiteralPath (Join-Path $sm "Tools\qetop.lnk"))) "Start menu: QEngine + Tools"
    # the uninstaller copies itself to TEMP and returns at once unless _?= is given
    $p = Start-Process -FilePath (Join-Path $dir "uninstall.exe") -ArgumentList @("/S", "_?=$dir") -Wait -PassThru
    Check ($p.ExitCode -eq 0) "silent uninstall (exit $($p.ExitCode))"
    Check (-not (Test-Path -LiteralPath (Join-Path $dir "build")) -and -not (Test-Path -LiteralPath (Join-Path $dir "panel"))) "uninstall removed the payload"
    Check (-not (Test-Path -LiteralPath (Join-Path ([Environment]::GetFolderPath("Desktop")) "QEngine.lnk"))) "uninstall removed the desktop shortcut"
    $q = Join-Path $Work "not empty"
    New-Item -ItemType Directory -Force -Path $q | Out-Null
    Set-Content -LiteralPath (Join-Path $q "mine.txt") -Value "user file"
    $p = Start-Process -FilePath $Setup -ArgumentList @("/S", "/D=$q") -Wait -PassThru
    Check (($p.ExitCode -ne 0) -and -not (Test-Path -LiteralPath (Join-Path $q "build"))) "installer refuses a non-empty foreign folder"
}

if ($fails) { Write-Host "$fails check(s) failed" -ForegroundColor Red; exit 1 }
Write-Host "all checks passed"

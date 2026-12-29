# GPU check of the QEngine installer (its "Graphics card" page). Read only. Prints one line:
#   OK  |<text>   a supported NVIDIA card with a new enough driver
#   WARN|<text>   a supported card, but the driver is missing or too old (fixable; install continues)
#   FAIL|<text>   no supported card (AMD, Intel incl. integrated, NVIDIA older than RTX 30): install only if insisted
# Supported: compute capability 8.6 / 8.9 (RTX 30 / 40 series and workstation cards of those generations) and 12.x
# (RTX 50 series), the archs the package is built for. The panel (panel/qepanel/catalog.py) applies the same rules.
# "Not installed" is only said when nothing speaks for a driver: no nvidia-smi and no NVIDIA driver version in Windows. An
# nvidia-smi that is there but gives no list is asked once more, then the text says just that (issue 235).
# Tests: QE_NVIDIA_SMI = a stand-in nvidia-smi ("none": there is none); QE_GPU_NAMES = "name1;name2" instead of the CIM query,
# QE_GPU_DRIVER = the driver version that Windows reports for them.
$ErrorActionPreference = "SilentlyContinue"
$MinCuda = [version]"13.1"

function Get-CcFromName([string]$n) {
    $u = $n.ToUpper()
    if ($u -match 'RTX\s*50\d\d|RTX\s*PRO\s*\d+.*BLACKWELL') { return "12.0" }
    if ($u -match 'RTX\s*40\d\d|RTX\s*\d000\s*ADA|\bL40|\bL4\b') { return "8.9" }
    if ($u -match 'RTX\s*30\d\d|RTX\s*A\d{3,4}\b|\bA40\b|\bA10G?\b|\bA16\b') { return "8.6" }
    if ($u -match '\bA100\b|\bA30\b') { return "8.0" }
    if ($u -match '\bH100\b|\bH200\b') { return "9.0" }
    if ($u -match 'RTX\s*20\d\d|TITAN\s*RTX|QUADRO\s*RTX|GTX\s*16\d\d|\bT4\b') { return "7.5" }
    if ($u -match 'GTX\s*10\d\d|TITAN\s*XP?\b|\bP\d{3,4}\b') { return "6.1" }
    if ($u -match 'GTX\s*9\d\d|GTX\s*7\d\d') { return "5.2" }
    return ""
}

function Test-Cc([string]$cc) {
    if (-not $cc) { return $null }
    $p = $cc.Split(".")
    $maj = [int]$p[0]; $min = [int]$p[1]
    return (($maj -eq 8 -and $min -ge 6) -or $maj -eq 12)
}

$winDriver = ""   # the NVIDIA driver version as Windows has it, e.g. 32.0.15.9595
if ($env:QE_GPU_NAMES) { $adapters = @($env:QE_GPU_NAMES.Split(";") | Where-Object { $_ }); $winDriver = "$env:QE_GPU_DRIVER" }
else {
    $video = @(Get-CimInstance Win32_VideoController)
    $adapters = @($video | ForEach-Object { $_.Name } | Where-Object { $_ })
    $winDriver = "$($video | Where-Object { $_.Name -match 'NVIDIA' } | ForEach-Object { $_.DriverVersion } | Where-Object { $_ } | Select-Object -First 1)"
}
$others = @($adapters | Where-Object { $_ -notmatch 'NVIDIA' -and $_ -notmatch 'Microsoft|Hyper-V|Remote|VMware|Virtual' })
$nvAdapters = @($adapters | Where-Object { $_ -match 'NVIDIA' })

$smi = $env:QE_NVIDIA_SMI
if ($smi -eq "none") { $smi = "" }
elseif (-not $smi) {
    $c = Get-Command nvidia-smi.exe
    if ($c) { $smi = $c.Source }
    elseif (Test-Path (Join-Path $env:SystemRoot "System32\nvidia-smi.exe")) { $smi = Join-Path $env:SystemRoot "System32\nvidia-smi.exe" }
    # the setup is a 32-bit program and gets the 32-bit PowerShell, for which System32 is SysWOW64; the real one is Sysnative there
    elseif (Test-Path (Join-Path $env:SystemRoot "Sysnative\nvidia-smi.exe")) { $smi = Join-Path $env:SystemRoot "Sysnative\nvidia-smi.exe" }
}

$cards = @()
$cuda = $null
if ($smi) {
    $rows = @()
    foreach ($try in 1, 2) {
        $rows = @(& $smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits)
        if ($LASTEXITCODE -ne 0) { $rows = @(& $smi --query-gpu=name,memory.total --format=csv,noheader,nounits) }
        if (@($rows | Where-Object { $_ -match ',\s*\d' }).Count) { break }
        if ($try -eq 1) { Start-Sleep -Seconds 2 }
    }
    foreach ($r in $rows) {
        $f = $r -split ',\s*'
        if ($f.Count -lt 2) { continue }
        $cc = if ($f.Count -ge 3 -and $f[2].Trim() -match '^\d+\.\d+$') { $f[2].Trim() } else { Get-CcFromName $f[0] }
        $cards += [pscustomobject]@{ name = $f[0].Trim(); gb = [math]::Round([double]$f[1] / 1024); cc = $cc; ok = (Test-Cc $cc) }
    }
    $hdr = (& $smi) -join "`n"
    # "CUDA Version: 13.1" (older drivers) or "CUDA UMD Version: 13.5" (newer drivers)
    if ($hdr -match 'CUDA(?:\s+UMD)?\s+Version:\s*([0-9]+\.[0-9]+)') { $cuda = [version]$Matches[1] }
}

$otherNote = if ($others.Count) { " Other graphics ($($others -join ', ')) are not used; that is fine." } else { "" }
$good = @($cards | Where-Object { $_.ok -ne $false })
if (-not $cards.Count) {
    if ($nvAdapters.Count) {
        $ok = @($nvAdapters | Where-Object { Test-Cc (Get-CcFromName $_) })
        if ($ok.Count -and ($smi -or $winDriver)) {
            $why = if ($smi) { "nvidia-smi gave no list of cards" } else { "nvidia-smi was not found" }
            $ver = if ($winDriver) { " (Windows reports version $winDriver)" } else { "" }
            Write-Output ("WARN|Found $($ok -join ', '). An NVIDIA driver is there$ver, but its version for CUDA could not be checked: " +
                          "$why. QEngine needs a driver for CUDA $MinCuda or newer; if yours is current, just continue.$otherNote")
            exit 0
        }
        if ($ok.Count) {
            Write-Output ("WARN|Found $($ok -join ', '), but the NVIDIA driver is not installed. Install the current driver " +
                          "from nvidia.com/drivers (before or after QEngine).$otherNote")
            exit 0
        }
        Write-Output ("FAIL|Found $($nvAdapters -join ', '). QEngine needs an NVIDIA RTX 30, 40 or 50 series card; this " +
                      "card is older or not supported.")
        exit 0
    }
    $found = if ($adapters.Count) { $adapters -join ', ' } else { "no graphics card could be read" }
    Write-Output ("FAIL|This computer has: $found. QEngine needs an NVIDIA RTX 30, 40 or 50 series card. AMD and Intel " +
                  "graphics (including graphics built into the processor) are not supported.")
    exit 0
}
if (-not $good.Count) {
    $names = ($cards | ForEach-Object { "$($_.name) (compute capability $($_.cc))" }) -join ', '
    Write-Output ("FAIL|Found $names. QEngine needs an NVIDIA RTX 30, 40 or 50 series card; older cards are not supported.")
    exit 0
}
$groups = $good | Group-Object name, gb | ForEach-Object {
    $g = $_.Group[0]; if ($_.Count -gt 1) { "$($_.Count) x $($g.name) ($($g.gb) GB)" } else { "$($g.name) ($($g.gb) GB)" } }
$list = $groups -join ', '
$bad = @($cards | Where-Object { $_.ok -eq $false } | ForEach-Object { $_.name })
$badNote = if ($bad.Count) { " Not supported and not used: $($bad -join ', ')." } else { "" }
if (-not $cuda -or $cuda -lt $MinCuda) {
    $v = if ($cuda) { "supports CUDA $cuda" } else { "could not be read" }
    Write-Output ("WARN|Found $list. Your NVIDIA driver $v; QEngine needs a driver for CUDA $MinCuda or newer. Update it " +
                  "from nvidia.com/drivers (before or after QEngine).$badNote$otherNote")
    exit 0
}
Write-Output "OK  |Found $list with a driver for CUDA $cuda.$badNote$otherNote"
exit 0

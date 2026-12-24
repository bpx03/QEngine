# claude-local for Windows: Claude Code against the local QEngine behind llama-swap.
# Usage (through claude-local.bat in the install folder):
#   claude-local                       menu: server and thinking level (only the profiles this machine has)
#   claude-local low | xhigh | off | effort                Qwen4-35B-A3B, 1 card, context 262K
#   claude-local 2c | 2c-xhigh | 2c-off | 2c-effort        Qwen4-35B-A3B, 2 cards, TP2 + D3 prefill, context 768K
#   claude-local 1m | 1m-xhigh | 1m-off | 1m-effort        Qwen4-35B-A3B, 2 cards, plain TP2, context 1M
#   claude-local rep | rep-xhigh | rep-off | rep-effort    Qwen4-35B-A3B, 2 cards as 2 replicas, context 262K
#   claude-local fn2 | fn2-xhigh | fn2-off | fn2-effort    Qwen3.8-Flash-Next, 2 cards, context 262K
#   claude-local fn3 | fn3-xhigh | fn3-off | fn3-effort    Qwen3.8-Flash-Next, 3 cards, context 262K
#   claude-local 27 | 27-xhigh | 27-off | 27-effort        Qwen3.8-27B, 1 card, 4 conversations, context 121K
#   claude-local 27-2c | 27-2c-xhigh | ...                 Qwen3.8-27B, 2 cards, context 262K
#   claude-local 27-3c | 27-3c-xhigh | ...                 Qwen3.8-27B, 3 cards, context 262K
#   claude-local m5-3c | m5-3c-xhigh | ...                 Mistral 5 Nano, 3 cards, context 262K (off = low, xhigh = max)
#   claude-local m5-1m | m5-1m-xhigh | ...                 Mistral 5 Nano, 3 cards, K/V rows in host RAM, context 1M
#   claude-local m5-2c | m5-2c-xhigh | ...                 Mistral 5 Nano, 2 cards, context 262K
#   claude-local m5-4c | m5-4c-xhigh | ...                 Mistral 5 Nano, 4 cards from 16 GB, context 262K
#   claude-local gl | gl-xhigh | ...                       Muse Glimmer 1.5 30B, 1 card, context 262K (off = low)
#   claude-local gl-2c | gl-3c | ...                       Muse Glimmer 1.5 30B, 2 or 3 cards, context 262K
#   claude-local low -p "prompt" [other claude args]       (a profile first, then Claude Code's own arguments)
# In the session, /model switches the thinking level without restarting the server:
#   Opus (and Fable) = effort from /model's effort setting, Sonnet = thinking low, Haiku = thinking off.
# llama-swap is started in the background (qengine start) if it does not answer; it keeps running after Claude Code
# exits (qengine stop ends it).
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Data = Join-Path $env:LOCALAPPDATA "QEngine"
$listen = "127.0.0.1:9292"
$sf = Join-Path $Data "settings.json"
if (Test-Path -LiteralPath $sf) {
    $j = Get-Content -LiteralPath $sf -Raw | ConvertFrom-Json
    if ($j.PSObject.Properties["listen"] -and $j.listen) { $listen = $j.listen }
}
$Url = "http://$listen"

# ---- profiles: server base name, context, thinking variant
$servers = @{
    ""      = @{ base = "qe-q4";     ctx = 262144;  tag = "262k"; desc = "Qwen4-35B-A3B, 1 card, context 262K" }
    "2c"    = @{ base = "qe-q4-2c";  ctx = 786432;  tag = "768k"; desc = "Qwen4-35B-A3B, 2 cards, TP2 + D3 prefill, context 768K" }
    "1m"    = @{ base = "qe-q4-tp2"; ctx = 1048576; tag = "1m";   desc = "Qwen4-35B-A3B, 2 cards, plain TP2, context 1M" }
    "rep"   = @{ base = "qe-q4-rep"; ctx = 262144;  tag = "262k"; desc = "Qwen4-35B-A3B, 2 cards as 2 replicas, context 262K" }
    "fn2"   = @{ base = "qe-fn-2c";  ctx = 262144;  tag = "262k"; desc = "Flash-Next, 2 cards, context 262K" }
    "fn3"   = @{ base = "qe-fn-3c";  ctx = 262144;  tag = "262k"; desc = "Flash-Next, 3 cards, context 262K" }
    "27"    = @{ base = "qe-27b";    ctx = 121856;  tag = "120k"; desc = "Qwen3.8-27B, 1 card, 4 conversations, context 121K" }
    "27-2c" = @{ base = "qe-27b-2c"; ctx = 262144;  tag = "262k"; desc = "Qwen3.8-27B, 2 cards, context 262K" }
    "27-3c" = @{ base = "qe-27b-3c"; ctx = 262144;  tag = "262k"; desc = "Qwen3.8-27B, 3 cards, context 262K" }
    "m5-3c" = @{ base = "qe-m5-3c";  ctx = 262144;  tag = "262k"; desc = "Mistral 5 Nano, 3 cards, context 262K" }
    "m5-1m" = @{ base = "qe-m5-3c";  ctx = 1048576; tag = "1m";   desc = "Mistral 5 Nano, 3 cards, K/V rows in host RAM, context 1M" }
    "m5-2c" = @{ base = "qe-m5-2c";  ctx = 262144;  tag = "262k"; desc = "Mistral 5 Nano, 2 cards, context 262K" }
    "m5-4c" = @{ base = "qe-m5-4c";  ctx = 262144;  tag = "262k"; desc = "Mistral 5 Nano, 4 cards from 16 GB, context 262K" }
    "gl"    = @{ base = "qe-gl";     ctx = 262144;  tag = "262k"; desc = "Muse Glimmer 1.5 30B, 1 card, context 262K" }
    "gl-2c" = @{ base = "qe-gl-2c";  ctx = 262144;  tag = "262k"; desc = "Muse Glimmer 1.5 30B, 2 cards from 16 GB, context 262K" }
    "gl-3c" = @{ base = "qe-gl-3c";  ctx = 262144;  tag = "262k"; desc = "Muse Glimmer 1.5 30B, 3 cards, context 262K" }
}
$modes = @("low", "xhigh", "off", "effort")
function Parse-Profile([string]$p) {
    $p = $p.ToLower()
    foreach ($s in "2c", "1m", "rep", "fn2", "fn3", "27-2c", "27-3c", "27", "m5-3c", "m5-1m", "m5-2c", "m5-4c", "gl-2c", "gl-3c", "gl") {
        if ($p -eq $s) { return @($s, "low") }
        foreach ($m in $modes) { if ($p -eq "$s-$m") { return @($s, $m) } }
    }
    if ($modes -contains $p) { return @("", $p) }
    return $null
}

# ---- llama-swap: start it through the launcher when it does not answer
function Test-Swap { try { Invoke-RestMethod -Uri "$Url/v1/models" -TimeoutSec 2 | Out-Null; return $true } catch { return $false } }
if (-not (Test-Swap)) {
    & (Join-Path $here "qengine.ps1") start
    if (-not (Test-Swap)) { Write-Error "llama-swap does not answer on $Url (see qengine check)"; exit 1 }
}
$have = @()
try { $have = @((Invoke-RestMethod -Uri "$Url/v1/models" -TimeoutSec 5).data | ForEach-Object { $_.id }) } catch { $have = @() }   # no list: offer every profile
function Has([string]$key) { $s = $servers[$key]; return ($have.Count -eq 0) -or ($have -contains "$($s.base)-$($s.tag)") }

$rest = @($args)
$prof = $null
if ($rest.Count -gt 0) { $prof = Parse-Profile ([string]$rest[0]); if ($prof) { $rest = @($rest | Select-Object -Skip 1) } }
if (-not $prof) {
    $printMode = ($rest -contains "-p") -or ($rest -contains "--print")
    $menu = @(foreach ($k in "", "2c", "1m", "rep", "fn2", "fn3", "27", "27-2c", "27-3c", "m5-3c", "m5-1m", "m5-2c", "m5-4c", "gl", "gl-2c", "gl-3c") {
        if (Has $k) { foreach ($m in "low", "xhigh", "off") { , @($k, $m) } }
    })
    if (-not $menu.Count) { Write-Error "llama-swap lists none of the QEngine profiles (run qengine config)"; exit 1 }
    if (-not $printMode -and -not [Console]::IsInputRedirected) {
        Write-Host "claude-local: choose the server and the thinking level (Enter = 1)"
        for ($i = 0; $i -lt $menu.Count; $i++) {
            Write-Host ("  {0,2}) {1,-7} {2}" -f ($i + 1), $menu[$i][1], $servers[$menu[$i][0]].desc)
        }
        $ans = Read-Host "choice"
        $k = 1
        if ($ans -match '^\d+$') { $k = [int]$ans }
        if ($k -lt 1 -or $k -gt $menu.Count) { $k = 1 }
        $prof = $menu[$k - 1]
    } else {
        $prof = $menu[0]
    }
}
if (-not (Has $prof[0])) { Write-Error "profile '$($prof[0])-$($prof[1])' is not in this machine's config (not enough cards?)"; exit 1 }
$srv = $servers[$prof[0]]
$mode = $prof[1]
$base = "$($srv.base)-$($srv.tag)"
function Get-ModelAlias([string]$m) { if ($m -eq "effort") { return $base } return "$($srv.base)-$m-$($srv.tag)" }
$model = Get-ModelAlias $mode
$ctx = $srv.ctx
$reserve = [Math]::Max([int]($ctx / 16), 8192)

# ---- Claude Code (a nested session must not inherit the outer one's variables)
foreach ($v in "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SESSION_ID") { Remove-Item "env:$v" -ErrorAction SilentlyContinue }
$env:ANTHROPIC_BASE_URL = $Url
$env:ANTHROPIC_AUTH_TOKEN = "dummy"
$env:ANTHROPIC_DEFAULT_OPUS_MODEL = Get-ModelAlias "effort"
$env:ANTHROPIC_DEFAULT_FABLE_MODEL = Get-ModelAlias "effort"
$env:ANTHROPIC_DEFAULT_SONNET_MODEL = Get-ModelAlias "low"
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = Get-ModelAlias "off"
$env:CLAUDE_CODE_SUBAGENT_MODEL = $model
$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = "$ctx"
$env:CLAUDE_CODE_AUTO_COMPACT_WINDOW = "$($ctx - $reserve)"     # compact before the server's limit
$env:CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS = "8"
$env:CLAUDE_CODE_ATTRIBUTION_HEADER = "0"                         # fixed system prompt = prefix-cache hits
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
$env:DISABLE_TELEMETRY = "1"
$env:CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS = "1"                 # no beta fields the local server doesn't know
$env:API_TIMEOUT_MS = "1800000"
$env:CLAUDE_STREAM_IDLE_TIMEOUT_MS = "1800000"                    # the stream is silent while a long prompt prefills
$env:CLAUDE_CODE_MAX_OUTPUT_TOKENS = "128000"

if (-not (Get-Command claude -ErrorAction SilentlyContinue)) { Write-Error "Claude Code (claude) is not on PATH"; exit 1 }
Write-Host "Model $model ($($srv.desc), thinking $mode); context $ctx (compacts at $($ctx - $reserve))."
& claude --model $model @rest
exit $LASTEXITCODE

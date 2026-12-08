# Shared helpers of the Windows packaging scripts (build side, not shipped in the package).
Set-StrictMode -Version Latest

function Read-Pins([string]$Path) {
    # pins.env: KEY=VALUE lines, '#' comments
    $pins = @{}
    foreach ($line in Get-Content -LiteralPath $Path) {
        if ($line -match '^\s*#' -or $line -notmatch '=') { continue }
        $k, $v = $line -split '=', 2
        $pins[$k.Trim()] = $v.Trim()
    }
    return $pins
}

function Get-Checked([string]$Url, [string]$Dest, [string]$Sha256) {
    # download $Url to $Dest unless a file with the right hash is already there; stop on a hash mismatch
    if ((Test-Path -LiteralPath $Dest) -and ((Get-FileHash -Algorithm SHA256 -LiteralPath $Dest).Hash -eq $Sha256.ToUpper())) {
        return
    }
    Write-Host "download $Url"
    $ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is many times slower with the progress bar
    Invoke-WebRequest -Uri $Url -OutFile $Dest -UseBasicParsing
    $got = (Get-FileHash -Algorithm SHA256 -LiteralPath $Dest).Hash
    if ($got -ne $Sha256.ToUpper()) {
        Remove-Item -LiteralPath $Dest -Force
        throw "SHA-256 mismatch for ${Url}: expected $Sha256, got $got"
    }
}

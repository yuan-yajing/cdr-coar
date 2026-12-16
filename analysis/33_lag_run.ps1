# 33 - Run the lag trial of the article's fire chain (33_lag_chain.py), three chains in parallel.
# Usage: powershell -File 33_lag_run.ps1 A|B|C
#   A  04e under lag (33_lag_coupling.ps1), then 10 (fuel ceilings)
#   B  07 evidence inputs, then 11 evidence inputs (needs B's 07)
#   C  07 illustrative inputs, then 07b (needs C's 07)
param([string]$chain)
$ErrorActionPreference = "Continue"
$py = "$env:USERPROFILE\AppData\Local\Programs\Python\Python312\python.exe"
$an = "D:\download\CoaR\analysis"; $out = "D:\download\CoaR\out"
Set-Location $an
function Invoke-Step($name, $log, [string[]]$args2) {
    $t = Get-Date
    Write-Output "$(Get-Date -Format HH:mm:ss) start $name"
    & $py -E -P @args2 2>&1 | Out-File -Encoding utf8 (Join-Path $out $log)
    Write-Output "$(Get-Date -Format HH:mm:ss) end $name exit $LASTEXITCODE ($([int]((Get-Date) - $t).TotalSeconds) s)"
}
if ($chain -eq "A") {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $an "33_lag_coupling.ps1")
    Write-Output "$(Get-Date -Format HH:mm:ss) end 04e lag"
    Invoke-Step "10 lag" "33_run_10.log" @("33_lag_chain.py", "10")
}
if ($chain -eq "B") {
    Invoke-Step "07 evidence lag" "33_run_07e.log" @("33_lag_chain.py", "07e")
    Invoke-Step "11 evidence lag" "33_run_11e.log" @("33_lag_chain.py", "11e")
}
if ($chain -eq "C") {
    Invoke-Step "07 lag" "33_run_07.log" @("33_lag_chain.py", "07")
    Invoke-Step "07b lag" "33_run_07b.log" @("33_lag_chain.py", "07b")
}
Write-Output "$(Get-Date -Format HH:mm:ss) chain $chain done"

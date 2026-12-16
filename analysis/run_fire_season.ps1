# Rerun of the analyses that depend on the conversion to fire-season warming (14_fire_season_ratio.py).
# Usage: powershell -File run_fire_season.ps1 A|B|C   (three chains run in parallel)
#   A  04e (coupled simulator, observed sensitivities obsA/B/C), then 03 (process sensitivities)
#   B  13 07 (portfolio, evidence inputs), 09 (century responses), 10 (fuel ceilings), flag, 13 11
#   C  07 (portfolio, illustrative inputs), 07b (convexity), wait for B's flag, 11 (illustrative)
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
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $an "04e_m1_coupling.ps1")
    Write-Output "$(Get-Date -Format HH:mm:ss) end 04e"
    Remove-Item Env:COAR_CASES, Env:COAR_TAG, Env:COAR_B -ErrorAction SilentlyContinue
    Invoke-Step "03 process" "03_run.log" @("03_coupled_simulator.py")
}
if ($chain -eq "B") {
    Invoke-Step "13 07 evidence" "13_run_07.log" @("13_evidence_rerun.py", "07")
    Remove-Item Env:COAR_TAG, Env:COAR_GMAX -ErrorAction SilentlyContinue
    Invoke-Step "09" "09_run.log" @("09_warming_hazard.py")
    Invoke-Step "10" "10_run.log" @("10_saturating.py")
    New-Item -ItemType File -Force (Join-Path $out "_done_10.flag") | Out-Null
    Invoke-Step "13 11 evidence" "13_run_11.log" @("13_evidence_rerun.py", "11")
}
if ($chain -eq "C") {
    Remove-Item Env:COAR_TAG, Env:COAR_GMAX -ErrorAction SilentlyContinue
    Invoke-Step "07 illustrative" "07_run.log" @("07_portfolio.py")
    Invoke-Step "07b" "07b_run.log" @("07b_convexity.py")
    while (-not (Test-Path (Join-Path $out "_done_10.flag"))) { Start-Sleep -Seconds 20 }
    Remove-Item Env:COAR_GMAX -ErrorAction SilentlyContinue
    Invoke-Step "11 illustrative" "11_run.log" @("11_portfolio_warming.py")
}
Write-Output "$(Get-Date -Format HH:mm:ss) chain $chain done"

# 33 - 04e (coupled simulator, kappa = 1 case set) with the lag fire sensitivities of out/m1_b_lag.json
# (33_lag_chain.py inputs). Same as 04e_m1_coupling.ps1 except the json and the '_lag' tags; 04e is not edited.
#   obsA_lag  fire f (lag, interannual total effect), other 0.29 (process models)
#   obsB_lag  fire f (lag), other o (observed, cur: unchanged)
#   obsC_lag  fire f_detr (lag, detrended), other 0.29
# Outputs: D:/download/CoaR/out/03_coupled_simulator_obsA_lag.txt etc.
$py = "$env:USERPROFILE\AppData\Local\Programs\Python\Python312\python.exe"
$b = Get-Content "D:\download\CoaR\out\m1_b_lag.json" -Raw | ConvertFrom-Json
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$f = $b.f.ToString("0.0000", $inv); $o = $b.o.ToString("0.0000", $inv); $fd = $b.f_detr.ToString("0.0000", $inv)
$env:COAR_CASES = "physical"
$runs = @{ "_obsA_lag" = "{`"f`": $f, `"o`": 0.29}"; "_obsB_lag" = "{`"f`": $f, `"o`": $o}"; "_obsC_lag" = "{`"f`": $fd, `"o`": 0.29}" }
foreach ($tag in @("_obsA_lag", "_obsB_lag", "_obsC_lag")) {
    $env:COAR_TAG = $tag
    $env:COAR_B = $runs[$tag]
    Write-Output "$tag COAR_B = $($runs[$tag])"
    & $py -I "D:\download\CoaR\analysis\03_coupled_simulator.py" 2>$null | Out-File -Encoding utf8 "D:\download\CoaR\out\03_run$tag.log"
}
Remove-Item Env:COAR_CASES, Env:COAR_TAG, Env:COAR_B

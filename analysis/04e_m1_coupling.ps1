# 04e - Coupled simulator (script 03, kappa = 1 case set) with observed temperature sensitivities from M1 (04d).
# Sensitivities are per K of global warming (regional ones times the fire-season ratio of 14), uniform over cells,
# read from out/m1_b.json (04d):
#   obsA  fire f (interannual total effect), other 0.29 (process models; observed estimate is negative)
#   obsB  fire f, other o (both observed, interannual)
#   obsC  fire f_detr (detrended interannual: treg with a linear trend term), other 0.29 (process models)
# Outputs: D:/download/CoaR/out/03_coupled_simulator_obsA.txt etc.
$py = "$env:USERPROFILE\AppData\Local\Programs\Python\Python312\python.exe"
$b = Get-Content "D:\download\CoaR\out\m1_b.json" -Raw | ConvertFrom-Json
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$f = $b.f.ToString("0.0000", $inv); $o = $b.o.ToString("0.0000", $inv); $fd = $b.f_detr.ToString("0.0000", $inv)
$env:COAR_CASES = "physical"
$runs = @{ "_obsA" = "{`"f`": $f, `"o`": 0.29}"; "_obsB" = "{`"f`": $f, `"o`": $o}"; "_obsC" = "{`"f`": $fd, `"o`": 0.29}" }
foreach ($tag in @("_obsA", "_obsB", "_obsC")) {
    $env:COAR_TAG = $tag
    $env:COAR_B = $runs[$tag]
    Write-Output "$tag COAR_B = $($runs[$tag])"
    & $py -I "D:\download\CoaR\analysis\03_coupled_simulator.py" 2>$null | Out-File -Encoding utf8 "D:\download\CoaR\out\03_run$tag.log"
}
Remove-Item Env:COAR_CASES, Env:COAR_TAG, Env:COAR_B

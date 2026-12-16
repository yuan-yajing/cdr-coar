# 08c - Rolling INLA fits of the fire history model under the lag convention, for the retrospective buffer test of
# the history versions (08c_retro_hist_lag.py): 36_cox_hist_fit_lag.R <ev_fire|sev_fire> hist <last>, last training
# year 2010-2021 (2015 and 2022 exist from 36). Writes out/m1lag_<resp>_hist_<last>_*.csv; the cur fits (m1_*) are
# not touched. Existing fits are skipped. Three at a time, 8 threads each (as 08a_fits.ps1).
$rs = "C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
$an = "D:\download\CoaR\analysis"
$out = "D:\download\CoaR\out"
$jobs = @()
foreach ($last in 2010..2021) {
    foreach ($r in @("ev_fire", "sev_fire")) {
        if (-not (Test-Path (Join-Path $out ("m1lag_{0}_hist_{1}_fixed.csv" -f $r, $last)))) {
            $jobs += , @($r, "$last")
        }
    }
}
"fits to run: $($jobs.Count)"
$running = @()
foreach ($j in $jobs) {
    while (($running | Where-Object { -not $_.HasExited }).Count -ge 3) { Start-Sleep -Seconds 3 }
    $log = Join-Path $out ("08c_{0}_hist_{1}.log" -f $j[0], $j[1])
    $running += Start-Process -FilePath $rs -ArgumentList @((Join-Path $an "36_cox_hist_fit_lag.R"), $j[0], "hist", $j[1]) `
        -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError ($log + ".err")
}
$running | ForEach-Object { $_.WaitForExit() }
$miss = 0
foreach ($j in $jobs) {
    if (-not (Test-Path (Join-Path $out ("m1lag_{0}_hist_{1}_fixed.csv" -f $j[0], $j[1])))) { "MISSING $($j -join ' ')"; $miss++ }
}
"done, missing $miss"

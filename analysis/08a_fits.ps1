# 08a - Rolling INLA fits for the retrospective buffer test (08a_retro_buffer.py): last training year 2010-2021,
#   cox_m1   04c_m1_fit.R  <resp> mediated <last>
#   cox_hist 05b_cox_hist_fit.R <resp> hist <last>
# (2015 and 2022 exist from 05/05c; existing fits are skipped). Three at a time, 8 threads each.
$rs = "C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
$an = "D:\download\CoaR\analysis"
$out = "D:\download\CoaR\out"
$jobs = @()
foreach ($last in 2010..2021) {
    foreach ($r in @("ev_fire", "sev_fire", "ev_other", "sev_other")) {
        foreach ($sp in @(@("04c_m1_fit.R", "mediated"), @("05b_cox_hist_fit.R", "hist"))) {
            $tag = if ($last -eq 2022) { "" } else { "_$last" }
            if (-not (Test-Path (Join-Path $out ("m1_{0}_{1}{2}_fixed.csv" -f $r, $sp[1], $tag)))) {
                $jobs += , @($sp[0], $r, $sp[1], "$last")
            }
        }
    }
}
"fits to run: $($jobs.Count)"
$running = @()
foreach ($j in $jobs) {
    while (($running | Where-Object { -not $_.HasExited }).Count -ge 3) { Start-Sleep -Seconds 3 }
    $log = Join-Path $out ("08a_{0}_{1}_{2}.log" -f $j[1], $j[2], $j[3])
    $running += Start-Process -FilePath $rs -ArgumentList @((Join-Path $an $j[0]), $j[1], $j[2], $j[3]) -NoNewWindow -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError ($log + ".err")
}
$running | ForEach-Object { $_.WaitForExit() }
$miss = 0
foreach ($j in $jobs) {
    $tag = "_" + $j[3]
    if (-not (Test-Path (Join-Path $out ("m1_{0}_{1}{2}_fixed.csv" -f $j[1], $j[2], $tag)))) { "MISSING $($j -join ' ')"; $miss++ }
}
"done, missing $miss"

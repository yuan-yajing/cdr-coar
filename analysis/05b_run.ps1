# 05b - Run the INLA history fits (05b_cox_hist_fit.R), three at a time (8 threads each).
#   hist      last 2015 (out-of-sample test) and 2022 (rates for the CoaR engine), 4 responses each
#   histcell  2022, 4 responses (history coefficients with cell frailty)
# Logs: D:/download/CoaR/out/05b_<response>_<spec>_<last>.log
$rs = "C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
$script = "D:\download\CoaR\analysis\05b_cox_hist_fit.R"
$out = "D:\download\CoaR\out"
$jobs = @()
foreach ($r in @("ev_fire", "sev_fire", "ev_other", "sev_other")) {
    $jobs += , @($r, "hist", "2015")
    $jobs += , @($r, "hist", "2022")
    $jobs += , @($r, "histcell", "2022")
}
$running = @()
foreach ($j in $jobs) {
    while (($running | Where-Object { -not $_.HasExited }).Count -ge 3) { Start-Sleep -Seconds 5 }
    $log = Join-Path $out ("05b_{0}_{1}_{2}.log" -f $j[0], $j[1], $j[2])
    $running += Start-Process -FilePath $rs -ArgumentList @($script, $j[0], $j[1], $j[2]) -NoNewWindow -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError ($log + ".err")
}
$running | ForEach-Object { $_.WaitForExit() }
Get-Content (Join-Path $out "05b_*.log")

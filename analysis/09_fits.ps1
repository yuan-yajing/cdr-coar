# 09 - Rolling INLA fits of spec medtrend (09_fit.R), last training year 2010-2022, four responses; three at a time.
$rs = "C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
$an = "D:\download\CoaR\analysis"
$out = "D:\download\CoaR\out"
$jobs = @()
foreach ($last in 2010..2022) {
    foreach ($r in @("ev_fire", "sev_fire", "ev_other", "sev_other")) {
        $tag = if ($last -eq 2022) { "" } else { "_$last" }
        if (-not (Test-Path (Join-Path $out ("m1_{0}_medtrend{1}_fixed.csv" -f $r, $tag)))) { $jobs += , @($r, "$last", $tag) }
    }
}
"fits to run: $($jobs.Count)"
$running = @()
foreach ($j in $jobs) {
    while (($running | Where-Object { -not $_.HasExited }).Count -ge 3) { Start-Sleep -Seconds 3 }
    $log = Join-Path $out ("09_{0}_medtrend_{1}.log" -f $j[0], $j[1])
    $running += Start-Process -FilePath $rs -ArgumentList @((Join-Path $an "09_fit.R"), $j[0], "medtrend", $j[1]) -NoNewWindow `
        -PassThru -RedirectStandardOutput $log -RedirectStandardError ($log + ".err")
}
$running | ForEach-Object { $_.WaitForExit() }
$miss = @($jobs | Where-Object { -not (Test-Path (Join-Path $out ("m1_{0}_medtrend{1}_fixed.csv" -f $_[0], $_[2]))) })
"done, missing $($miss.Count)"

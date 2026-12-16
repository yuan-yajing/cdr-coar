# 30a - M1 mediated/medtrend fits (30a_m1_mediated_region.R) for the given regions: 4 responses x 2 specs x cur/lag, three at a time.
# Usage: powershell -File 30a_fits.ps1 pilot se_australia mediterranean
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Regions)
$rs = "C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
$an = "D:\download\CoaR\analysis"
$out = "D:\download\CoaR\out"
$jobs = @()
foreach ($g in $Regions) {
    foreach ($c in @("cur", "lag")) {
        foreach ($s in @("mediated", "medtrend")) {
            foreach ($r in @("ev_fire", "sev_fire", "ev_other", "sev_other")) {
                $f = Join-Path $out ("m1r_{0}_{1}_{2}_{3}_fixed.csv" -f $g, $c, $r, $s)
                if (-not (Test-Path $f)) { $jobs += , @($g, $r, $s, $c) }
            }
        }
    }
}
"fits to run: $($jobs.Count)"
$running = @()
foreach ($j in $jobs) {
    while (($running | Where-Object { -not $_.HasExited }).Count -ge 3) { Start-Sleep -Seconds 3 }
    $log = Join-Path $out ("30a_{0}_{1}_{2}_{3}.log" -f $j[0], $j[3], $j[1], $j[2])
    $running += Start-Process -FilePath $rs -ArgumentList @((Join-Path $an "30a_m1_mediated_region.R"), $j[0], $j[1], $j[2], $j[3]) `
        -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError ($log + ".err")
}
$running | ForEach-Object { $_.WaitForExit() }
$miss = @($jobs | Where-Object { -not (Test-Path (Join-Path $out ("m1r_{0}_{1}_{2}_{3}_fixed.csv" -f $_[0], $_[3], $_[1], $_[2]))) })
"done, missing $($miss.Count)"
$miss | ForEach-Object { "  missing: " + ($_ -join " ") }

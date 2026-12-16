# 32a - Rolling refits for the retrospective buffer test of the new regions (design of 08a / 09, CDR script 111):
# for each test year Y = 2011..2022 the models are refitted on 2001..Y-1. Fits: the article's Cox model (28b, clim)
# and M1 mediated / medtrend (30a) in both temperature conventions, 4 responses each. The 2022 fits exist already.
# The pilot is refitted the same way (cur reproduces the article's rolling fits; lag is new), so that 32b can check
# its pilot cur results against 09's retrospective test.
# Usage: powershell -File 32a_rolling_fits.ps1 [-Par n, default 2] [-Regions a,b]   (default se_australia,mediterranean)
param([int]$Par = 2, [string[]]$Regions = @("se_australia", "mediterranean"))
$rs = "C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
$an = "D:\download\CoaR\analysis"
$out = "D:\download\CoaR\out"
$jobs = @()
foreach ($g in $Regions) {
    foreach ($l in 2010..2021) {
        foreach ($r in @("ev_fire", "sev_fire", "ev_other", "sev_other")) {
            $f = Join-Path $out ("coxr_{0}_{1}_{2}_60_clim_fixed.csv" -f $g, $r, $l)
            if (-not (Test-Path $f)) { $jobs += , @("28b_cox_fit_region.R", @($g, $r, "$l", "clim"), $f) }
            foreach ($c in @("cur", "lag")) {
                foreach ($s in @("mediated", "medtrend")) {
                    $f = Join-Path $out ("m1r_{0}_{1}_{2}_{3}_{4}_fixed.csv" -f $g, $c, $r, $s, $l)
                    if (-not (Test-Path $f)) { $jobs += , @("30a_m1_mediated_region.R", @($g, $r, $s, $c, "$l"), $f) }
                }
            }
        }
    }
}
"fits to run: $($jobs.Count)"
$running = @()
foreach ($j in $jobs) {
    while (@($running | Where-Object { -not $_.HasExited }).Count -ge $Par) { Start-Sleep -Seconds 2 }
    $log = Join-Path $out ("32a_" + (($j[1]) -join "_") + ".log")
    $running += Start-Process -FilePath $rs -ArgumentList (@((Join-Path $an $j[0])) + $j[1]) `
        -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError ($log + ".err")
}
# wait by polling HasExited (WaitForExit on these handles raised "Access is denied" in 30a_fits.ps1)
while (@($running | Where-Object { -not $_.HasExited }).Count -gt 0) { Start-Sleep -Seconds 5 }
$miss = @($jobs | Where-Object { -not (Test-Path $_[2]) })
"done, missing $($miss.Count)"
$miss | ForEach-Object { "  missing: " + ($_[1] -join " ") }

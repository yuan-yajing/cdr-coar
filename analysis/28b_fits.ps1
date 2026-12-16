# 28b - Regional Cox fits (28b_cox_fit_region.R, covariates clim): 4 responses x training ends 2022 (base rate)
# and 2015 (out-of-sample check on 2016-2022, as CDR 105), three at a time. The pilot gets the 2022 fits only, as
# the interface check against the article's fits.
# Usage: powershell -File 28b_fits.ps1 pilot se_australia mediterranean
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Regions)
$rs = "C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
$an = "D:\download\CoaR\analysis"
$out = "D:\download\CoaR\out"
$jobs = @()
foreach ($g in $Regions) {
    $lasts = if ($g -eq "pilot") { @("2022") } else { @("2022", "2015") }
    foreach ($l in $lasts) {
        foreach ($r in @("ev_fire", "sev_fire", "ev_other", "sev_other")) {
            $f = Join-Path $out ("coxr_{0}_{1}_{2}_60_clim_fixed.csv" -f $g, $r, $l)
            if (-not (Test-Path $f)) { $jobs += , @($g, $r, $l) }
        }
    }
}
"fits to run: $($jobs.Count)"
$running = @()
foreach ($j in $jobs) {
    while (($running | Where-Object { -not $_.HasExited }).Count -ge 3) { Start-Sleep -Seconds 3 }
    $log = Join-Path $out ("28b_{0}_{1}_{2}.log" -f $j[0], $j[1], $j[2])
    $running += Start-Process -FilePath $rs -ArgumentList @((Join-Path $an "28b_cox_fit_region.R"), $j[0], $j[1], $j[2], "clim") `
        -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError ($log + ".err")
}
$running | ForEach-Object { $_.WaitForExit() }
$miss = @($jobs | Where-Object { -not (Test-Path (Join-Path $out ("coxr_{0}_{1}_{2}_60_clim_fixed.csv" -f $_[0], $_[1], $_[2]))) })
"done, missing $($miss.Count)"
$miss | ForEach-Object { "  missing: " + ($_ -join " ") }

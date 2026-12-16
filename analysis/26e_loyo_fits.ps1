# 26e - Leave-one-year-out M1 fits (26c with a dropped year): fire frequency and severity, spec total, both
# conventions, every year 2001-2022, for the given regions; three at a time. Tests whether one season (south-east
# Australia 2020, 31.9% of its 22-year fire loss) decides the regional temperature slope; the pilot is run the same
# way so the regions are compared on equal terms.
# Usage: powershell -File 26e_loyo_fits.ps1 pilot se_australia
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Regions)
$rs = "C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
$an = "D:\download\CoaR\analysis"
$out = "D:\download\CoaR\out"
$jobs = @()
foreach ($g in $Regions) {
    foreach ($c in @("lag", "cur")) {
        foreach ($y in 2001..2022) {
            foreach ($r in @("ev_fire", "sev_fire")) {
                $f = Join-Path $out ("m1r_{0}_{1}_{2}_total_drop{3}_fixed.csv" -f $g, $c, $r, $y)
                if (-not (Test-Path $f)) { $jobs += , @($g, $r, $c, "$y") }
            }
        }
    }
}
"fits to run: $($jobs.Count)"
$running = @()
foreach ($j in $jobs) {
    while (($running | Where-Object { -not $_.HasExited }).Count -ge 3) { Start-Sleep -Seconds 3 }
    $log = Join-Path $out ("26e_{0}_{1}_{2}_drop{3}.log" -f $j[0], $j[2], $j[1], $j[3])
    $running += Start-Process -FilePath $rs -ArgumentList @((Join-Path $an "26c_m1_fit_region.R"), $j[0], $j[1], "total", $j[2], "2022", $j[3]) `
        -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError ($log + ".err")
}
$running | ForEach-Object { $_.WaitForExit() }
$miss = @($jobs | Where-Object { -not (Test-Path (Join-Path $out ("m1r_{0}_{1}_{2}_total_drop{3}_fixed.csv" -f $_[0], $_[2], $_[1], $_[3]))) })
"done, missing $($miss.Count)"

Write-Host "Checking dataset files..." -ForegroundColor Cyan

$checks = @(
    ".\data\raw\support2\support2.csv",
    ".\data\raw\mimic-iv-demo\hosp\admissions.csv.gz",
    ".\data\raw\mimic-iv-demo\hosp\patients.csv.gz",
    ".\data\raw\mimic-iv-demo\icu\icustays.csv.gz",
    ".\data\raw\mimic-iv-demo\icu\chartevents.csv.gz",
    ".\data\raw\mimic-iv-demo\icu\d_items.csv.gz"
)

$failed = $false
foreach ($file in $checks) {
    if (Test-Path $file) {
        Write-Host "[OK]      $file" -ForegroundColor Green
    } else {
        Write-Host "[MISSING] $file" -ForegroundColor Red
        $failed = $true
    }
}

if ($failed) {
    Write-Host "`nSome files are missing. Check README.md for the required folder layout." -ForegroundColor Yellow
    exit 1
} else {
    Write-Host "`nAll required dataset files are present." -ForegroundColor Green
}

param([switch]$YenidenHesapla, [switch]$RaporAc)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath 'runs\full_v1\test_lock.json')) {
    throw 'Tam gece egitimi tamamlanmamis. Eski kisa denemeyi tam deney olarak sunmayin.'
}
if ($YenidenHesapla) {
    & $python -m pmhcf evaluate --data data/processed_full_v1 --runs runs/full_v1/selected
    if ($LASTEXITCODE -ne 0) { throw 'Degerlendirme tamamlanamadi.' }
    if (Test-Path -LiteralPath 'runs\full_v1\correction_lock.json') {
        & $python scripts/personalized_correction.py --stage evaluate
        if ($LASTEXITCODE -ne 0) { throw 'Kisisel duzeltme degerlendirmesi tamamlanamadi.' }
    }
    & $python scripts/build_full_report.py
    if ($LASTEXITCODE -ne 0) { throw 'Rapor olusturulamadi.' }
}
$reportPath = 'runs\full_v1\comparison_report.json'
if (-not (Test-Path -LiteralPath $reportPath)) { throw 'Tam deneyin test raporu henuz hazir degil.' }
$report = Get-Content -LiteralPath $reportPath -Raw -Encoding UTF8 | ConvertFrom-Json
Write-Host 'GERCEK EKG - TAM GECE DENEYI - 5 BASLANGIC' -ForegroundColor Cyan
Write-Host ('Dogrulamada secilen aday: ' + $report.primary_candidate)
$report.mean_metrics.PSObject.Properties | ForEach-Object {
    [PSCustomObject]@{
        Model = $_.Name
        'F1 (%)' = [math]::Round($_.Value.f1 * 100, 2)
        'Duyarlilik (%)' = [math]::Round($_.Value.sensitivity * 100, 2)
        'Ozgulluk (%)' = [math]::Round($_.Value.specificity * 100, 2)
        AP = [math]::Round($_.Value.average_precision, 3)
        AUROC = [math]::Round($_.Value.auroc, 3)
    }
} | Format-Table -AutoSize
$comparison = $report.comparisons.baseline
Write-Host ('Standart modele gore F1 farki: {0:+0.00;-0.00;0.00} yuzde puan' -f ($comparison.mean_f1_difference * 100))
Write-Host ('%95 aralik: [{0:0.00}, {1:0.00}] yuzde puan' -f ($comparison.ci95[0] * 100), ($comparison.ci95[1] * 100))
Write-Host 'Bu arastirma sonucu klinik tani veya kesin ustunluk garantisi degildir.'
if ($RaporAc) { Invoke-Item -LiteralPath 'runs\full_v1\sonuclar.html' }

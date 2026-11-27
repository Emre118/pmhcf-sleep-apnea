param([switch]$YenidenHesapla, [switch]$RaporAc, [switch]$TumModeller)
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
Write-Host 'ESKI VE YENI SISTEM - AYNI TEST VERISI - 5 BASLANGIC ORTALAMASI' -ForegroundColor Cyan
$chosen = @('baseline', $report.primary_candidate)
if ($TumModeller) { $chosen = @($report.mean_metrics.PSObject.Properties.Name) }
$tableRows = foreach ($name in $chosen) {
    $values = $report.mean_metrics.PSObject.Properties[$name].Value
    $label = $name
    if ($name -eq 'baseline') { $label = 'ESKI: Standart CNN-HRV' }
    if ($name -eq $report.primary_candidate) { $label = 'YENI: Kisisel HRV yontemimiz' }
    [PSCustomObject]@{
        Sistem = $label
        'F1 / 100' = [math]::Round($values.f1 * 100, 2)
        'Apneleri yakalama (%)' = [math]::Round($values.sensitivity * 100, 2)
        'Normali ayirma (%)' = [math]::Round($values.specificity * 100, 2)
    }
}
$tableRows | Format-Table -AutoSize
$comparison = $report.comparisons.baseline
Write-Host ('Standart modele gore F1 farki: {0:+0.00;-0.00;0.00} puan' -f ($comparison.mean_f1_difference * 100))
Write-Host ('%95 aralik: [{0:0.00}, {1:0.00}] puan' -f ($comparison.ci95[0] * 100), ($comparison.ci95[1] * 100))
Write-Host 'F1, dogruluk yuzdesi degildir. Sonuclar kesin genel ustunluk veya klinik tani kaniti degildir.'
Write-Host 'Butun modeller ve arastirmanin sinirlari HTML raporundaki ayrinti bolumlerinde bulunur.'
if ($RaporAc) { Invoke-Item -LiteralPath 'runs\full_v1\sonuclar.html' }

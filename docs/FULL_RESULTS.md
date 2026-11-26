# Tam gece deney sonuçları — 27 Kasım 2026

Yeni kişisel düzeltme sürümü, aynı kilitli testte standart CNN–HRV modelinden daha yüksek ortalama F1 verdi.
Bu, tüm yöntemlerden üstün olduğu veya istatistiksel üstünlüğün kanıtlandığı anlamına gelmiyor.

## Deney

- 34 kayıt, 16.556 tam dakika; eğitim 9.789, doğrulama 3.369, test 3.398 dakika.
- 24 literatürden çıkarılmış kişi grubu: eğitim 14, doğrulama 5, test 5. Sağlayıcı tarafından doğrulanmış kimlikler değil.
- Daha önce incelenen altı kaydın grupları yeni testte yok. c06 bilinen kopya olduğu için çıkarıldı.
- 14 model × 5 başlangıç (42..46), toplam 70 nihai koşu. Bunlar beş farklı veri ayrımı değildir.
- KNN deterministik olduğundan başlangıçlar aynı sonucu verir.
- İlk arama ve doğrulama sonrası ek geliştirme ayrı protokollerde kayıtlı; test öncesi seçim ve dosya özetleri kilitlendi.

## Birincil sonuç

Seçilen aday: `pmhcf_correction`. F1 farkı: **+4.04 yüzde puan**.
%95 eşleştirilmiş grup/başlangıç bootstrap aralığı: **[-3.25, 12.61] yüzde puan**.
Aralık sıfırı içerir. Ortalama artış hedefi karşılandı; güvenilir genel üstünlük gösterilmedi.
Beş başlangıcın hepsinde F1 arttı. Duyarlılık ve özgüllük ortalamaları da arttı.

| Model | F1 (%) | Duyarlılık (%) | Özgüllük (%) | AP | AUROC |
|---|---:|---:|---:|---:|---:|
| baseline | 58.27 | 77.53 | 45.61 | 0.576 | 0.690 |
| baseline_capacity | 59.21 | 81.91 | 42.43 | 0.596 | 0.719 |
| bias_correction | 58.85 | 77.89 | 46.56 | 0.576 | 0.690 |
| context | 64.48 | 86.49 | 50.56 | 0.688 | 0.791 |
| current_correction | 59.23 | 76.92 | 49.11 | 0.578 | 0.696 |
| delta | 56.78 | 78.59 | 40.01 | 0.606 | 0.703 |
| knn | 64.30 | 84.13 | 53.19 | 0.493 | 0.696 |
| pmhcf | 57.67 | 77.14 | 45.18 | 0.614 | 0.699 |
| pmhcf_correction | 62.32 | 82.19 | 50.41 | 0.646 | 0.751 |
| pmhcf_correction15 | 62.17 | 82.52 | 49.54 | 0.641 | 0.747 |
| pmhcf_correction5 | 61.60 | 83.80 | 46.41 | 0.632 | 0.740 |
| pmhcf_residual | 60.13 | 78.94 | 49.14 | 0.622 | 0.720 |
| rf | 59.97 | 96.59 | 24.23 | 0.682 | 0.786 |
| svm | 67.04 | 95.64 | 45.87 | 0.661 | 0.805 |

SVM (F1 %67.04), geçmiş istatistik kontrolü (%64.48) ve KNN (%64.30) yeni sürümden yüksek F1 verdi.
Dolayısıyla sonuç **standart CNN–HRV üzerine iyileştirme** olarak sunulmalı; en iyi yöntem veya özgünlük kanıtı olarak değil.

## Beş başlangıçta eşleştirilmiş fark

| Başlangıç | Standart F1 | Yeni F1 | Fark |
|---|---:|---:|---:|
| 42 | 0.6220 | 0.6714 | +0.0493 |
| 43 | 0.5876 | 0.6073 | +0.0198 |
| 44 | 0.5823 | 0.6317 | +0.0494 |
| 45 | 0.5646 | 0.6064 | +0.0418 |
| 46 | 0.5572 | 0.5990 | +0.0418 |

## Doğrulama ve sınırlar

- 44 otomatik test geçti. Sonuç denetimi: 70 tahmin dosyasında aynı 3.398 örnek, etiketler, karar eşikleri ve karışıklık sayıları doğrulandı.
- Ana bootstrap aralığı 5.000 eşleştirilmiş tekrar içerir. Az test grubu, çıkarılmış kimlikler ve tekrar kullanılan doğrulama verisi sınırlamalardır.
- Bootstrap model seçiminin belirsizliğini kapsamaz. İkincil karşılaştırmalarda çoklu karşılaştırma düzeltmesi yoktur.
- Tek ölçek kontrollerinin farkları küçüktür; iki ölçeğin birlikte kullanımının genel üstünlüğü kanıtlanmış değildir.
- Otomatik XQRS/HRV uzman denetimli değildir. Dış veri, klinik doğrulama ve kapsamlı özgünlük taraması tamamlanmış değildir.
- Test açıldıktan sonra model veya ayar araması yapılmadı. Eski küçük deney sonuçları korunmuştur.

## Tekrar gösterme

```powershell
.\scripts\sunum.ps1 -RaporAc
.\scripts\sunum.ps1 -YenidenHesapla -RaporAc
```

Yerel tam rapor: `runs/full_v1/sonuclar.html`. Aşağıdaki küçük dosyalar GitHub’da; ham veri ve model ağırlıkları yalnız yereldedir.
[Sayısal rapor](results/full_v1/comparison_report.json) · [70 koşunun tablosu](results/full_v1/test_all_summary.csv)
[İlk protokol](FULL_EXPERIMENT_PROTOCOL.md) · [Test öncesi ek geliştirme](CORRECTION_AMENDMENT.md)

[PhysioNet](https://physionet.org/content/apnea-ecg/1.0.0/) · [Grup çıkarımlarının kaynağı, Tablo 1](https://www.mdpi.com/1424-8220/22/2/510)
![Bütün modellerin F1 karşılaştırması](results/full_v1/f1_karsilastirma.png)

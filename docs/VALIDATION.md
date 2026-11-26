# İlk sürüm doğrulaması - 27 Kasım 2026

## Tamamlanan kontroller

- Windows, Python 3.12.14, PyTorch 2.15.0+cpu ortamı.
- **30 otomatik test başarılı.** Gelecek/mevcut dakikanın geçmiş referansına girmemesi,
  zaman boşlukları, eksik geçmiş, RR formülleri, grup sızıntısı, bilinen tekrarlar,
  sınıf dengesi, sekiz sinir ağı çeşidi, geri yayılım, model yükleme, veri bütünlüğü
  ve eşleştirilmiş karşılaştırma kontrol edildi.
- Yapay verili `demo` komutu altı modeli eğitir, kaydeder, yeniden yükler ve
  değerlendirme üretir. Yapay veri kimliği karşılaştırma raporuna kadar korunur.
- Paket bağımlılık kontrolü ve sürüm kilit dosyası oluşturuldu.

## Gerçek veriyle teknik deneme

PhysioNet Apnea-ECG 1.0.0'dan a01, a02, a03, c01, c02, c03 kayıtları indirildi.
Dosyalar sağlayıcının SHA256 listesiyle doğrulandı. Her kaydın yalnız ilk 60 dakikası
işlendi: **360 dakika**, bunların **323'ünde geçerli otomatik HRV** elde edildi.
Diğer dakikalar silinmedi; eksik HRV maskesiyle korundu.

İlk teknik deneme, yalnızca iki sınıfın varlığını kontrol eden ayırma kuralının eğitimde
tek apne dakikasına izin verebildiğini ortaya çıkardı. Kural, 100 deterministik grup
ayrımı arasında sınıf oranı sapmasını en aza indirecek şekilde düzeltildi. Model
puanları bu seçimde kullanılmaz. Önceki yerel deneme `runs/real_smoke` içinde korunur;
araştırma sonucu veya yöntem seçimi olarak kullanılmamalıdır.

Güncel teknik deneme: `runs/real_smoke_balanced`.

- Eğitim: a03, c01, c02 (180 dakika).
- Doğrulama: a02 (60 dakika).
- Test: a01, c03 (120 dakika).
- Sinir ağları: 2 eğitim dönemi, başlangıç 42, parti boyutu 16, CPU.
- Başlangıç ayrım tohumu 42; sınıf oranı kuralının seçtiği ayrım tohumu 74.
- Kişi kimlikleri doğrulanmadı; ayrım yalnız **kayıt bazındadır**.

| Model | Apne F1 | Duyarlılık | Özgüllük |
|---|---:|---:|---:|
| CNN-HRV baseline | 0.563 | 1.000 | 0.000 |
| Düz kişisel fark birleşimi (delta) | 0.563 | 1.000 | 0.000 |
| PMHCF | 0.563 | 1.000 | 0.000 |
| KNN | 0.516 | 0.511 | 0.699 |
| SVM | 0.039 | 0.021 | 0.959 |
| Random Forest | 0.496 | 0.681 | 0.315 |

**Bu deneme PMHCF'nin üstünlüğünü göstermedi.** Sinir ağları seçilen eşikte bütün test
dakikalarına apne dedi; F1 değerini tek başına başarı olarak sunmak yanlış olur.
PMHCF-baseline F1 farkı 0, bootstrap aralığı da [0,0] çıktı: bu, aynı ikili tahminlerin
sonucudur; yöntemlerin klinik olarak eşdeğer/başarılı olduğuna dair kanıt değildir.
Yalnız iki test grubu ve iki eğitim dönemi bilimsel çıkarım için yetersizdir.

## Açık sınırlılıklar

- Tam veriyle 5 başlangıçlı eğitim, kişi eşleme, kapasite eşleme ve dış veri doğrulaması
  henüz yapılmadı. Öğrenilmiş ağırlıklar gerçek kullanım için hazır değildir.
- Kısa pencerede otomatik R-tepesi/RR hesabı uzman denetimi gerektirir. XQRS c02'de
  bir normalizasyon uyarısı üretti; geçerli HRV denetimi uygulanmış olsa da ilgili
  sinyal bölümleri ayrıca incelenmelidir.
- scikit-learn 1.9'daki SVM probability kullanımı gelecekte kaldırılacak diye uyarı
  verir. Bu sürümde çalışır; bağımlılık <1.11 ile sınırlıdır. Sonraki sürümde ayrı,
  eğitim verisiyle olasılık kalibrasyonu planlanmalıdır.
- Öğrenilebilir ağırlıklar nedensel açıklama değildir; katkı için delta/context ve
  tek ölçek kontrolleriyle tam deney gerekir.

Tüm ham veriler, hazırlanan diziler, model ağırlıkları ve dakika tahminleri yerel
`data/` ve `runs/` klasörlerindedir; GitHub'a aktarılmamıştır.

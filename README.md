# PMHCF - Tek kanallı EKG ile uyku apnesi

**Hybrid CNN-HRV Feature Fusion for Sleep Apnea Detection from Single-Lead ECG**

Amaç, gerçek bir EKG kaydının her 60 saniyelik bölümünde apne olup olmadığını
tahmin etmek ve kişinin yakın geçmişindeki HRV değişimlerinin standart sisteme
katkısını ölçmektir. Veri hazırlama, model eğitimleri, karşılaştırmalı testler ve
gerçek kayıtları oynatan etkileşimli sunum tamamlanmıştır.

**Güncel ana karşılaştırma:** standart CNN-HRV (`baseline`) ve kişisel HRV
düzeltmesi eklenmiş sürüm (`pmhcf_correction`). Aynı testte ortalama F1 puanı
**58,27'den 62,32'ye** yükselmiştir. Bu araştırma prototipinin genel üstünlüğü,
özgünlüğü ve klinik geçerliliği henüz doğrulanmış değildir.

## Novel Method: kişisel HRV değişimi

**Personalized Multi-Scale HRV Change Fusion (PMHCF)**, mevcut dakikanın HRV'sini
aynı gece kaydının **önceki 5 ve 15 dakikasına** göre değerlendirir.

- **CNN:** EKG sinyalinin biçiminden özellikler öğrenir.
- **HRV:** Atımlar arasındaki süreleri; ortalama RR, SDNN, RMSSD ve pNN50 ile özetler.
- **Feature fusion:** CNN ve mevcut HRV özelliklerini ortak tahmin için birleştirir.
- **Kişisel düzeltme:** Mevcut HRV ve kişinin geçmişine göre değişimler, eğitilmiş
  standart modelin çıktısını güncelleyen küçük bir düzeltmeye giriş olur.

```text
Mevcut 60 sn EKG -> CNN özellikleri --+
                -> mevcut HRV ------+-> Standart CNN-HRV -> ilk tahmin

Mevcut HRV + önceki 5/15 dk'ya göre değişimler -> öğrenilmiş düzeltme

Yeni skor = sigmoid(standart modelin logiti + kişisel düzeltme)
```

Güncel sürümde standart modelin ağırlıkları dondurulur. Mevcut HRV, geçmiş
medyanından sapmalar, bu sapmaların büyüklüğü ve eksik bilgi işaretleriyle
L2 düzenlileştirmeli bir düzeltme öğrenilir. Değişimler geçmişin yayılımına göre
ölçeklenir; çok küçük paydalar sınırlandırılır.

Kişisel geçmiş aynı kaydın önceki dakikalarıdır. Her kişiye ayrı model eğitilmez;
önceki hastane ziyaretleri kullanılmaz. Geçmişin apnesiz olduğu varsayılmaz ve
daha büyük değişim otomatik olarak apne anlamına gelmez. Mevcut dakika,
gelecekteki dakikalar ve apne etiketleri geçmiş referansına katılmaz.

## Kullanılan gerçek veri

Veri kaynağı [PhysioNet Apnea-ECG 1.0.0](https://physionet.org/content/apnea-ecg/1.0.0/).
EKG'ler gerçek kişilerden kaydedilmiştir; örnekleme hızı 100 Hz, apne etiketleri
dakikalıktır. Sinyal filtrelenip ölçeklenir; R-tepelerinden atım aralıkları çıkarılır.
İndirme sürüme sabitlenir ve dosyalar sağlayıcının SHA256 listesiyle doğrulanır.

`full_v1` deneyinde, bilinen tekrar `c06` hariç **34 tam gece kaydı ve 16.556 dakika**
kullanıldı. Eğitim, doğrulama ve test kayıt grupları birbirinden ayrıdır.

| Bölüm | Dakika | Literatürden çıkarılmış kişi grubu |
|---|---:|---:|
| Eğitim | 9.789 | 14 |
| Doğrulama | 3.369 | 5 |
| Test | 3.398 | 5 |

Kişi eşlemeleri [yayımlanmış çıkarımlara](https://www.mdpi.com/1424-8220/22/2/510)
dayanır; veri sağlayıcısının doğruladığı kimlikler değildir. Önceki kısa denemede
incelenen kayıtların grupları yeni testten dışlandı. Test kayıtları:
`a07`, `a08`, `a13`, `a16`, `a19`, `c04`, `c10`.

## Tam gece deneyinin sonuçları

27 Kasım 2026 deneyi: **14 model/sürüm, beş eğitim başlangıcı (42-46), toplam 70
nihai koşu**. Başlangıçlar aynı veri ayrımında tekrarlı eğitimdir; beş katlı çapraz
doğrulama değildir. Ayarlar, aday model ve karar eşikleri doğrulama verisinde
seçildi; test açıldıktan sonra bu deneyde yeni ayar araması yapılmadı.

| Ölçüt | Standart CNN-HRV | PMHCF kişisel düzeltme | Fark |
|---|---:|---:|---:|
| F1 puanı / 100 | 58,27 | 62,32 | +4,04 puan |
| Apneleri yakalama / duyarlılık (%) | 77,53 | 82,19 | +4,66 puan |
| Normal dakikaları ayırma / özgüllük (%) | 45,61 | 50,41 | +4,80 puan |

Farklar yuvarlanmamış değerlerden hesaplanır. F1, apne tahminlerinin isabetini ve
apneleri yakalamayı birlikte özetler; doğruluk yüzdesi değildir.

Beş başlangıcın tamamında F1 arttı. Ana farkın %95 eşleştirilmiş bootstrap aralığı
**[-3,25; +12,61] puan** olup sıfırı içerir; kesin üstünlük gösterilmiş değildir.
SVM'nin F1'i **67,04** ile daha yüksektir. Bütün modeller ve sınırlar
[tam deney sonuçlarında](docs/FULL_RESULTS.md) yer alır.

Karşılaştırmalar; standart model, kapasite kontrolü, geçmiş istatistik kontrolü,
düz değişim birleşimi, ilk PMHCF sürümleri, KNN/SVM/Random Forest ve beş düzeltme
sürümünü kapsar. `pmhcf` ilk ağırlıklı birleştirme denemesidir;
**güncel ana aday `pmhcf_correction`** olarak seçilmiştir. Bu gelişim
[test öncesi ek protokolde](docs/CORRECTION_AMENDMENT.md) kayıtlıdır.

## Etkileşimli gösterimi açma

[Sunum dosyasını](docs/results/full_v1/sonuclar.html) indirip tarayıcıda açabilirsiniz.
HTML kendi verisini, grafiklerini ve kodunu içerir; açılması için internet veya
Python kurulumu gerekmez. GitHub dosya görünümünde etkileşim çalışmaz;
dosyayı indirerek açın.

Yerel proje klasöründe VS Code terminalinden:

```powershell
# Hazır sonuçları ve etkileşimli gösterimi açar; eğitim başlatmaz.
.\scripts\sunum.ps1 -RaporAc

# Terminalde bütün modelleri listeler.
.\scripts\sunum.ps1 -TumModeller

# Yerel veri ve kaydedilmiş modellerle test tahminlerini yeniden üretir.
.\scripts\sunum.ps1 -YenidenHesapla -RaporAc
```

Sunum üç bölümden oluşur:

1. **Standart sistem:** Gerçek EKG kesiti, mevcut HRV değerleri, CNN-HRV şeması
   ve standart modelin kayıtlı tahmini.
2. **Kişisel geçmişi ekle:** Önceki 5/15 dakikanın referansları, mevcut ölçüm ve
   değişimler. Oynat/duraklat, kayıt, dakika ve HRV özelliği seçimi; eski/yeni
   tahmin ve gerçek etiket yan yana.
3. **Sonuçları karşılaştır:** Bütün testteki beş başlangıcın ortalaması, diğer
   modeller ve belirsizlik. Oynatıcıdaki seçim bu sonuçları değiştirmez.

Gösterim, yedi test kaydının **ilk 90'ar dakikasını (630 dakika)** ve başlangıç
42'nin tahminlerini içerir. Açılışta `a07` kaydının 16. dakikası gösterilir;
örnekler başarılı sonuçlara göre seçilmez. Doğru ve yanlış tahminler birlikte
korunur. Bu, gerçek kayıtların yeniden oynatımıdır; canlı sensör ölçümü değildir.
Ekranda ilk **6 saniyelik EKG kesiti** görünür, model **60 saniyenin tamamını**
kullanır. CNN katman çizimi şematiktir.

Yerel HTML: `runs/full_v1/sonuclar.html`. Ana sayısal çıktılar:
`test_all_summary.csv` ve `comparison_report.json`, aynı klasördedir.
Sadece sunumu yeniden oluşturmak için, yerel veri ve sonuçlar mevcutken:

```powershell
.\.venv\Scripts\python.exe scripts/build_full_report.py
```

## Kurulum ve deneyleri yeniden üretme

Projede Python 3.12 kullanıldı. Windows PowerShell'de yeni bir ortam oluşturmak için:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pmhcf --help
```

Mevcut bilgisayarda `.venv`, veri ve eğitilmiş modeller hazırdır. Yukarıdaki
kurulum yalnız yeni ortam içindir. Ortamı etkinleştirmek veya PowerShell güvenlik
ayarını değiştirmek gerekmez. Tam deneyin CUDA paket kaydı
`requirements-gpu-lock.txt`, ilk CPU denemesinin kaydı `requirements-lock.txt` içindedir.
CUDA ortamını aynı paketlerle kurmak için `pip install -r requirements-gpu-lock.txt`
ardından `pip install -e ".[dev]"` kullanılabilir; komutları `.venv` Python'u ile çalıştırın.

**Sıfırdan tam deney:** Aşağıdaki sıra, boş `data/processed_full_v1` ve
`runs/full_v1` çıktı yolları olan bir çalışma kopyası içindir. Ham veri ve model
ağırlıkları GitHub'da bulunmaz; depoyu klonlamak bunları indirmez.

```powershell
.\.venv\Scripts\python.exe -m pmhcf download --raw data/raw
.\.venv\Scripts\python.exe -m pmhcf prepare --raw data/raw --out data/processed_full_v1
.\.venv\Scripts\python.exe -u scripts/full_experiment.py --stage develop --device cuda
.\.venv\Scripts\python.exe -u scripts/full_experiment.py --stage train --device cuda
.\.venv\Scripts\python.exe -u scripts/personalized_correction.py --stage train
# Modeller ve seçimler kilitlendikten sonra test değerlendirmesi:
.\.venv\Scripts\python.exe -u scripts/full_experiment.py --stage evaluate --device cpu
.\.venv\Scripts\python.exe -u scripts/personalized_correction.py --stage evaluate
.\.venv\Scripts\python.exe scripts/build_full_report.py
```

GPU olmayan ortamda ana eğitimler için `--device cpu` seçilebilir. Kilitli
`configs/full_v1_split.json` ayrımı ve deney protokolü kullanılır. Tamamlanan
koşular kimlikleri doğrulandıktan sonra yeniden kullanılır; yarım çıktılar sessizce
ezilmez. Düzeltme eğitimi kilitlendikten sonra tekrar çalıştırılmayı reddeder.
Hazır projede sunum için bu eğitim adımlarını çalıştırmak gerekmez.

Yalnız yazılım akışını yapay sinyalle denemek için:

```powershell
.\.venv\Scripts\python.exe -m pmhcf demo --out runs/demo
```

Bu `demo` komutu, sunumdaki gerçek EKG oynatımından ayrıdır. Yapay veri başarısı
bilimsel bulgu değildir; çıktı klasörü varsa yeni bir ad seçin.

## Araştırmanın sınırları

- Test yalnız beş çıkarılmış kişi grubunu içerir; kişi kimlikleri sağlayıcı tarafından
  doğrulanmış değildir. Dış veri değerlendirmesi ve klinik doğrulama tamamlanmamıştır.
- Güven aralığı keşifseldir ve model seçimi belirsizliğini kapsamaz. Doğrulama grubu
  ek geliştirmede tekrar kullanılmıştır; ikincil kıyaslarda çoklu karşılaştırma düzeltmesi yoktur.
- Ölçekleme ve eksik değer doldurma yalnız eğitimde öğrenilir. Kişisel referanslar
  kayıt içindeki geçmiş zaman damgalarından hesaplanır; eksik bilgi maskelenir.
- Otomatik R-tepeleri ve RR denetimi uzman değerlendirmesinin yerini tutmaz.
  Dakikalık apne tahmini, klinik tanı veya AHI ölçümü değildir.
- Ortalama artış, yöntemin özgünlüğünün veya her kişide daha iyi olduğunun kanıtı değildir.

## Testler ve dosya düzeni

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

| Yol | İçerik |
|---|---|
| `src/pmhcf/` | Veri hazırlama, kişisel geçmiş, modeller ve deney komutları |
| `scripts/full_experiment.py` | Kilitli tam gece deneyinin geliştirme, eğitim ve test aşamaları |
| `scripts/personalized_correction.py` | Güncel kişisel düzeltme ve kontrol sürümleri |
| `scripts/report_demo.py`, `scripts/report_demo.js` | Gerçek kayıt oynatımı için veri doğrulama ve etkileşim |
| `scripts/build_full_report.py`, `scripts/report_template.html` | Sonuçları ve gösterimi birleştiren HTML üretimi |
| `scripts/sunum.ps1` | Hazır sunumu açma ve isteğe bağlı yeniden değerlendirme |
| `configs/` | Sabit kayıt ayrımı ve kişi grubu eşlemeleri |
| `tests/` | Geçmiş hesabı, grup ayrımı, modeller ve sonuç doğrulama testleri |
| `docs/results/full_v1/` | GitHub'da paylaşılan HTML, sonuç tabloları ve deney kayıtları |
| `data/`, `runs/`, `.venv/` | Yerel veri, modeller, çalışma çıktıları ve ortam; GitHub'a gönderilmez |

Deneyin ayrıntıları: [ilk protokol](docs/FULL_EXPERIMENT_PROTOCOL.md),
[kişisel düzeltme protokolü](docs/CORRECTION_AMENDMENT.md),
[tam sonuçlar](docs/FULL_RESULTS.md). Eski kısa veri denemesi `real_smoke_balanced`,
tam gece sonuçlarından ayrı tutulur.

## Kaynaklar

- [PhysioNet Apnea-ECG 1.0.0](https://physionet.org/content/apnea-ecg/1.0.0/)
- [Kişi gruplarının çıkarıldığı çalışma, Sensors 2022, Tablo 1](https://www.mdpi.com/1424-8220/22/2/510)
- [Çok zaman ölçekli ilgili çalışma: DAN-MTIF](https://doi.org/10.1109/OJEMB.2024.3405666)
- [Olay çevresi HRV değişimleri](https://doi.org/10.1111/cpf.70080)
- [WFDB belgeleri](https://wfdb.readthedocs.io/en/latest/io.html)

Veri atfı: Penzel T, Moody GB, Mark RG, Goldberger AL, Peter JH.
The Apnea-ECG Database. Computers in Cardiology 2000;27:255-258.
Veri lisansı koddan ayrıdır; ham kayıtlar depoda dağıtılmaz.

# PMHCF - Tek kanallı EKG ile uyku apnesi

**Personalized Multi-Scale HRV Change Fusion**: mevcut bir dakikalık EKG/HRV bilgisini,
aynı kaydın önceki 5 ve 15 dakikasına göre HRV değişimleriyle birleştiren araştırma projesi.

```text
60 sn EKG -> küçük 1D-CNN ----------------------+
          -> RR aralıkları -> mevcut HRV -------+-> fusion -> apne olasılığı
                          -> geçmiş 5/15 dk farkları --+
```

Kişiselleştirme, her kişiye ayrı model eğitmek değildir. Önceki etiketsiz dakikalar
referans olur; bu dakikaların apnesiz olduğu varsayılmaz. Gelecek dakika ve test
etiketi referans hesabına girmez.

Bu bir **araştırma prototipidir**. Özgünlük ve temel modele üstünlük henüz kanıtlanmış
değildir. Dakika etiketi klinik tanı veya AHI ölçümü değildir.

**27 Kasım 2026 tam gece deneyi:** yeni kişisel düzeltme sürümünde ortalama F1 %62.32,
standart CNN–HRV'de %58.27. Beş başlangıcın hepsinde artış var; ana güven aralığı sıfırı
içeriyor ve SVM daha yüksek F1 veriyor. [Bütün sonuçlar ve sınırlamalar](docs/FULL_RESULTS.md).

[İki sayfalık proje ve sunum özeti (PDF)](docs/PMHCF_Proje_ve_Sunum_Ozeti.pdf):
amaç, kişisel HRV yöntemi, gerçek veri, etkileşimli gösterim ve temel sonuçlar.

## Başlangıç

Python 3.12 önerilir. Windows PowerShell'de proje klasörünü açın:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pmhcf --help
```

Bu bilgisayarda `.venv` hazırdır; ilk iki adımı yeniden uygulamak gerekmez.
Etkinleştirme komutu veya PowerShell güvenlik ayarı değişikliği gerekmez.
Tekrar kurulumda aynı Windows/CPU paketlerini kullanmak için önce
`pip install -r requirements-lock.txt`, sonra `pip install -e ".[dev]"` çalıştırılabilir.

## Hemen çalıştır: yapay veri demosu

Tam gece araştırma deneyi ve hocaya gösterim için aşağıdaki **Tam gece deneyi** bölümünü kullanın.
Bu bölümdeki `demo` komutu yalnız yapay sinyallerle yazılım kontrolüdür.

```powershell
.\.venv\Scripts\python.exe -m pmhcf demo --out runs/demo
```

Veri üretir; baseline, delta, PMHCF, KNN, SVM ve Random Forest modellerini eğitir;
kaydedip yeniden yükler; değerlendirme CSV/JSON dosyalarını oluşturur.
Bu veriler yapaydır: **çıkan başarı sayıları bilimsel bulgu değildir**.
Çıktı klasörü varsa yeni bir ad seçin; deneyler sessizce ezilmez.

## Gerçek veriyle deney

```powershell
# Varsayılan: 34 öğrenme kaydı (bilinen tekrar c06 hariç).
.\.venv\Scripts\python.exe -m pmhcf download
.\.venv\Scripts\python.exe -m pmhcf prepare
.\.venv\Scripts\python.exe -m pmhcf split

# Önce geliştirme: test performansı burada hesaplanmaz.
.\.venv\Scripts\python.exe -m pmhcf train --out runs/experiment01 --seeds 42,43,44,45,46

# Model ve ayarlar kesinleştikten sonra bir kez kilitli test:
.\.venv\Scripts\python.exe -m pmhcf evaluate --runs runs/experiment01

# Aynı eğitim başlangıcındaki iki modelin eşleştirilmiş karşılaştırması:
.\.venv\Scripts\python.exe -m pmhcf compare --base runs/experiment01/baseline_seed42/test_predictions.csv --candidate runs/experiment01/pmhcf_seed42/test_predictions.csv --out runs/experiment01/comparison_seed42.json
```

İndirme sürüm 1.0.0'a sabitlenir; dosyalar sağlayıcının SHA256 listesiyle doğrulanır.
Tam veri hazırlama/eğitim süresi donanıma bağlıdır. Varsayılan CPU, parti boyutu 32,
20 dönem ve doğrulama kaybına göre erken durdurmadır. CUDA ortamı ayrıca kurulmuşsa
`train` ve `evaluate` için `--device cuda` kullanılabilir.

`--records a01,a02,a03,c01,c02,c03` indirme/hazırlamayı sınırlar.
`prepare --max-minutes 60` yalnız teknik deneme içindir; tam araştırmada kullanılmaz.

## Karşılaştırmalar ve sonuçlar

`train --models cnn,hrv,baseline,context,delta,pmhcf,pmhcf5,pmhcf15,knn,svm,rf`
ile bütün kontroller seçilebilir. Varsayılan altı modeldir.

- **baseline**: CNN + mevcut HRV, yan yana ekleme.
- **context**: aynı geçmişe erişen medyan/MAD kontrolü.
- **delta**: PMHCF ile aynı kişisel değişim bilgisi, düz birleştirme.
- **pmhcf**: mevcut/5/15 dakika bilgisinin maskeli, öğrenilebilir ağırlıklandırması.
- **pmhcf5 / pmhcf15**: yalnız bir geçmiş ölçeği.

Her model klasöründe ağırlıklar, `run.json` (ayarlar, ölçekleme, ayrım, paketler),
eğitim geçmişi ve değerlendirmeden sonra dakika tahminleri yer alır.
Deney klasöründeki `test_summary.csv` koşuları; `test_mean_std.csv` ortalama/SS'yi verir.
Tek koşuda standart sapmanın boş olması beklenir. `average_precision` PR eğrisinin
average-precision özetidir; trapez yöntemiyle hesaplanan PR alanı olarak adlandırılmaz.
`compare` tek eşleştirilmiş başlangıç için grup bootstrap aralığı üretir;
beş eğitim başlangıcının belirsizliğini tek başına temsil etmez.

## Tam gece deneyi ve hocaya gösterim

`full_v1` deneyi, 34 kaydın 16.556 tam dakikasını kullanır. Önceki altı kaydın
ilk birer saatinden oluşan `real_smoke_balanced` çıktıları yalnız teknik denemedir.
Yeni ayrım, yayımlanmış kişi çıkarımlarına göre grupludur; eski denemede görülen
gruplar yeni testten dışlanır. Kişi kimlikleri sağlayıcı tarafından doğrulanmış değildir.

Tam deney sonuçları hazırdır. VS Code terminalinde:

```powershell
# Beş başlangıcın ortalaması ve belirsizliği; HTML raporunu açar.
.\scripts\sunum.ps1 -RaporAc

# Kaydedilmiş modellerle gerçek test tahminlerini yeniden üretir; eğitim yapmaz.
.\scripts\sunum.ps1 -YenidenHesapla -RaporAc

# Terminalde bütün modelleri de listelemek için:
.\scripts\sunum.ps1 -TumModeller
```

Rapor: `runs/full_v1/sonuclar.html`. Sayısal ayrıntılar:
`runs/full_v1/test_all_summary.csv` ve `runs/full_v1/comparison_report.json`.
Rapor üç adımlı, internetsiz çalışan etkileşimli bir gösterimdir:

1. **Standart sistem:** Seçilen dakikanın gerçek EKG kesiti, mevcut HRV değerleri,
   CNN–HRV birleştirme şeması ve kaydedilmiş tahmini görünür.
2. **Kişisel geçmişi ekle:** Aynı gece kaydının önceki 5 ve 15 dakikasının medyanları,
   mevcut ölçüm ve kişisel değişimler grafikte gösterilir. **Oynat** ile dakikalar
   ilerler; kayıt, dakika ve grafikteki HRV özelliği değiştirilebilir. Eski/yeni
   tahmin ile gerçek etiket birlikte gösterilir; yanlış tahminler de korunur.
3. **Sonuçları karşılaştır:** Bütün 3.398 test dakikasındaki beş başlangıç ortalaması
   gösterilir. **Eski = `baseline`**, **yeni = `pmhcf_correction`**. SVM gibi daha
   yüksek sonuç veren modeller, belirsizlik ve 14 modelin ayrıntıları korunur.

Gösterim, yedi test kaydının her birinin **ilk 90 dakikasını** ve sabit başlangıç
42'nin kayıtlı tahminlerini içerir. Açılış: alfabetik ilk kayıt `a07`, 16. dakika.
Başarılı örnek seçimi yapılmaz. Bu bir **kayıt oynatımıdır; canlı ölçüm veya yeni
eğitim değildir**. Kişisel geçmiş, önceki hastane ziyaretleri değil aynı kaydın
geçmiş dakikalarıdır. CNN katman çizimi şematiktir. Ekrandaki 6 saniyelik EKG
kesitine karşılık model 60 saniyenin tamamını kullanır. Mevcut dakika geçmiş
referanslarına katılmaz; geçmişin sağlıklı olduğu varsayılmaz.

HTML dosyası kendi veri, grafik ve kodunu içerdiği için tek başına paylaşılabilir.
`scripts/build_full_report.py`, verinin kimliğini, tahmin eşleşmesini ve kişisel
düzeltmenin kayıtlı skorları yeniden ürettiğini kontrol ederek raporu oluşturur.
Gösterim seçimi bütün testin sonuçlarını etkilemez; sunum için yeniden eğitim gerekmez.

Ara denemelerden `pmhcf_residual`, mevcut HRV bilgisini kişisel değişim karışımının yanında
korur. `baseline_capacity` aynı 20.162 parametreye sahip olup geçmiş kullanmaz.
`delta` aynı değişimleri düz ekler; `context` geçmiş medyan/MAD değerlerini kullanır.
İlk `pmhcf` de raporda kalır. Böylece yeni özelliklerin ve birleşimin katkısı ayrıştırılır.

İlk doğrulama araması belirgin üstünlük sağlamadığı için test açılmadan
`pmhcf_correction` eklendi: eğitilmiş standart model dondurulur ve kişisel 5/15 dakika
değişimleri modelin logitine küçük, L2 ile düzenlileştirilmiş bir düzeltme ekler.
Mevcut HRV'yi kullanan eşit boyutlu düzeltme, yalnız sabit kalibrasyon ve tek ölçek
kontrolleri de raporlanır. Bu ek geliştirme [ayrı protokolle](docs/CORRECTION_AMENDMENT.md)
kaydedildi. Son aday yalnız doğrulamada seçilir; bütün 14 modelin beş koşusu gösterilir.

Deneyi yürütme sırası:

```powershell
.\.venv\Scripts\python.exe -u scripts/full_experiment.py --stage develop --device cuda
.\.venv\Scripts\python.exe -u scripts/full_experiment.py --stage train --device cuda
.\.venv\Scripts\python.exe -u scripts/personalized_correction.py --stage train
# Ayarlar ve model dosyaları kilitlendikten sonra:
.\.venv\Scripts\python.exe -u scripts/full_experiment.py --stage evaluate --device cpu
.\.venv\Scripts\python.exe -u scripts/personalized_correction.py --stage evaluate
.\.venv\Scripts\python.exe scripts/build_full_report.py
```

Tamamlanmış ana eğitimler kontrollerden sonra yeniden kullanılır; yarım kalan bir eğitim
klasörü sessizce ezilmez. Düzeltme eğitimi, kilitlendiğinde tekrar çalıştırılmayı reddeder;
hazır sonuçları göstermek için `sunum.ps1` kullanın. GPU olmayan bilgisayarda ana
eğitim için `--device cpu` kullanılabilir.
Bu bilgisayardaki CUDA ortamı için `requirements-gpu-lock.txt` kullanılır; eski
`requirements-lock.txt` ilk CPU kurulumunun kaydıdır. Yeni ortamda GPU kurulumu:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu-lock.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

[Eğitim öncesi deney protokolü](docs/FULL_EXPERIMENT_PROTOCOL.md) ayar aramasını,
test ayrımını ve başarı hedefini açıklar. Öğrenme hızları doğrulamada seçilir;
test puanına göre seçim yapılmaz. Çıktıların klinik tanı amacı yoktur.

## Sızıntıyı önleyen kurallar ve sınırlar

- Kayıtlar bölünür, dakikalar rastgele dağıtılmaz. `--groups` ile doğrulanmış kişi
  eşlemesi verilmezse sonuçlar kişi bağımsızlığı iddiası taşımaz.
- Ayrım, 100 deterministik grup adayı arasında sınıf oranları dengelenerek seçilir;
  hiçbir model puanı kullanılmaz. Tüm modeller aynı kilitli ayrımı kullanır.
- Ölçekleme/eksik değer doldurma yalnız eğitimde öğrenilir. Referanslar her kayıt
  içinde yalnız geçmiş dakikalardan gelir; boşluklar zaman damgasıyla değerlendirilir.
- Otomatik XQRS ve basit RR aralığı denetimi başlangıç uygulamasıdır. Ektopik
  atışları uzman düzeyinde ayırmaz. Eksik HRV silinmez; maskeyle belirtilir.
- Skor farkı görülmesi özgünlük veya klinik yarar kanıtı değildir. Kişi eşleme,
  tam veri, 5 koşu, kapasite eşleme, uzman sinyal denetimi ve dış veri çalışması gerekir.
- Yalnız kendi ürettiğiniz model dosyalarını yükleyin; dışarıdan gelen joblib dosyaları çalıştırılabilir kod içerebilir.

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Yerelde yapılan kontroller ve sınırlı gerçek veri denemesi: [Doğrulama notları](docs/VALIDATION.md).

## Dosyalar

- `src/pmhcf/`: veri hazırlama, kişisel geçmiş, modeller ve deney komutları.
- `tests/`: zaman sızıntısı, grup ayrımı ve model/deney testleri.
- `docs/PLAN.md`: uygulama sırası ve başarı ölçütleri.
- `docs/proje-ozeti.pdf`: proje ve iki adayın bir sayfalık önceki özeti; seçilen aday PMHCF.
- `data/` ve `runs/`: yerel veriler ve eğitim çıktıları; GitHub'a gönderilmez.

## Kaynaklar

- [PhysioNet Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/)
- [Çok zaman ölçekli yakın çalışma: DAN-MTIF](https://doi.org/10.1109/OJEMB.2024.3405666)
- [Olay çevresi HRV değişimleri](https://doi.org/10.1111/cpf.70080)
- [WFDB belgeleri](https://wfdb.readthedocs.io/en/latest/io.html)

Veri atfı: Penzel T, Moody GB, Mark RG, Goldberger AL, Peter JH.
The Apnea-ECG Database. Computers in Cardiology 2000;27:255-258.
Veri lisansı koddan ayrıdır; ham kayıtlar depoda dağıtılmaz.

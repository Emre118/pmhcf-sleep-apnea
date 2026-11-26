# PMHCF uygulama planı

## Amaç ve ilk sürüm

Tek kanallı EKG'de dakika düzeyinde apne tahmini. Teslim: yerelde çalışan veri
hazırlama, temel modeller, PMHCF, eğitim/değerlendirme komutları ve testler.
Tam bilimsel üstünlük çalışması ilk yazılım teslimiyle aynı şey değildir.

## Dört geliştirme adımı / commit

1. Proje yapısı, kurulum, kısa kullanım kılavuzu ve bu plan.
2. PhysioNet okuma, 60 saniyelik pencereler, RR/HRV, yalnız geçmişten 5/15 dakikalık
   medyan-MAD referansları ve kayıt/grup ayrımı; zaman sızıntısı testleri.
3. Küçük 1D-CNN, HRV, standart CNN-HRV, geçmiş/fark kontrolleri, PMHCF ve
   KNN/SVM/Random Forest; eğitim ve model testleri.
4. Uçtan uca komutlar, değerlendirme, eşleştirilmiş grup bootstrap, sentetik demo,
   gerçek EKG ile çalışabilirlik kontrolü ve doğrulama raporu.

## Veri ve kişisel referans

- Başlangıç: PhysioNet Apnea-ECG öğrenme kayıtları. Bilinen tekrar c06 varsayılan
  listeden çıkarılır; c05/c06 birlikte varsa aynı grupta kalmaları zorunludur.
- 60 saniye, 100 Hz. EKG temizleme yalnız geçmişe dayalı filtreyle yapılır.
  R tepeleri mevcut dakikada tespit edilir. Tahmin dakika sonunda üretilir.
- İlk özellikler: ortalama RR, SDNN, RMSSD, pNN50. Bunlar otomatik RR'den
  hesaplanan kısa pencere özellikleridir; uzman denetimli NN ölçümü değildir.
- h(t) mevcut HRV; b(k,t) yalnız t-k..t-1 içindeki geçerli özelliklerin medyanı.
  d(k,t) = (h(t)-b(k,t))/max(MAD(k,t), eğitimden öğrenilen alt sınır).
- k=5/15; en az %60 geçerli geçmiş gerekir. Eksik geçmiş maske ile kapatılır;
  tahmin mevcut kola devam eder. Kayıt sınırı ve dakika boşlukları korunur.
- Ölçekleme, doldurma ve payda alt sınırı yalnız eğitimden öğrenilir.

## Adil karşılaştırmalar

| Model | Amaç |
|---|---|
| KNN, SVM, Random Forest | Geleneksel HRV karşılaştırmaları |
| CNN / HRV ağı | Her kolun tek başına katkısı |
| baseline | CNN-HRV, basit yan yana ekleme |
| context | CNN-HRV + aynı geçmişin medyan/MAD değerleri |
| delta | PMHCF ile aynı değişim girdileri, basit ekleme |
| pmhcf | Mevcut HRV ve 5/15 dakika farklarını maskeli ağırlıklandırma |
| pmhcf5 / pmhcf15 | Tek ölçek kontrolleri |

Ortak CNN, özellik listesi, ayrım ve eğitim bütçesi kullanılır. Parametre sayıları
raporlanır. Kazancın sadece kapasite artışından gelmediği ek çalışmalarla sınanmalıdır.
Geleneksel modellerin küçük ayar taraması ve karar eşiği yalnız doğrulamada seçilir.

## Değerlendirme

- Grup bazlı yaklaşık %60/%20/%20 eğitim/doğrulama/test. Doğrulanmış kişi eşlemesi
  varsa CSV ile verilir; yoksa yalnız kayıt bağımsızlığı iddia edilir. Resmî 35/35
  ayrımı farklı kişileri garanti ediyor sayılmaz.
- `train` test performansını ölçmez. Mimari/seçim bittikten sonra ayrı `evaluate`
  komutu kilitli testte çalışır. Tekrar testten model seçmek bilimsel sonucu bozar.
- Ana ölçüt apne F1; duyarlılık, özgüllük, PR-AUC (average precision), AUROC da verilir.
- Gerçek deneyde 5 başlangıç; ortalama/SS ve aynı test örneklerinde eşleştirilmiş
  kişi/grup bootstrap. Kayıt kimliğiyle hesaplanan aralık kişi genellemesi kanıtı değildir.
- Örnek hedef: baseline'a göre +0.02 F1; duyarlılık/özgüllükte >0.02 kayıp olmaması.
  Hedef deney öncesi ekipçe kesinleştirilir. PMHCF-delta karşılaştırması özel fusion'ı sınar.

## Teslim sonrası araştırma

1. Kişi eşlemelerini doğrulamak, R-tepelerini ve RR temizliğini uzmanla denetlemek.
2. Kapsamlı özgünlük taraması; özellikle kişisel referans ve çok ölçekli fusion farkı.
3. Tam veri, tekrarlı eğitim, kapasite eşleme ve mümkünse dış veri doğrulaması.
4. Negatif sonuçları da raporlamak. İlk demo/smoke sonuçlarını başarı kanıtı saymamak.

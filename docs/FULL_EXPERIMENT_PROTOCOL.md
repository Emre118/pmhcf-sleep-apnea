# Tam gece deneyi: 27 Kasım 2026

Bu protokol yeni tam veri modelleri eğitilmeden ve yeni test puanları görülmeden yazıldı.
Amaç sonuç üretmek; üstünlük varsayılmaz ve olumsuz deneyler saklanır.

## Önceki denemenin sınırı

Önceki altı kaydın ilk 60 dakikası ve iki eğitim dönemi yalnız yazılım denemesiydi.
a01, a02, a03, c01, c02 ve c03 kayıtları artık görülmüş geliştirme verisidir.
Bu kayıtların aynı kişiye atfedilen diğer kayıtları da yeni testten çıkarılır.

## Veri ve gruplar

- 34 öğrenme kaydının bütün etiketli, tam dakikaları; c06 bilinen kopya olduğu için yok.
- Aynı XQRS, dört HRV özelliği, nedensel filtre ve geçmiş 5/15 dakika tanımı tüm modellere uygulanır.
- `configs/literature_groups.csv`: Sensors 2022, 22(2), 510, Tablo 1'deki yayımlanmış
  kişi çıkarımları. Bunlar veri sağlayıcısından alınmış doğrulanmış hasta kimlikleri değildir.
- Makaledeki c05/c06 ayrımı, PhysioNet'in bilinen kopya açıklamasına göre birleştirildi.
- Yalnız öğrenme kayıtları kullanılır; x kayıtları ve onların çelişkili kimlik eşlemeleri bu deneyde yoktur.
- 100 sabit grup ayrım adayı arasından sınıf oranı dengesiyle seçim, tohum 42.
  Model puanı kullanılmaz. Yeni testte önceden görülen altı kaydın hiçbir grubu bulunamaz.
- Eğitim/doğrulama/test yaklaşık %60/%20/%20; grup birimleri bölünmez.

## Modeller ve geliştirme

- baseline: mevcut CNN + HRV.
- pmhcf: ilk maskeli çok ölçekli karışım.
- pmhcf_residual: mevcut HRV'yi ayrı yoldan koruyup kişisel değişim karışımını ekleyen aday.
- baseline_capacity: residual adayla tam aynı parametre sayısı ve yapısı; geçmiş yerine
  mevcut HRV'nin kopyalarını alır. Ek kapasiteyi kontrol eder.
- delta ve context: aynı geçmiş değişimleri / medyan-MAD bilgisiyle düz birleştirme kontrolleri.
- KNN, SVM, Random Forest: mevcut HRV üzerinde geleneksel modeller.

Ortak CNN ve aynı eğitim kaybı korunur. Yeni algoritmanın iyi görünmesi için baseline
eğitimi kısaltılmaz. Her sinir ağı için öğrenme hızı 0.001 ve 0.0003; en fazla 30 dönem,
erken durdurma sabrı 7, parti 64. İlk iki başlangıç (42,43) ile ortalama doğrulama F1
üzerinden öğrenme hızı seçilir. Eşitlikte daha yüksek ortalama doğrulama AP, ardından
0.001 tercih edilir. PMHCF'nin iki sürümü de saklanır; birincil aday aynı doğrulama
kuralıyla seçilir. Karar eşikleri yalnız doğrulamada seçilir. Geleneksel modellerin
mevcut küçük ayar taraması da yalnız doğrulamadadır.

Seçilen ayarlarda toplam beş başlangıç (42..46). Tamamlanmış ilk iki koşu tekrar
eğitilmez. Beş koşunun hepsi raporlanır, en iyi başlangıç seçilmez. Test açılmadan
seçilen ayarlar ve aday JSON dosyasına yazılır. Testten sonra yeni ayar aranmaz.

## Başarı ve belirsizlik

Ana ölçüt beş başlangıçta ortalama apne F1. Hedef baseline'a göre en az +0.02;
ortalama duyarlılık ve özgüllükte 0.02'den fazla kayıp olmaması. Kapasite kontrolü,
delta ve context karşılaştırmaları mekanizmayı sınar. AP, AUROC ve karışıklık sayıları
ikincil ölçütlerdir; F1 başarısızlığını gizlemek için başka ölçüte geçilmez.

Eşleştirilmiş test grupları ve eğitim başlangıçları yeniden örneklenerek farkın
%95 bootstrap aralığı verilir. Az sayıda test grubu nedeniyle aralık keşifseldir;
çıkarılmış kişi eşlemeleri kesin kişi bağımsızlığı veya klinik doğrulama kanıtı sayılmaz.
Yalnız ortalama artışı görülmesi ile güvenilir üstünlük ayrı raporlanır.

## Kaynaklar

- https://physionet.org/content/apnea-ecg/1.0.0/
- https://www.mdpi.com/1424-8220/22/2/510 (Tablo 1, çıkarılmış kişi grupları)
- https://pytorch.org/get-started/locally/ (CUDA destekli kurulum)

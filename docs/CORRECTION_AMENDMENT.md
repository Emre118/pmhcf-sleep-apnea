# Test açılmadan eklenen geliştirme deneyi

27 Kasım 2026. İlk 24 doğrulama koşusunda standart modelin ortalama F1'i 0.642,
ilk PMHCF'nin 0.631, HRV bilgisini koruyan sürümün 0.629 oldu. Bu aşamada hiçbir
yeni test tahmini veya test puanı hesaplanmadı. İlk deneyin bütün koşulları ve
sonuçları korunur. Aşağıdaki ek geliştirme, bu olumsuz doğrulama bulgusuna yanıt olarak yapıldı.

## Hipotez

Ortak CNN yeniden öğrenilirken küçük kişisel değişim kolunun katkısı kararsızlaşabilir.
Bu bir nedensellik kanıtı değil, sınanacak eğitim hipotezidir. Standart modelin beş
ayrı eğitilmiş kopyası dondurulur. Her kopyanın logitine düşük boyutlu, düzenlileştirilmiş
bir HRV düzeltmesi eklenir. Temel modelin ağırlıkları güncellenmez.

PMHCF düzeltmesi: mevcut 8 HRV/eksiklik girdisi + iki ölçekte 8 imzalı fark + bunların
8 mutlak değeri + 2 geçmiş maskesi = 26 girdi. Eksik geçmiş sıfırlanır. Düzeltme
özellikleri yalnız eğitimde ölçeklenir; 26 katsayı ve bir sabit terim öğrenilir.
Çıktı sigmoid(standart model logiti + kişisel düzeltme) biçimindedir.

Kontroller: (1) aynı 26 girdili, yalnız mevcut HRV'nin polinomlarını kullanan düzeltme;
(2) yalnız sabit logit düzeltmesi; (3) yalnız 5 dakika; (4) yalnız 15 dakika.
Bu kontroller kazancın sırf ek kalibrasyon, ek doğrusal katsayılar veya tek bir
ölçekten gelip gelmediğini inceler. Mevcut HRV kontrolünde geçmiş bilgisi yoktur.

## Seçim kuralı

- Önceki kilitli ayrım, aynı veri ve standart modelin doğrulamada seçilen ayarı korunur.
- Düzeltme için sınıf ağırlıklı lojistik kayıp + L2; katsayı cezaları 0.001, 0.01, 0.1, 1.
  Sabit terim cezalandırılmaz. Yalnız sabit düzeltmesinde bir ayar yeterlidir.
- İlk iki başlangıcın (42,43) ortalama doğrulama F1'i ile ceza seçilir; eşitlikte AP,
  ardından daha güçlü ceza. En iyi test koşulu seçilmez.
- Çok ölçekli düzeltme, ilk deneyde seçilen PMHCF'den doğrulamada iyi ise yeni birincil
  aday olur; değilse ilk aday korunur. Tek ölçek kontrolleri birincil aday seçimine girmez.
- Seçim sonrası beş başlangıcın tamamı (42..46). İlk deneydeki dokuz model ve bu beş
  düzeltme modeli birlikte raporlanır. Test açılmadan ek seçim ve katsayı dosyaları kilitlenir.
- Önceki başarı hedefi (+0.02 F1; duyarlılık/özgüllükte en fazla 0.02 kayıp) değişmez.
  Testten sonra bu deneyde yeni ayar veya model araması yapılmaz.

Bu ek çalışma önceden tasarlanmış ilk aramanın parçasıymış gibi sunulmaz; doğrulama
sonucundan sonra, test görülmeden yapılan geliştirme olarak belirtilir. Tek ayrımın
ve tekrar kullanılan doğrulama grubunun sınırlılığı sonuç raporunda kalır.

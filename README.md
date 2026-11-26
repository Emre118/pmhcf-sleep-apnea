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

## Başlangıç

Python 3.12 önerilir. Windows PowerShell'de proje klasörünü açın:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pmhcf --help
```

Bu bilgisayarda `.venv` hazırlandıysa ilk iki adımı yeniden uygulamak gerekmez.
Çalışma komutları ve doğrulama bilgileri uygulama tamamlandığında bu kılavuzda yer alır.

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

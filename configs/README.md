# Veri ayrımı

`python -m pmhcf split --data data/processed --out configs/split.json`
komutu veri parmak izi, kayıt listeleri ve grup kimlikleri içeren ayrımı oluşturur.
Var olan ayrımın üzerine yazmaz. Bütün modeller aynı dosyayı kullanmalıdır.

Kişi eşlemesi doğrulanmışsa `--groups path/to/groups.csv` verin. CSV başlığı:

```csv
record,group_id
```

Her kayıt için gerçek/doğrulanmış bir grup kimliği girilmeli. Yaş/cinsiyet benzerliğinden
kimlik uydurulmamalı. Eşleme yoksa yazılım açıkça `record_only_not_subject_verified`
işareti kullanır; yalnızca farklı kayıtlar üzerinde test yapıldığını söyler.

"""Report every frozen model and paired seed/group uncertainty, without model selection."""
from pathlib import Path
import html
import json
import numpy as np
import pandas as pd

ROOT=Path('runs/full_v1')
NAMES={'baseline':'Standart CNN–HRV', 'baseline_capacity':'Eşit kapasiteli kontrol',
       'pmhcf':'İlk PMHCF', 'pmhcf_residual':'HRV bilgisini koruyan PMHCF',
       'delta':'Düz değişim birleşimi', 'context':'Geçmiş istatistik kontrolü',
       'knn':'KNN','svm':'SVM','rf':'Random Forest'}


def counts(y,p):
    return np.array([np.sum((y==1)&(p==1)),np.sum((y==0)&(p==1)),np.sum((y==1)&(p==0))])


def f1(c):
    denominator=2*c[...,0]+c[...,1]+c[...,2]
    return np.divide(2*c[...,0],denominator,out=np.zeros_like(denominator,dtype=float),where=denominator>0)


def paired_uncertainty(root,base,candidate,seeds,repetitions=5000):
    aa=[]; bb=[]; reference=None; groups=None
    for seed in seeds:
        a=pd.read_csv(root/f'{base}_seed{seed}'/'test_predictions.csv').sort_values('sample_id').reset_index(drop=True)
        b=pd.read_csv(root/f'{candidate}_seed{seed}'/'test_predictions.csv').sort_values('sample_id').reset_index(drop=True)
        columns=['sample_id','group_id','label','dataset_fingerprint','partition','grouping','seed']
        if a.sample_id.duplicated().any() or b.sample_id.duplicated().any() or not a[columns].equals(b[columns]):
            raise ValueError('Predictions are not paired on identical data and seeds.')
        if set(a.partition)!={'test'} or set(a.seed)!={seed} or set(a.model)!={base} or set(b.model)!={candidate}:
            raise ValueError('Incorrect partition, model or seed.')
        stable=['sample_id','group_id','label','dataset_fingerprint','partition','grouping']
        if reference is not None and not a[stable].equals(reference): raise ValueError('Data differ across seeds.')
        reference=a[stable]; groups=sorted(a.group_id.unique())
        y=a.label.to_numpy(); pa=a.prediction.to_numpy(); pb=b.prediction.to_numpy()
        aa.append([counts(y[a.group_id==g],pa[a.group_id==g]) for g in groups])
        bb.append([counts(y[a.group_id==g],pb[a.group_id==g]) for g in groups])
    if len(groups)<2 or len(seeds)<2: raise ValueError('At least two groups and two seeds are required.')
    a=np.asarray(aa); b=np.asarray(bb)
    rng=np.random.default_rng(20261127); differences=[]
    for _ in range(repetitions):
        ss=rng.integers(len(seeds),size=len(seeds)); gg=rng.integers(len(groups),size=len(groups))
        differences.append(float((f1(b[ss][:,gg].sum(1))-f1(a[ss][:,gg].sum(1))).mean()))
    return {'base':base,'candidate':candidate,'mean_f1_difference':float((f1(b.sum(1))-f1(a.sum(1))).mean()),
            'ci95':np.quantile(differences,[.025,.975]).tolist(),'seeds':list(seeds),'n_groups':len(groups),
            'repetitions':repetitions,'bootstrap_seed':20261127,
            'method':'Paired two-way resampling of inferred subject groups and training seeds; mean minute-level F1 difference.'}


def main():
    selection=json.loads((ROOT/'selection.json').read_text(encoding='utf-8'))
    primary=selection['primary_candidate']; selected=ROOT/'selected'
    frame=pd.read_csv(selected/'test_summary.csv'); seeds=sorted(frame.seed.unique().tolist())
    if len(seeds)!=5 or len(frame)!=45: raise ValueError('Expected all 9 models and all 5 seeds.')
    for model,rows in frame.groupby('model'):
        if sorted(rows.seed.tolist())!=seeds: raise ValueError(f'Missing/repeated seeds: {model}')
    metrics=['f1','sensitivity','specificity','average_precision','auroc']
    means=frame.groupby('model')[metrics].mean(); stds=frame.groupby('model')[metrics].std()
    comparisons={base:paired_uncertainty(selected,base,primary,seeds) for base in ('baseline','baseline_capacity','delta','context')}
    gap=means.loc[primary]-means.loc['baseline']
    target=bool(gap.f1>=.02 and gap.sensitivity>=-.02 and gap.specificity>=-.02)
    supported=bool(target and comparisons['baseline']['ci95'][0]>0)
    report={'primary_candidate':primary,'selection':'validation only; seeds 42,43',
            'mean_metrics':means.to_dict(orient='index'),'standard_deviations':stds.to_dict(orient='index'),
            'comparisons':comparisons,'target_met':target,'positive_ci_and_target':supported,
            'note':'Inferred identities, one small held-out group split, exploratory research; not clinical validation.'}
    (ROOT/'comparison_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    rows=[]
    for model in NAMES:
        m=means.loc[model]; s=stds.loc[model]
        rows.append(f'<tr class="{"primary" if model==primary else ""}"><td>{NAMES[model]}</td>'
                    f'<td>{m.f1*100:.2f} ± {s.f1*100:.2f}</td><td>{m.sensitivity*100:.2f}</td>'
                    f'<td>{m.specificity*100:.2f}</td><td>{m.average_precision:.3f}</td><td>{m.auroc:.3f}</td></tr>')
    ci=comparisons['baseline']['ci95']
    if supported: verdict='Önceden belirlenen başarı hedefi karşılandı; bu test ayrımındaki bulgu olumludur.'
    elif target: verdict='Ortalama başarı hedefi karşılandı; belirsizlik aralığı üstünlük iddiasını desteklemiyor.'
    elif gap.f1>0: verdict='Ortalama F1 arttı, ancak önceden belirlenen başarı koşullarının tamamı karşılanmadı.'
    else: verdict='Bu deneyde önerilen yöntem standart modeli geçmedi.'
    bars=''.join(f'<div class="barrow"><span>{NAMES[m]}</span><div class="track"><div style="width:{means.loc[m,"f1"]*100:.2f}%"></div></div><b>{means.loc[m,"f1"]*100:.2f}</b></div>' for m in NAMES)
    split=json.loads(Path('configs/full_v1_split.json').read_text(encoding='utf-8'))
    page=f'''<!doctype html><html lang="tr"><meta charset="utf-8"><title>PMHCF — Tam gece deney sonuçları</title>
<style>body{{font:16px system-ui;color:#182c44;background:#eef3f8;margin:0}}main{{max-width:1060px;margin:35px auto;background:white;padding:38px;border-radius:16px}}h1{{font-size:30px}}h2{{font-size:21px;margin-top:32px}}.notice{{padding:20px;background:#eff4ff;border-left:5px solid #386cca;line-height:1.6}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:12px;text-align:left;border-bottom:1px solid #dce4ef}}th{{background:#edf2f7}}.primary{{font-weight:700;background:#eef7ff}}small{{color:#506477}}.barrow{{display:grid;grid-template-columns:240px 1fr 55px;gap:14px;align-items:center;margin:12px 0}}.track{{background:#e7eef6;border-radius:5px;overflow:hidden}}.track div{{background:#3976b7;height:18px}}p,li{{line-height:1.6}}code{{background:#edf2f7;padding:2px 5px}}@media(max-width:700px){{main{{padding:16px}}.barrow{{grid-template-columns:160px 1fr 40px}}table{{font-size:12px}}}}@media print{{body{{background:white}}main{{margin:0;padding:15px}}}}</style>
<main><small>27 Kasım 2026 · Gerçek PhysioNet verisi · Beş eğitim başlangıcı</small><h1>Personalized Multi-Scale HRV Change Fusion</h1>
<div class="notice"><b>{verdict}</b><br>Doğrulamada seçilen aday: {NAMES[primary]}.<br>
Standart modele göre ortalama F1 farkı: <b>{gap.f1*100:+.2f} yüzde puan</b>.
Eşleştirilmiş %95 bootstrap aralığı: [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] yüzde puan.</div>
<h2>Aynı test verisinde bütün modeller</h2><p>F1: beş koşunun ortalaması ± standart sapması. Duyarlılık ve özgüllük yüzdedir. AP ve AUROC 0–1 arasındadır.</p>
<table><thead><tr><th>Model</th><th>F1 (%)</th><th>Duyarlılık (%)</th><th>Özgüllük (%)</th><th>AP</th><th>AUROC</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>Ortalama F1 karşılaştırması</h2>{bars}
<h2>Deney nasıl yapıldı?</h2><ul><li>34 tam gece kaydı, 16.556 dakika; ilk 60 dakika sınırı kaldırıldı.</li>
<li>Eğitim, doğrulama ve test grupları ayrıldı. Daha önce incelenen altı kaydın grupları yeni teste alınmadı.</li>
<li>Her sinir ağı için aynı iki öğrenme hızı ve aynı azami 30 dönem. Seçim yalnız doğrulamada; ardından 42–46 başlangıçlarının tamamı raporlandı.</li>
<li>Aynı parametre sayılı kontrol, ek kapasitenin etkisini; delta/context kontrolleri özel birleşimin katkısını sınar.</li>
<li>Başarı hedefi: F1 artışı en az 2 yüzde puan, duyarlılık/özgüllükte 2 yüzde puandan büyük kayıp olmaması.</li></ul>
<h2>Sınırlar</h2><p>Kişi grupları yayımlanmış çıkarımlara dayanır; veri sağlayıcısından doğrulanmış kimlikler değildir. Testte yalnız {comparisons['baseline']['n_groups']} çıkarılmış kişi grubu vardır. Güven aralığı keşifseldir. Bu çalışma özgünlük, dış veri başarısı veya klinik tanı doğrulaması sağlamaz. HRV, uzman denetimli NN aralıkları yerine otomatik R-tepelerinden hesaplanmıştır.</p>
<p>Test kayıtları: {html.escape(', '.join(split['records']['test']))}. Önceki 360 dakikalık denemenin skorları bu tabloya dahil değildir.</p>
<p><a href="https://physionet.org/content/apnea-ecg/1.0.0/">Veri kaynağı</a> · <a href="https://www.mdpi.com/1424-8220/22/2/510">Kişi grubu çıkarımlarının kaynağı (Tablo 1)</a></p></main></html>'''
    (ROOT/'sonuclar.html').write_text(page,encoding='utf-8')
    print(verdict,flush=True); print('F1 difference',gap.f1,'CI',ci,flush=True)


if __name__=='__main__': main()

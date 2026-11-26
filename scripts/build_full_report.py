"""Report every frozen model and paired seed/group uncertainty, without model selection."""
from pathlib import Path
import base64
import html
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path('runs/full_v1')
NAMES={'baseline':'Standart CNN–HRV', 'baseline_capacity':'Eşit kapasiteli kontrol',
       'pmhcf':'İlk PMHCF', 'pmhcf_residual':'HRV bilgisini koruyan PMHCF',
       'delta':'Düz değişim birleşimi', 'context':'Geçmiş istatistik kontrolü',
       'knn':'KNN','svm':'SVM','rf':'Random Forest'}
EXTRA_NAMES={'pmhcf_correction':'PMHCF kişisel düzeltme', 'current_correction':'Mevcut HRV düzeltme kontrolü',
             'bias_correction':'Sabit kalibrasyon kontrolü','pmhcf_correction5':'PMHCF düzeltme: yalnız 5 dk',
             'pmhcf_correction15':'PMHCF düzeltme: yalnız 15 dk'}


def counts(y,p):
    return np.array([np.sum((y==1)&(p==1)),np.sum((y==0)&(p==1)),np.sum((y==1)&(p==0))])


def f1(c):
    denominator=2*c[...,0]+c[...,1]+c[...,2]
    return np.divide(2*c[...,0],denominator,out=np.zeros_like(denominator,dtype=float),where=denominator>0)


def paired_uncertainty(root,base,candidate,seeds,repetitions=5000,extra_root=None):
    aa=[]; bb=[]; reference=None; groups=None
    for seed in seeds:
        base_root=extra_root if extra_root is not None and base in EXTRA_NAMES else root
        candidate_root=extra_root if extra_root is not None and candidate in EXTRA_NAMES else root
        a=pd.read_csv(base_root/f'{base}_seed{seed}'/'test_predictions.csv').sort_values('sample_id').reset_index(drop=True)
        b=pd.read_csv(candidate_root/f'{candidate}_seed{seed}'/'test_predictions.csv').sort_values('sample_id').reset_index(drop=True)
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
    names=NAMES.copy(); extra_root=None
    if (ROOT/'correction_selection.json').exists():
        selection=json.loads((ROOT/'correction_selection.json').read_text(encoding='utf-8'))
        primary=selection['primary_candidate']; extra_root=ROOT/'corrections_selected'
        frame=pd.concat([frame,pd.read_csv(extra_root/'test_summary.csv')],ignore_index=True)
        names.update(EXTRA_NAMES)
    if len(seeds)!=5 or len(frame)!=len(names)*5 or set(frame.model)!=set(names):
        raise ValueError('Expected every declared model and all 5 seeds.')
    frame.to_csv(ROOT/'test_all_summary.csv',index=False)
    for model,rows in frame.groupby('model'):
        if sorted(rows.seed.tolist())!=seeds: raise ValueError(f'Missing/repeated seeds: {model}')
    metrics=['f1','sensitivity','specificity','average_precision','auroc']
    means=frame.groupby('model')[metrics].mean(); stds=frame.groupby('model')[metrics].std()
    controls=['baseline','baseline_capacity','delta','context']
    if extra_root: controls+=['current_correction','bias_correction','pmhcf_correction5','pmhcf_correction15']
    comparisons={base:paired_uncertainty(selected,base,primary,seeds,extra_root=extra_root) for base in controls}
    gap=means.loc[primary]-means.loc['baseline']
    target=bool(gap.f1>=.02 and gap.sensitivity>=-.02 and gap.specificity>=-.02)
    supported=bool(target and comparisons['baseline']['ci95'][0]>0)
    report={'primary_candidate':primary,'selection':'validation only; seeds 42,43',
            'mean_metrics':means.to_dict(orient='index'),'standard_deviations':stds.to_dict(orient='index'),
            'comparisons':comparisons,'target_met':target,'positive_ci_and_target':supported,
            'note':'Inferred identities, one small held-out group split, exploratory research; not clinical validation.'}
    (ROOT/'comparison_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    rows=[]
    for model in names:
        m=means.loc[model]; s=stds.loc[model]
        rows.append(f'<tr class="{"primary" if model==primary else ""}"><td>{names[model]}</td>'
                    f'<td>{m.f1*100:.2f} ± {s.f1*100:.2f}</td><td>{m.sensitivity*100:.2f}</td>'
                    f'<td>{m.specificity*100:.2f}</td><td>{m.average_precision:.3f}</td><td>{m.auroc:.3f}</td></tr>')
    ci=comparisons['baseline']['ci95']
    if supported: verdict='Önceden belirlenen başarı hedefi karşılandı; bu test ayrımındaki bulgu olumludur.'
    elif target: verdict='Ortalama başarı hedefi karşılandı; belirsizlik aralığı üstünlük iddiasını desteklemiyor.'
    elif gap.f1>0: verdict='Ortalama F1 arttı, ancak önceden belirlenen başarı koşullarının tamamı karşılanmadı.'
    else: verdict='Bu deneyde önerilen yöntem standart modeli geçmedi.'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,8),layout='constrained')
    order=list(names); values=means.loc[order,'f1'].to_numpy()*100
    errors=stds.loc[order,'f1'].to_numpy()*100
    colors=['#087e8b' if m==primary else '#517ca8' for m in order]
    ax.barh([names[m] for m in order],values,xerr=errors,color=colors,capsize=3)
    ax.invert_yaxis(); ax.set_xlim(0,100); ax.set_xlabel('Apne F1 (%) — 5 başlangıç ortalaması ± standart sapma')
    ax.set_title('Aynı ayrılmış test verisinde bütün modeller',loc='left',pad=15)
    ax.xaxis.grid(True,alpha=.2); ax.set_axisbelow(True)
    for i,(value,error) in enumerate(zip(values,errors)):
        ax.text(min(value+error+1.5,94),i,f'{value:.2f}',va='center',fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    figure=ROOT/'f1_karsilastirma.png'; fig.savefig(figure,dpi=170); plt.close(fig)
    bars='<img alt="Bütün modellerin ortalama F1 ve standart sapması" style="width:100%;height:auto" src="data:image/png;base64,'+base64.b64encode(figure.read_bytes()).decode()+'">'
    split=json.loads(Path('configs/full_v1_split.json').read_text(encoding='utf-8'))
    page=f'''<!doctype html><html lang="tr"><meta charset="utf-8"><title>PMHCF — Tam gece deney sonuçları</title>
<style>body{{font:16px system-ui;color:#182c44;background:#eef3f8;margin:0}}main{{max-width:1060px;margin:35px auto;background:white;padding:38px;border-radius:16px}}h1{{font-size:30px}}h2{{font-size:21px;margin-top:32px}}.notice{{padding:20px;background:#eff4ff;border-left:5px solid #386cca;line-height:1.6}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:12px;text-align:left;border-bottom:1px solid #dce4ef}}th{{background:#edf2f7}}.primary{{font-weight:700;background:#eef7ff}}small{{color:#506477}}.barrow{{display:grid;grid-template-columns:240px 1fr 55px;gap:14px;align-items:center;margin:12px 0}}.track{{background:#e7eef6;border-radius:5px;overflow:hidden}}.track div{{background:#3976b7;height:18px}}p,li{{line-height:1.6}}code{{background:#edf2f7;padding:2px 5px}}@media(max-width:700px){{main{{padding:16px}}.barrow{{grid-template-columns:160px 1fr 40px}}table{{font-size:12px}}}}@media print{{body{{background:white}}main{{margin:0;padding:15px}}}}</style>
<main><small>27 Kasım 2026 · Gerçek PhysioNet verisi · Beş eğitim başlangıcı</small><h1>Personalized Multi-Scale HRV Change Fusion</h1>
<div class="notice"><b>{verdict}</b><br>Doğrulamada seçilen aday: {names[primary]}.<br>
Standart modele göre ortalama F1 farkı: <b>{gap.f1*100:+.2f} yüzde puan</b>.
Eşleştirilmiş %95 bootstrap aralığı: [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] yüzde puan.</div>
<h2>Aynı test verisinde bütün modeller</h2><p>F1: beş koşunun ortalaması ± standart sapması. Duyarlılık ve özgüllük yüzdedir. AP ve AUROC 0–1 arasındadır.</p>
<table><thead><tr><th>Model</th><th>F1 (%)</th><th>Duyarlılık (%)</th><th>Özgüllük (%)</th><th>AP</th><th>AUROC</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>Ortalama F1 karşılaştırması</h2>{bars}
<h2>Deney nasıl yapıldı?</h2><ul><li>34 tam gece kaydı, 16.556 dakika; ilk 60 dakika sınırı kaldırıldı.</li>
<li>Eğitim, doğrulama ve test grupları ayrıldı. Daha önce incelenen altı kaydın grupları yeni teste alınmadı.</li>
<li>Her sinir ağı için aynı iki öğrenme hızı ve aynı azami 30 dönem. Seçim yalnız doğrulamada; ardından 42–46 başlangıçlarının tamamı raporlandı.</li>
<li>Aynı parametre sayılı kontrol, ek kapasitenin etkisini; delta/context kontrolleri özel birleşimin katkısını sınar.</li>
<li>İlk doğrulama aramasında üstünlük görülmeyince, test açılmadan ek bir düzeltme deneyi yapıldı. Dondurulmuş standart modele kişisel değişimler eklenerek dört L2 cezası doğrulamada karşılaştırıldı. Mevcut HRV, sabit kalibrasyon ve tek ölçek kontrolleri de rapora dahil edildi.</li>
<li>Başarı hedefi: F1 artışı en az 2 yüzde puan, duyarlılık/özgüllükte 2 yüzde puandan büyük kayıp olmaması.</li></ul>
<h2>Sınırlar</h2><p>Kişi grupları yayımlanmış çıkarımlara dayanır; veri sağlayıcısından doğrulanmış kimlikler değildir. Testte yalnız {comparisons['baseline']['n_groups']} çıkarılmış kişi grubu vardır. Güven aralığı keşifseldir ve model seçiminin belirsizliğini kapsamaz; ikincil karşılaştırmalar için çoklu karşılaştırma düzeltmesi yapılmadı. Doğrulama grubu ek geliştirmede tekrar kullanıldı. Bu çalışma özgünlük, dış veri başarısı veya klinik tanı doğrulaması sağlamaz. HRV, uzman denetimli NN aralıkları yerine otomatik R-tepelerinden hesaplanmıştır.</p>
<p>Test kayıtları: {html.escape(', '.join(split['records']['test']))}. Önceki 360 dakikalık denemenin skorları bu tabloya dahil değildir.</p>
<p><a href="https://physionet.org/content/apnea-ecg/1.0.0/">Veri kaynağı</a> · <a href="https://www.mdpi.com/1424-8220/22/2/510">Kişi grubu çıkarımlarının kaynağı (Tablo 1)</a></p></main></html>'''
    (ROOT/'sonuclar.html').write_text(page,encoding='utf-8')
    print(verdict,flush=True); print('F1 difference',gap.f1,'CI',ci,flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

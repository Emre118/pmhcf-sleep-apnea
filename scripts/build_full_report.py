"""Report every frozen model and paired seed/group uncertainty, without model selection."""
from pathlib import Path
import base64
import html
import json
import sys
from string import Template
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
    def number(value, signed=False):
        return (f'{value:+.2f}' if signed else f'{value:.2f}').replace('.', ',')
    old=means.loc['baseline']; new=means.loc[primary]
    paired=frame.pivot(index='seed',columns='model',values='f1')
    improved=int((paired[primary]>paired['baseline']).sum())
    repeat_message=(f'{len(seeds)} başlangıcın tamamında F1 arttı.' if improved==len(seeds)
                    else f'{len(seeds)} başlangıcın {improved} tanesinde F1 arttı.')
    finding=('Bu testte yeni sistemin F1 puanı, apneleri yakalama oranı ve normal dakikaları ayırma oranı arttı.'
             if all(gap[k]>0 for k in ('f1','sensitivity','specificity'))
             else 'Bu testte ölçütler farklı yönlerde değişti. F1 ile birlikte duyarlılık ve özgüllük de değerlendirilmelidir.')
    if ci[0]<=0<=ci[1]:
        uncertainty='Yeni yöntemin her kişide daha iyi olduğu henüz kanıtlanmadı. Farkın belirsizlik aralığı sıfırı içeriyor; daha fazla bağımsız kişide doğrulama gerekiyor.'
    elif ci[1]<0:
        uncertainty='Bu karşılaştırma yeni yöntemin üstünlüğünü desteklemiyor. Daha fazla bağımsız kişide doğrulama gerekiyor.'
    else:
        uncertainty='Bu testteki artış için olumlu bulgu var; bunun her kişiye genellendiği veya klinik kullanım için yeterli olduğu henüz gösterilmedi.'
    higher=means[means.f1>new.f1].sort_values('f1',ascending=False)
    if len(higher):
        others=', '.join(f'{html.escape(names[m])} ({number(v*100)})' for m,v in higher.f1.items())
        other_methods=f'F1 puanı daha yüksek olan modeller: {others}. Yeni sürüm bütün yöntemlerin en iyisi değil.'
    else:
        other_methods='Yeni sürüm bu testte en yüksek ortalama F1 puanını verdi; bu tek başına genel üstünlük kanıtı değildir.'
    residual=primary=='pmhcf_correction'
    new_description=('Standart model korunur. Aynı kişinin <strong>önceki 5 ve 15 dakikasına göre HRV değişimi</strong>, tahmine bir düzeltme olarak eklenir.'
                     if residual else 'Mevcut EKG ve HRV bilgisine, aynı kişinin <strong>önceki 5 ve 15 dakikasına göre HRV değişimi</strong> eklenir.')
    n_test=json.loads((selected/f'baseline_seed{seeds[0]}'/'test_metrics.json').read_text(encoding='utf-8'))['n']
    presentation_rows=[]
    for model in names:
        m=means.loc[model]; st=stds.loc[model]
        label=html.escape(names[model])
        if model=='baseline': label='Eski sistem · '+label
        elif model==primary: label='Yeni sistem · '+label
        presentation_rows.append(f'<tr class="{"primary" if model==primary else ""}"><td>{label}<small><code>{html.escape(model)}</code></small></td>'
            f'<td>{number(m.f1*100)} ± {number(st.f1*100)}</td><td>{number(m.sensitivity*100)}</td>'
            f'<td>{number(m.specificity*100)}</td><td>{m.average_precision:.3f}</td><td>{m.auroc:.3f}</td></tr>')
    from report_demo import build_demo
    if primary != 'pmhcf_correction':
        raise ValueError('The replay presentation requires the frozen PMHCF correction candidate.')
    demo=build_demo(ROOT)
    demo_json=json.dumps(demo,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    demo_script=Path(__file__).with_name('report_demo.js').read_text(encoding='utf-8')
    page=Template(Path(__file__).with_name('report_template.html').read_text(encoding='utf-8')).substitute(
        demo_json=demo_json,demo_script=demo_script,
        test_minutes=f'{n_test:,}'.replace(',','.'),seed_count=str(len(seeds)),
        old_f1=number(old.f1*100),new_f1=number(new.f1*100),f1_delta=number(gap.f1*100,True),
        primary_name=html.escape(names[primary]),primary_code=html.escape(primary),new_description=new_description,
        old_sensitivity=number(old.sensitivity*100),new_sensitivity=number(new.sensitivity*100),
        sensitivity_delta=number(gap.sensitivity*100,True),old_specificity=number(old.specificity*100),
        new_specificity=number(new.specificity*100),specificity_delta=number(gap.specificity*100,True),
        repeat_message=repeat_message,finding=finding,uncertainty=uncertainty,other_methods=other_methods,
        third_step_title='İlk tahmin güncellenir.' if residual else 'Bilgiler birlikte değerlendirilir.',
        third_step_description=('Standart modelin ağırlıkları korunur. Eğitimde öğrenilen küçük düzeltme, kişisel değişimleri kullanarak tahmini günceller.'
                                if residual else 'Model, mevcut dakika ile geçmişe göre değişimi birlikte kullanarak apne tahmini üretir.'),
        model_count=str(len(names)),all_rows=''.join(presentation_rows),all_chart=bars,
        group_count=str(comparisons['baseline']['n_groups']),ci_low=number(ci[0]*100,True),ci_high=number(ci[1]*100,True),
        verdict=html.escape(verdict),test_records=html.escape(', '.join(split['records']['test'])))
    (ROOT/'sonuclar.html').write_text(page,encoding='utf-8')
    print(verdict,flush=True); print('F1 difference',gap.f1,'CI',ci,flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

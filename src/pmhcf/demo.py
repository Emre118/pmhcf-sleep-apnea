"""Artificial signals for software verification, never clinical performance evidence."""
import numpy as np
from .data import save_dataset, normalize_window
from .features import hrv_from_peaks


def synthetic_dataset(out, n_records=10, minutes=24, seed=7):
    if n_records<6 or minutes<16: raise ValueError('Demo needs >=6 records and >=16 minutes.')
    rng=np.random.default_rng(seed)
    def records():
        for r in range(n_records):
            ecg=[]; hrv=[]; labels=[]; ratios=[]
            personal_rr=rng.uniform(.7,1.1)
            for minute in range(minutes):
                label=int((minute+r)%12>=6)
                rr=personal_rr + (.12 if label else .02)*np.sin(np.arange(120)*.6) + rng.normal(0,.008,120)
                peaks=np.cumsum(rr)*100; peaks=peaks[peaks<6000].astype(int)
                signal=rng.normal(0,.03,6000)
                shape=np.exp(-np.arange(-5,6)**2/4)
                for peak in peaks:
                    if 5<=peak<5995: signal[peak-5:peak+6]+=shape
                values,ratio=hrv_from_peaks(peaks,100)
                ecg.append(normalize_window(signal)); hrv.append(values); labels.append(label); ratios.append(ratio)
            yield f'demo{r:02d}',np.asarray(ecg),np.asarray(hrv),np.asarray(labels),np.arange(minutes),np.asarray(ratios)
    save_dataset(out,records(),'synthetic_demo',{'seed':seed,'note':'Artificial software test; no physiological or clinical validity.'})

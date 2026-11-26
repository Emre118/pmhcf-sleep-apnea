"""RR-derived short-window features and strictly past-only context."""
from dataclasses import dataclass
import numpy as np

FEATURES = ["mean_rr_ms", "sdnn_ms", "rmssd_ms", "pnn50_fraction"]
WINDOWS = (5, 15)


def hrv_from_peaks(peaks, fs):
    """Conservative range check, not expert NN/ectopy adjudication.

    Adjacent differences never bridge a rejected RR interval.
    Entire unreliable minutes are represented by NaN and explicit masks later.
    """
    peaks = np.asarray(peaks, dtype=float)
    if fs <= 0 or peaks.ndim != 1 or np.any(np.diff(peaks) <= 0):
        raise ValueError("Peaks must be strictly increasing and fs positive.")
    rr = np.diff(peaks) * 1000.0 / fs
    valid = np.isfinite(rr) & (rr >= 300) & (rr <= 2000)
    coverage = float(valid.mean()) if len(rr) else 0.0
    if valid.sum() < 20 or coverage < 0.8:
        return np.full(4, np.nan, dtype=np.float32), coverage
    adjacent = valid[:-1] & valid[1:]
    differences = np.diff(rr)[adjacent]
    if len(differences) < 10:
        return np.full(4, np.nan, dtype=np.float32), coverage
    good = rr[valid]
    return np.array([good.mean(), good.std(ddof=1), np.sqrt(np.mean(differences**2)),
                     np.mean(np.abs(differences) > 50)], dtype=np.float32), coverage


def past_context(hrv, minutes, windows=WINDOWS, fraction=0.6):
    """Reference medians/MADs from actual minute timestamps, excluding t itself."""
    hrv = np.asarray(hrv, dtype=float)
    minutes = np.asarray(minutes)
    if hrv.ndim != 2 or hrv.shape[1] != 4 or len(hrv) != len(minutes):
        raise ValueError("Expected aligned (N, 4) HRV and minute indices.")
    if np.any(np.diff(minutes) <= 0):
        raise ValueError("Minutes must be unique and strictly increasing within a record.")
    medians = np.full((len(hrv), len(windows), 4), np.nan, dtype=np.float32)
    mads = np.full_like(medians, np.nan)
    available = np.zeros((len(hrv), len(windows)), dtype=bool)
    for t, minute in enumerate(minutes):
        for j, window in enumerate(windows):
            begin = np.searchsorted(minutes, minute - window)
            past = hrv[begin:t]
            good = past[np.isfinite(past).all(axis=1)]
            if len(good) >= int(np.ceil(window * fraction)):
                medians[t, j] = np.median(good, axis=0)
                mads[t, j] = np.median(np.abs(good - medians[t, j]), axis=0)
                available[t, j] = True
    return medians, mads, available


@dataclass
class FeatureScaler:
    median: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, train_hrv):
        train_hrv = np.asarray(train_hrv)
        centers, scales = [], []
        for values in train_hrv.T:
            good = values[np.isfinite(values)]
            centers.append(float(np.median(good)) if len(good) else 0.0)
            scales.append(max(float(np.std(good)), 1e-6) if len(good) else 1.0)
        return cls(np.array(centers), np.array(scales))

    def to_dict(self):
        return {"median": self.median.tolist(), "scale": self.scale.tolist(), "features": FEATURES}

    @classmethod
    def from_dict(cls, value):
        if value["features"] != FEATURES:
            raise ValueError("Feature schema differs from fitted preprocessing.")
        return cls(np.asarray(value["median"]), np.asarray(value["scale"]))

    def transform(self, hrv, medians, mads, available):
        missing = ~np.isfinite(hrv)
        h = np.where(missing, self.median, hrv)
        current = np.concatenate([np.clip((h-self.median)/self.scale, -8, 8), missing], axis=1)
        # Fixed dimensional floor plus train-derived scale floor; never fit to test subjects.
        floor = np.maximum(self.scale * .05, np.array([1., 1., 1., .005]))
        delta = (h[:, None, :] - medians) / np.maximum(mads, floor)
        mask = available & ~missing.any(axis=1)[:, None]
        delta = np.where(mask[:, :, None], np.clip(delta, -8, 8), 0)
        context = np.concatenate([(medians-self.median)/self.scale, mads/self.scale], axis=2)
        context = np.where(available[:, :, None], np.clip(context, -8, 8), 0)
        return {"current": current.astype(np.float32), "delta": delta.astype(np.float32),
                "mask": mask.astype(np.float32), "context": context.astype(np.float32),
                "context_mask": available.astype(np.float32)}

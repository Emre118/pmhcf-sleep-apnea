"""Export an offline, outcome-independent replay from frozen test predictions.

No fitting, inference, example ranking or model selection happens here. The
first 90 minutes of every test record are included with training seed 42.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from pmhcf.data import Corpus
from pmhcf.features import FeatureScaler
from pmhcf.io import digest_file


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite(values, decimals=5):
    """JSON null represents unavailable measurements; never replace them with zero."""
    values = np.asarray(values)
    if values.ndim:
        return [finite(v, decimals) for v in values]
    return round(float(values), decimals) if np.isfinite(values) else None


def aligned_predictions(corpus, root, model, seed, threshold, records):
    frame = pd.read_csv(root / "test_predictions.csv")
    keys = ["record", "row", "minute", "label"]
    expected = corpus.index[corpus.index.record.isin(records)]
    frame = frame.sort_values(["record", "minute"]).reset_index(drop=True)
    reference = expected.sort_values(["record", "minute"]).reset_index(drop=True)
    if not frame[keys].equals(reference[keys]):
        raise ValueError(f"Unpaired replay predictions: {model}")
    if frame.sample_id.duplicated().any():
        raise ValueError("Repeated replay sample IDs.")
    for column, value in (("model", model), ("seed", seed), ("partition", "test"),
                          ("dataset_kind", "physionet"), ("dataset_fingerprint", corpus.fingerprint)):
        if set(frame[column]) != {value}:
            raise ValueError(f"Invalid replay metadata: {column}")
    probability = frame.probability.to_numpy()
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Invalid saved probabilities.")
    if not np.array_equal((probability >= threshold).astype(int), frame.prediction):
        raise ValueError("Saved decisions disagree with the frozen threshold.")
    return frame.set_index(["record", "minute"])


def build_demo(root, data=Path("data/processed_full_v1"), seed=42, prefix_minutes=90):
    from personalized_correction import features_for, apply_correction

    root = Path(root)
    corpus = Corpus(data, verify=True)
    base_dir = root / "selected" / f"baseline_seed{seed}"
    new_dir = root / "corrections_selected" / f"pmhcf_correction_seed{seed}"
    base, new = read(base_dir / "run.json"), read(new_dir / "correction.json")
    if base["dataset_fingerprint"] != corpus.fingerprint or new["dataset_fingerprint"] != corpus.fingerprint:
        raise ValueError("Replay data fingerprint differs from the experiment.")
    if base["split"] != new["split"] or new["seed"] != seed or base["seed"] != seed:
        raise ValueError("Replay must use the same split and seed.")
    if new["baseline_model_sha256"] != digest_file(base_dir / "model.pt") or new["baseline_metadata_sha256"] != digest_file(base_dir / "run.json"):
        raise ValueError("The frozen baseline has changed.")
    records = sorted(base["split"]["records"]["test"])
    old = aligned_predictions(corpus, base_dir, "baseline", seed, base["threshold"], records)
    updated = aligned_predictions(corpus, new_dir, "pmhcf_correction", seed, new["threshold"], records)
    scaler = FeatureScaler.from_dict(base["scaler"])
    features = scaler.transform(corpus.hrv, corpus.medians, corpus.mads, corpus.available)
    indices = corpus.index.index[corpus.index.record.isin(records)].to_numpy()
    keys = list(zip(corpus.index.loc[indices, "record"], corpus.index.loc[indices, "minute"]))
    p = np.clip(old.loc[keys, "probability"].to_numpy(), 1e-6, 1-1e-6)
    recomputed = apply_correction(features_for(features, "pmhcf_correction")[indices],
                                  np.log(p)-np.log1p(-p), new["fit"])
    error = float(np.max(np.abs(recomputed-updated.loc[keys, "probability"].to_numpy())))
    if error > 1e-6:
        raise ValueError(f"Replay correction does not reproduce saved scores: {error}")
    payload = {
        "schema": 1, "seed": seed, "prefix_minutes": prefix_minutes,
        "selection": "first 90 elapsed minutes of all test records; no outcome-based selection",
        "dataset_fingerprint": corpus.fingerprint, "fs": 100, "ecg_seconds": 6,
        "thresholds": {"old": base["threshold"], "new": new["threshold"]},
        "correction_max_error": error,
        "floor": finite(np.maximum(scaler.scale*.05, [1., 1., 1., .005])),
        "features": [
            {"name": "Ortalama RR", "unit": "ms", "factor": 1, "explanation": "İki kalp atımı arasındaki ortalama süre."},
            {"name": "SDNN", "unit": "ms", "factor": 1, "explanation": "Atımlar arasındaki sürelerin genel değişkenliği."},
            {"name": "RMSSD", "unit": "ms", "factor": 1, "explanation": "Ardışık atımlar arasındaki süre değişiminin özeti."},
            {"name": "pNN50", "unit": "%", "factor": 100, "explanation": "Ardışık RR süreleri arasında 50 ms'den büyük farkların oranı."}
        ], "records": []
    }
    for record in records:
        rows = corpus.index[corpus.index.record == record]
        points = []
        for index, row in rows[rows.minute < prefix_minutes].iterrows():
            a, b = old.loc[(record, row.minute)], updated.loc[(record, row.minute)]
            points.append({"minute": int(row.minute), "label": int(row.label),
                           "hrv": finite(corpus.hrv[index]), "reference": finite(corpus.medians[index]),
                           "mad": finite(corpus.mads[index]), "available": corpus.available[index].tolist(),
                           "change": finite(features["delta"][index]), "mask": features["mask"][index].astype(bool).tolist(),
                           "old": [float(a.probability), int(a.prediction)],
                           "new": [float(b.probability), int(b.prediction)],
                           "ecg": finite(corpus.signals[record][int(row.row), :600], 3)})
        if not points:
            raise ValueError(f"No replay minutes: {record}")
        payload["records"].append({"id": record, "total_minutes": len(rows), "points": points})
    return payload

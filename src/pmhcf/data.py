"""PhysioNet ingestion, disk-backed ECG windows, and immutable dataset identity."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt
from .features import FEATURES, hrv_from_peaks, past_context
from .io import digest_file, empty_output, read_json, write_json

DEFAULT_RECORDS = ([f"a{i:02d}" for i in range(1, 21)] + [f"b{i:02d}" for i in range(1, 6)]
                   + [f"c{i:02d}" for i in range(1, 11) if i != 6])


def validate_record_names(records):
    if not records or len(records) != len(set(records)):
        raise ValueError("Provide a nonempty list of unique record names.")
    if any(re.fullmatch(r"[abcx]\d{2}", name) is None for name in records):
        raise ValueError("Record IDs must be plain Apnea-ECG names, e.g. a01.")


def download(raw_dir, records=DEFAULT_RECORDS):
    import urllib.request
    validate_record_names(records)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    base = "https://physionet.org/files/apnea-ecg/1.0.0/"
    # Explicit version and public checksums; urllib uses the platform CA trust store.
    # TLS validation remains enabled. Never infer/download a newer database version.
    with urllib.request.urlopen(base + "SHA256SUMS.txt", timeout=30) as response:
        checksums = {line.split()[1].lstrip('*'): line.split()[0]
                     for line in response.read().decode().splitlines() if len(line.split()) == 2}
    files = [f"{record}.{ext}" for record in records for ext in ("dat", "hea", "apn")]
    for filename in files:
        expected = checksums.get(filename)
        if expected is None: raise ValueError(f"No official checksum/annotation available: {filename}")
        target = raw_dir / filename
        if target.exists():
            if digest_file(target) != expected: raise ValueError(f"Existing file failed checksum: {target}")
            continue
        temporary = target.with_suffix(target.suffix + '.part')
        print(f"Downloading {filename}", flush=True)
        with urllib.request.urlopen(base + filename, timeout=30) as response, temporary.open('wb') as stream:
            for chunk in iter(lambda: response.read(1024*1024), b''): stream.write(chunk)
        if digest_file(temporary) != expected: raise ValueError(f"Download failed checksum: {filename}")
        temporary.replace(target)


def normalize_window(signal):
    if not np.isfinite(signal).all():
        return np.zeros_like(signal, dtype=np.float32)
    centered = signal - np.median(signal)
    return np.clip(centered / max(float(np.std(centered)), 1e-6), -10, 10).astype(np.float32)


def save_dataset(out, records, kind, source=None):
    """records: iterable of (id, ECG[N,L], hrv[N,4], labels, minutes, valid_rr)."""
    out = empty_output(out)
    rows, hashes = [], {}
    for name, ecg, hrv, labels, minutes, valid_rr in records:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError("Unsafe record ID.")
        n = len(labels)
        if n == 0 or len(ecg) != n or len(hrv) != n or len(minutes) != n or len(valid_rr) != n:
            raise ValueError(f"Unaligned/empty record {name}")
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Labels must be 0/1.")
        np.save(out / f"{name}.npy", np.asarray(ecg, dtype=np.float32))
        np.savez_compressed(out / f"{name}.npz", hrv=hrv, y=labels, minute=minutes, valid_rr=valid_rr)
        for i, (minute, label) in enumerate(zip(minutes, labels)):
            rows.append({"record": name, "row": i, "minute": int(minute), "label": int(label)})
        hashes[f"{name}.npy"] = digest_file(out / f"{name}.npy")
        hashes[f"{name}.npz"] = digest_file(out / f"{name}.npz")
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    hashes["index.csv"] = digest_file(out / "index.csv")
    write_json(out / "dataset.json", {"schema": 1, "kind": kind, "fs": 100, "window_seconds": 60,
        "features": FEATURES, "hashes": hashes, "source": source or {}})


def prepare(raw_dir, out, records=DEFAULT_RECORDS, max_minutes=None):
    import wfdb
    from wfdb.processing import xqrs_detect
    validate_record_names(records)
    raw_dir = Path(raw_dir)
    source_hashes = {f"{r}.{ext}": digest_file(raw_dir / f"{r}.{ext}")
                     for r in records for ext in ("dat", "hea", "apn")}

    def processed_records():
        for name in records:
            print(f"Preparing {name}", flush=True)
            record = wfdb.rdrecord(str(raw_dir/name), channels=[0])
            if record.fs != 100:
                raise ValueError(f"{name}: expected 100 Hz, received {record.fs}; resampling not implicit.")
            annotations = wfdb.rdann(str(raw_dir/name), "apn")
            length = int(record.fs * 60)
            raw = record.p_signal[:, 0]
            finite = np.isfinite(raw)
            # sosfilt is causal. Invalid samples are filled for filter state only, not HRV validity.
            cleaned = sosfilt(butter(3, [0.5, 35], btype="bandpass", fs=100, output="sos"),
                              np.where(finite, raw, 0))
            ecgs, features, ys, times, ratios = [], [], [], [], []
            for sample, symbol in zip(annotations.sample, annotations.symbol):
                if symbol not in ("A", "N") or sample % length:
                    raise ValueError(f"Unexpected label or minute alignment: {name}, {sample}, {symbol}")
                minute = int(sample // length)
                if max_minutes is not None and minute >= max_minutes:
                    break
                if sample+length > len(raw):
                    continue  # Incomplete trailing minute is not padded into a fake labeled minute.
                window = cleaned[sample:sample+length]
                reliable = finite[sample:sample+length].all() and np.std(window) > 1e-6
                if reliable:
                    peaks = xqrs_detect(window, fs=100, verbose=False)
                    hrv, ratio = hrv_from_peaks(peaks, 100)
                else:
                    hrv, ratio = np.full(4, np.nan), 0.0
                ecgs.append(normalize_window(window) if reliable else np.zeros(length, np.float32))
                features.append(hrv); ys.append(int(symbol == "A")); times.append(minute); ratios.append(ratio)
            yield name, np.asarray(ecgs), np.asarray(features), np.asarray(ys), np.asarray(times), np.asarray(ratios)
    save_dataset(out, processed_records(), "physionet", {"database": "apnea-ecg/1.0.0",
        "raw_sha256": source_hashes, "max_minutes": max_minutes, "r_peaks": "WFDB XQRS per current minute",
        "filter": "causal Butterworth 0.5-35 Hz order 3", "hrv": "RR range 300-2000ms; >=20 intervals; >=80% valid"})


class Corpus:
    def __init__(self, root, verify=True):
        self.root = Path(root)
        self.info = read_json(self.root / "dataset.json")
        self.fingerprint = digest_file(self.root / "dataset.json")
        if self.info["schema"] != 1 or self.info["features"] != FEATURES:
            raise ValueError("Unsupported dataset schema.")
        if verify:
            for filename, expected in self.info["hashes"].items():
                if digest_file(self.root / filename) != expected:
                    raise ValueError(f"Dataset changed: {filename}")
        self.index = pd.read_csv(self.root / "index.csv")
        if self.index.duplicated(["record", "minute"]).any():
            raise ValueError("Duplicate record/minute entries.")
        h, b, m, masks = [], [], [], []
        self.signals = {}
        for record, rows in self.index.groupby("record", sort=False):
            pack = np.load(self.root / f"{record}.npz", allow_pickle=False)
            if not np.array_equal(rows["row"], np.arange(len(rows))) or not np.array_equal(rows["minute"], pack["minute"]):
                raise ValueError("Index and feature arrays are not aligned.")
            if not np.array_equal(rows["label"], pack["y"]):
                raise ValueError("Label mismatch.")
            self.signals[record] = np.load(self.root / f"{record}.npy", mmap_mode="r", allow_pickle=False)
            if self.signals[record].shape != (len(rows), 6000):
                raise ValueError("Expected one 6000-sample ECG window per row.")
            med, mad, valid = past_context(pack["hrv"], pack["minute"])
            h.append(pack["hrv"]); b.append(med); m.append(mad); masks.append(valid)
        # Writer stores each record contiguously. Reject arbitrary interleaving instead of misaligning arrays.
        if list(self.index.record) != [r for r, rows in self.index.groupby("record", sort=False) for _ in range(len(rows))]:
            raise ValueError("Records must be contiguous in index.csv.")
        self.hrv, self.medians, self.mads, self.available = [np.concatenate(x) for x in (h, b, m, masks)]
        self.labels = self.index.label.to_numpy(dtype=np.int64)
        self.record_ids = self.index.record.to_numpy()
        self.row_ids = self.index.row.to_numpy(dtype=np.int64)

    def ecg(self, index):
        return np.array(self.signals[self.record_ids[index]][self.row_ids[index]], copy=True)[None, :]

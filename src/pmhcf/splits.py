"""Group separation and explicit limits of record-level identities."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from .io import read_json, write_json


def make_split(corpus, path, groups_csv=None, seed=42, test_exclude_records=()):
    if Path(path).exists():
        raise ValueError("Split already exists; do not silently replace a locked split.")
    records = list(corpus.index.record.unique())
    if groups_csv:
        frame = pd.read_csv(groups_csv, dtype=str, keep_default_na=False)
        if not {"record", "group_id"}.issubset(frame.columns) or frame.record.duplicated().any():
            raise ValueError("Group CSV needs unique record,group_id columns.")
        mapping = dict(zip(frame.record, frame.group_id))
        if any(not mapping.get(r, "").strip() for r in records):
            raise ValueError("Every record needs a nonempty, verified group_id.")
        mapping = {r: mapping[r] for r in records}
        level = "user_supplied_subject_groups"
    else:
        mapping = {r: ("c05_c06" if r in ("c05", "c06") else r) for r in records}
        level = "record_only_not_subject_verified"
    if {"c05", "c06"}.issubset(mapping) and mapping["c05"] != mapping["c06"]:
        raise ValueError("Known duplicates c05/c06 must belong to one group.")
    if len(set(mapping.values())) < 6:
        raise ValueError("At least 6 independent groups required for train/validation/test.")
    groups = corpus.index.record.map(mapping).to_numpy()
    if not set(test_exclude_records) <= set(records):
        raise ValueError('Test exclusions must be known record IDs.')
    excluded_groups = {mapping[r] for r in test_exclude_records}
    # Balance is a split-design check, never chosen from model/test performance.
    # Merely containing both labels can leave training with a single apnea minute.
    best = None
    prevalence = float(corpus.labels.mean())
    for attempt in range(100):
        actual_seed = seed + attempt
        trainval, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=actual_seed).split(groups, groups=groups))
        if set(groups[test]) & excluded_groups:
            continue
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=actual_seed).split(trainval, groups=groups[trainval]))
        selections = {"train": trainval[tr], "validation": trainval[va], "test": test}
        if all(len(np.unique(corpus.labels[idx])) == 2 for idx in selections.values()):
            imbalance = sum(abs(float(corpus.labels[idx].mean())-prevalence) for idx in selections.values())
            if best is None or imbalance < best[0]:
                best = (imbalance, actual_seed, selections)
    if best is None:
        raise ValueError("Cannot create a group-disjoint split with both classes in each partition.")
    imbalance, actual_seed, selections = best
    result = {"schema": 1, "dataset_fingerprint": corpus.fingerprint, "grouping": level,
              "seed": actual_seed, "requested_seed": seed, "balance_score": imbalance,
              "split_rule": "minimize label-prevalence deviation over 100 group splits; no model scores used",
              "record_groups": mapping,
              "test_excluded_groups": sorted(excluded_groups),
              "records": {key: sorted(corpus.index.iloc[idx].record.unique().tolist()) for key, idx in selections.items()}}
    validate_split(corpus, result)
    write_json(path, result)
    return result


def validate_split(corpus, split):
    if split["dataset_fingerprint"] != corpus.fingerprint:
        raise ValueError("Split belongs to a different dataset.")
    mapping = split["record_groups"]
    records = set(corpus.index.record)
    assigned, groups_used, indices = set(), set(), {}
    if set(mapping) != records:
        raise ValueError("Group mapping does not cover exactly this dataset.")
    if {"c05", "c06"}.issubset(mapping) and mapping["c05"] != mapping["c06"]:
        raise ValueError("c05/c06 are duplicate recordings.")
    for partition in ("train", "validation", "test"):
        names = split["records"][partition]
        chosen = set(names)
        if not chosen or len(names) != len(chosen) or not chosen <= records or chosen & assigned:
            raise ValueError("Empty, unknown, duplicate or overlapping records in split.")
        group_set = {mapping[r] for r in chosen}
        if partition == 'test' and group_set & set(split.get('test_excluded_groups', [])):
            raise ValueError('Previously inspected groups cannot enter the new held-out test.')
        if group_set & groups_used:
            raise ValueError("Group leakage between partitions.")
        assigned |= chosen; groups_used |= group_set
        indices[partition] = np.flatnonzero(corpus.index.record.isin(chosen).to_numpy())
        if len(np.unique(corpus.labels[indices[partition]])) != 2:
            raise ValueError(f"Both classes required in {partition}.")
    if assigned != records:
        raise ValueError("Some records are absent from the split.")
    return indices


def load_split(corpus, path):
    value = read_json(path)
    return value, validate_split(corpus, value)

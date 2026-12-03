"""Reevaluate official-test images after excluding known patient/lesion links to development."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lesion_crc.crc import experiment
from lesion_crc.utils.paths import RESULTS_ROOT, PREDICTION_ROOT


def choose_panel(source):
    records = []
    for collection, split in [(63, "official train"), (62, "official validation"), (64, "official test")]:
        data = pd.read_csv(source / f"archive_collection_{collection}.csv",
                           dtype=str, usecols=["isic_id", "patient_id", "lesion_id"])
        data["collection"] = split
        records.append(data)
    data = pd.concat(records, ignore_index=True)
    assert data.isic_id.is_unique
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    # Both namespaces matter: two patient entries linked by a common lesion are kept together.
    for row in data.itertuples(index=False):
        for label in ["patient_id", "lesion_id"]:
            value = getattr(row, label)
            if pd.notna(value):
                parent[root(row.isic_id)] = root(label + "=" + value)
    data["entity"] = [root(key) for key in data.isic_id]
    known_development = set(data.loc[data.collection != "official test", "entity"])
    test = data.loc[data.collection == "official test"].sort_values("isic_id").copy()
    test["reason"] = "eligible"
    test.loc[test.patient_id.isna(), "reason"] = "unknown patient"
    test.loc[test.entity.isin(known_development), "reason"] = "known train/validation entity"
    eligible = test.loc[test.reason == "eligible"]
    permutation = np.random.default_rng(1503).permutation(eligible.index)
    chosen = eligible.loc[permutation].drop_duplicates("entity").index
    test.loc[eligible.index.difference(chosen), "reason"] = "another image from same entity"
    selected = test.loc[chosen]
    assert selected.patient_id.notna().all() and selected.entity.is_unique
    assert not set(selected.entity).intersection(known_development)
    return test


def run():
    source = RESULTS_ROOT / "isic"
    folder = RESULTS_ROOT / "isic_patient_holdout"
    folder.mkdir(exist_ok=True)
    roster = choose_panel(source).rename(columns={"isic_id":"id"})
    experiment.atomic_csv(roster, folder / "screening.csv")
    cases = pd.read_csv(source / "cases.csv").merge(
        roster.loc[roster.reason == "eligible", ["id","patient_id","lesion_id","entity"]],
        on="id", validate="one_to_one")
    experiment.atomic_csv(cases, folder / "cases.csv")
    (folder/"cache_paths.json").write_text(json.dumps(
        {"map_dir":str((PREDICTION_ROOT / "isic" / "maps").resolve())}, indent=2), encoding="utf-8")
    experiment.run(folder, repeats=1000)
    roles = pd.read_csv(folder / "roles.csv")
    assert roles.entity.is_unique and roles.patient_id.is_unique
    print(roster.reason.value_counts().to_string(), flush=True)
    print(roles.role.value_counts().to_string(), flush=True)
    print(pd.read_csv(folder/"summary.csv").query("grouping=='overall'")[
        ["method","n","miss_pct","extra_background_pct"]].to_string(index=False))


if __name__ == "__main__":
    run()

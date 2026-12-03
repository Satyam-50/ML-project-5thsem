"""Generate BraTS analysis and Pancreas provenance notebooks."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

cell_counter = 0


def markdown(text):
    global cell_counter
    cell_id = f"cell-{cell_counter:02d}"
    cell_counter += 1
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code(text):
    global cell_counter
    cell_id = f"cell-{cell_counter:02d}"
    cell_counter += 1
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def write_notebook(name, cells):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target_dir = ROOT / "notebooks" / name.lower().replace("_crc_experiment.ipynb", "")
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / name).write_text(json.dumps(notebook, indent=2), encoding="utf-8")


brats_cells = [
    markdown("""
# BraTS 2020 Volumetric CRC Audit

Post-hoc evaluation with frozen MONAI SegResNet scores. The bundle targets BraTS 2018; this notebook uses only labelled cases without a BraTS 2018 subject mapping. The exact model training fold is unavailable, so the exclusion is deliberately conservative.

Whole Tumour (WT) and Tumour Core (TC) scores are max-channel unions consistent with the bundle's thresholded label mapping. The dataset contains 83 eligible labelled cases if all inference caches have completed. Repeated resplits are descriptive; they are not independent confidence intervals.
"""),
    code("""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").is_file():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from lesion_crc.evaluation import brats_shift
from lesion_crc.crc import volumetric
WT_DIR = ROOT / "results" / "brats_unseen"
TC_DIR = ROOT / "results" / "brats_tc"
audit = json.loads((WT_DIR / "inference_audit.json").read_text(encoding="utf-8"))
cases = pd.read_csv(WT_DIR / "cases.csv", dtype={"id": str})
assert audit["processed"] == audit["strictly_post2018_unseen"], audit
assert not cases["in_brats2018"].astype(bool).any()
assert len(cases) == audit["processed"]
assert (WT_DIR / "histograms.npz").is_file()
assert (TC_DIR / "histograms.npz").is_file()
print(json.dumps(audit, indent=2))
print("Eligible BraTS cases:", len(cases))
"""),
    markdown("""
## 1. Global and prediction-time size-stratified CRC

Per-case risk is missed lesion voxel fraction. Prediction-time size groups use tertiles of the baseline predicted foreground fraction. Ground-truth size strata, where shown, are post-hoc audits only.
"""),
    code("""
wt_summary, wt_resplits = volumetric.run_volumetric(
    WT_DIR, default_edges="tertiles", repeats=1000, eval_split_seed=1503
)
tc_summary, tc_resplits = volumetric.run_volumetric(
    TC_DIR, default_edges="tertiles", repeats=1000, eval_split_seed=1503
)
display(wt_summary.round(4))
display(tc_summary.round(4))
display(wt_resplits[wt_resplits["alpha"] == 0.05].round(4))
display(tc_resplits[tc_resplits["alpha"] == 0.05].round(4))
"""),
    markdown("""
## 2. Finite-sample correction and diagnostic metrics

The corrected calibration threshold can be vacuous in small strata: for alpha = 0.05, fewer than 19 calibration cases force the full-mask fallback. The following tables keep missed-risk bootstrap intervals distinct from the CRC expected-risk guarantee.
"""),
    code("""
for label, folder in [("WT", WT_DIR), ("TC", TC_DIR)]:
    print(label, "official holdout metrics")
    summary = pd.read_csv(folder / "summary.csv")
    display(summary[summary["grouping"].isin(["overall", "proxy"])][[
        "method", "grouping", "group", "n", "miss_pct", "miss_ci_low",
        "miss_ci_high", "fnr", "dice", "iou", "precision", "recall",
        "extra_background_pct",
    ]].round(4))
    print(label, "threshold audit")
    display(pd.read_csv(folder / "thresholds.csv"))
"""),
    markdown("""
## 3. Source-site shift audit

Site labels are taken from `name_mapping.csv`. Only scenarios with adequate source and target sample counts are run. Even where site labels exist, CRC guarantees require the appropriate exchangeability or density-ratio assumptions; the weighted experiment uses estimated ratios and is descriptive.
"""),
    code("""
for label, folder in [("WT", WT_DIR), ("TC", TC_DIR)]:
    shift = brats_shift.run_brats_site_shift(folder, repeats=200)
    print(label, "site-shift audit")
    display(shift.round(4))
    if shift.empty:
        print("No site-shift scenario met the minimum cohort-size requirement.")
"""),
    markdown("""
## 4. Qualitative case

This plot displays the saved Flair mid-tumour slice, reference WT mask, and the threshold-0.5 prediction. It is an illustration, not an additional evaluation sample.
"""),
    code("""
record = cases.iloc[0]
slice_path = WT_DIR / "slices" / f"{record['id']}.npz"
with np.load(slice_path, allow_pickle=False) as example:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(example["flair"], cmap="gray")
    axes[0].set_title("Flair")
    axes[1].imshow(example["mask"], cmap="gray")
    axes[1].set_title("Reference WT")
    axes[2].imshow(example["prediction"], cmap="gray")
    axes[2].set_title("Predicted WT at 0.5")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(str(record["id"]))
    plt.tight_layout()
    plt.show()
"""),
]

pancreas_cells = [
    markdown("""
# MSD Task07 Pancreas: Evaluation Eligibility Audit

This notebook intentionally does not calculate CRC metrics. The available MONAI DiNTS checkpoint targets Task07_Pancreas, while its exact training case IDs are unavailable. The labelled Task07 training cases therefore cannot be assumed independent of the checkpoint. No leakage-free labelled evaluation cohort or compatible alternative model was verified.
"""),
    code("""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").is_file():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from lesion_crc.utils.paths import DATA_ROOT

config_path = ROOT / "configs" / "model_bundles" / "pancreas" / "inference.yaml"
weight_path = DATA_ROOT / "models" / "pancreas" / "model.pt"
archive = DATA_ROOT / "Task07_Pancreas.tar"
result_dir = ROOT / "results" / "pancreas"
status = {
    "model_config_exists": config_path.is_file(),
    "model_weights_exist": weight_path.is_file(),
    "local_archive_exists": archive.is_file(),
    "labeled_inference_results_exist": (result_dir / "histograms.npz").is_file(),
    "evaluation_status": "blocked",
    "reason": "Checkpoint targets Task07_Pancreas; exact training IDs and an independent labelled test cohort are unavailable.",
}
print(json.dumps(status, indent=2))
if config_path.exists():
    print("\\nModel bundle configuration:")
    print(config_path.read_text(encoding="utf-8"))
"""),
    markdown("""
## Reporting restriction

Do not treat inference on Task07 training labels as independent test performance. A valid future analysis requires a documented model training roster and a disjoint labelled evaluation cohort, or a separately verified compatible checkpoint and dataset. This audit-only notebook does not satisfy the requested third-dataset experiment.
"""),
    code("""
assert status["evaluation_status"] == "blocked"
assert not status["labeled_inference_results_exist"], (
    "Review provenance before claiming an independent pancreas evaluation."
)
display(pd.DataFrame([status]))
"""),
]

write_notebook("BraTS_CRC_Experiment.ipynb", brats_cells)
write_notebook("Pancreas_CRC_Experiment.ipynb", pancreas_cells)
print("Wrote dataset notebooks under notebooks/")

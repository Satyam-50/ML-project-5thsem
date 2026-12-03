"""Build a reproducible PH2 inference and conformal-risk notebook."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks" / "ph2"
NOTEBOOKS.mkdir(parents=True, exist_ok=True)
cells = []


def markdown(text: str) -> None:
    cells.append(
        {
            "cell_type": "markdown",
            "id": f"ph2-cell-{len(cells):02d}",
            "metadata": {},
            "source": [line + "\n" for line in text.strip().splitlines()],
        }
    )


def code(text: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "id": f"ph2-cell-{len(cells):02d}",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in text.strip().splitlines()],
        }
    )


markdown(
    r"""
# External Conformal Risk Control on PH² Dermoscopic Lesions

This notebook evaluates a frozen SegFormer-B2 lesion segmenter on the 200-image PH² database. PH² was acquired by the Dermatology Service at Hospital Pedro Hispano (Matosinhos, Portugal), with expert manual segmentation. The checkpoint card reports training on the 2,594-image ISIC 2018 Task 1 training cohort; no weights are updated or calibrated using PH². The audit compares exact decoded pixels and 64-bit perceptual hashes against the model-training and ISIC evaluation images; any near-match candidate must be reviewed before claiming cohort independence.

The notebook verifies the image/mask cohort and independence audit, reuses checkpointed probability maps on D:, runs the six prespecified segmentation baselines, evaluates overall and size-wise CRC, repeats 1,000 seeded calibration/test resplits, and creates tables, plots, and qualitative overlays. The resplit quantiles are descriptive because the splits overlap; finite-sample CRC guarantees require the stated exchangeability and bounded monotone-risk assumptions.

Dataset terms: research and educational use only; redistribution and commercial use are not allowed. Cite Mendonça et al., IEEE EMBC 2013, DOI [10.1109/EMBC.2013.6610779](https://doi.org/10.1109/EMBC.2013.6610779).
"""
)

code(
    r"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").is_file():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from lesion_crc.data import audit_ph2_independence
from lesion_crc.crc import experiment as crc
from lesion_crc.crc import extended
from lesion_crc.inference import ph2 as ph2_inference
from lesion_crc.utils.paths import DATA_ROOT
from lesion_crc.visualization.segmentation import mask_overlay

PH2_DIR = ROOT / "results" / "ph2"
FIG_DIR = PH2_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
inference_audit = ph2_inference.run(threads=4)
independence_path = PH2_DIR / "independence_audit.json"
training_archive = DATA_ROOT / "isic_training_audit" / "ISIC2018_Task1-2_Training_Input.zip"
if not independence_path.is_file():
    audit_ph2_independence.run(training_archive)
"""
)

markdown("## 1. Dataset, model, and duplicate audit")

code(
    r"""
inference_audit = json.loads((PH2_DIR / "inference_audit.json").read_text(encoding="utf-8"))
independence = json.loads((PH2_DIR / "independence_audit.json").read_text(encoding="utf-8"))
cases = pd.read_csv(PH2_DIR / "cases.csv", dtype={"id": str})
print(json.dumps(inference_audit, indent=2))
print(json.dumps(independence, indent=2))
assert len(cases) == 200 and cases["id"].is_unique
assert independence["training_image_count"] == 2594
assert independence["ph2_exact_decoded_duplicates_in_training"] == 0
assert independence["ph2_exact_decoded_duplicates_in_isic_evaluation"] == 0
assert independence["ph2_with_training_phash_hamming_le_4"] == 0
assert independence["ph2_with_isic_evaluation_phash_hamming_le_4"] == 0
display(pd.DataFrame([{
    "PH2_cases": len(cases),
    "ISIC_training_images": independence["training_image_count"],
    "exact_train_duplicates": independence["ph2_exact_decoded_duplicates_in_training"],
    "train_pHash_le_4_cases": independence["ph2_with_training_phash_hamming_le_4"],
    "exact_ISIC_eval_duplicates": independence["ph2_exact_decoded_duplicates_in_isic_evaluation"],
    "evaluation_pHash_le_4_cases": independence["ph2_with_isic_evaluation_phash_hamming_le_4"],
    "evaluation_device": inference_audit["device"],
}]))
"""
)

markdown(
    r"""
## 2. Frozen-model inference and risk-function checks

`ph2_inference.run()` validates the checkpoint and source files, then reuses valid per-image caches. An uncached case is inferred once and atomically saved to the D: prediction directory. The loss is missed lesion area, \(L_i(t)=1-|C_i(t)\cap Y_i|/|Y_i|\), on the common 512×512 grid.
"""
)

code(
    r"""
pos, neg, sample_x, sample_y, features = crc.prepare(PH2_DIR, cases)
loss = 1.0 - pos / pos[:, :1]
assert np.all((loss >= 0.0) & (loss <= 1.0))
assert np.allclose(loss[:, 0], 0.0)
assert np.all(np.diff(loss, axis=1) >= -1e-12)
print(f"Verified bounded, monotone missed-area loss for {len(cases)} eligible cases.")
"""
)

markdown("## 3. Fixed holdout: six methods and 5% risk target")

code(
    r"""
protocol = json.loads((PH2_DIR / "protocol.json").read_text(encoding="utf-8"))
required_outputs = [
    "roles.csv", "summary.csv", "thresholds.csv", "resplits.csv", "resplit_summary.csv"
]
holdout_ready = (
    all((PH2_DIR / name).is_file() for name in required_outputs)
    and protocol.get("seed") == 1503
    and protocol.get("target") == 0.05
    and protocol.get("tuning") == 30
    and protocol.get("calibration") == 120
    and protocol.get("test") == 50
    and protocol.get("repeats") == 1000
    and protocol.get("edges") == [0.1, 0.3]
)
if holdout_ready:
    resplit_check = pd.read_csv(PH2_DIR / "resplits.csv")
    holdout_ready = (
        len(resplit_check) == 1000 * 3 * len(crc.METHODS)
        and resplit_check["split"].nunique() == 1000
        and set(resplit_check["method"]) == set(crc.METHODS)
    )
if not holdout_ready:
    print("Completed PH² CRC outputs are missing or stale; running the fixed holdout experiment.")
    holdout_summary = crc.run(PH2_DIR, repeats=1000)
else:
    print("Reusing verified PH² fixed-holdout and 1,000-resplit outputs; no experiment rerun.")
roles = pd.read_csv(PH2_DIR / "roles.csv", dtype={"id": str})
summary = pd.read_csv(PH2_DIR / "summary.csv")
thresholds = pd.read_csv(PH2_DIR / "thresholds.csv")
print(json.dumps(protocol, indent=2))
display(summary.query("grouping == 'overall'").round(3))
display(summary.query("grouping == 'proxy'")[[
    "method", "group", "n", "miss_pct", "extra_background_pct", "area_ratio",
    "dice", "iou", "precision", "recall", "miss_ci_low", "miss_ci_high"
]].round(3))
display(thresholds.round(4))
"""
)

markdown("## 4. One thousand random calibration/test resplits")

code(
    r"""
resplit_summary = pd.read_csv(PH2_DIR / "resplit_summary.csv")
resplit_rows = pd.read_csv(PH2_DIR / "resplits.csv")
print("Calibration-only resplits (the 120-case calibration partition):")
display(resplit_summary.query("alpha == 0.05").round(3))

pooled_summary_path = PH2_DIR / "pooled_resplit_summary.csv"
pooled_rows_path = PH2_DIR / "pooled_resplits.csv"
pooled_ready = pooled_summary_path.is_file() and pooled_rows_path.is_file()
if pooled_ready:
    pooled_check = pd.read_csv(pooled_rows_path)
    pooled_ready = (
        len(pooled_check) == 1000 * len(extended.ALPHAS_CURVE) * len(crc.METHODS)
        and pooled_check["split"].nunique() == 1000
        and set(pooled_check["method"]) == set(crc.METHODS)
    )
if pooled_ready:
    print("Reusing verified pooled 1,000-resplit outputs; no experiment rerun.")
    pooled_summary = pd.read_csv(pooled_summary_path)
else:
    print("Pooled resplit outputs are missing or stale; running the 1,000-split experiment.")
    pooled_summary = extended.run_pooled_resplits(PH2_DIR, repeats=1000)
target = pooled_summary[pooled_summary["alpha"] == 0.05].copy()
print("Pooled 70/30 resplits across the 170 non-tuning cases:")
display(target[[
    "method", "mean_miss_pct", "miss_p05", "miss_p95",
    "small_proxy_miss_pct", "medium_proxy_miss_pct", "large_proxy_miss_pct",
    "mean_bg_pct", "mean_area_ratio", "mean_dice", "mean_iou",
    "mean_precision", "mean_recall", "mean_fnr"
]].round(3))

order = ["Fixed 0.5", "Global CRC", "Size-wise CRC", "Temperature",
         "Learn-then-Test", "Per-image Platt"]
plot_data = target.set_index("method").reindex(order)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
x = np.arange(3)
width = 0.12
for i, method in enumerate(order):
    row = plot_data.loc[method]
    axes[0].bar(
        x + (i - 2.5) * width,
        [row["small_proxy_miss_pct"], row["medium_proxy_miss_pct"], row["large_proxy_miss_pct"]],
        width, label=method,
    )
axes[0].axhline(5, color="crimson", linestyle="--", linewidth=1.2, label="Target alpha = 5%")
for axis in axes:
    axis.set_xticks(x, ["Small (<10%)", "Medium (10–30%)", "Large (>30%)"])
axes[0].legend(fontsize=7)
axes[0].set_ylabel("Missed lesion area (%)")
axes[0].set_title("Empirical risk by prediction-time size group")
axes[1].bar(order, plot_data["mean_bg_pct"], color="#146C72")
axes[1].tick_params(axis="x", rotation=30)
axes[1].set_ylabel("Extra background area (%)")
axes[1].set_title("Overall background cost")
fig.tight_layout()
fig.savefig(FIG_DIR / "ph2_resplit_size_comparison.png", dpi=180, bbox_inches="tight")
plt.show()
"""
)

markdown("## 5. Pixel calibration diagnostics")

code(
    r"""
test_ids = roles.loc[roles["role"] == "final test", "id"].tolist()
ece_path = PH2_DIR / "calibration_ece.csv"
reliability_path = PH2_DIR / "reliability_bins.csv"
ece_ready = ece_path.is_file() and reliability_path.is_file()
if ece_ready:
    ece_summary = pd.read_csv(ece_path)
    reliability = pd.read_csv(reliability_path)
    ece_ready = (
        set(ece_summary["variant"]) == {"Raw", "Temperature-scaled"}
        and len(reliability) == 30
        and set(reliability["variant"]) == {"Raw", "Temperature-scaled"}
    )
if ece_ready:
    print("Reusing verified held-out PH² calibration diagnostics.")
else:
    ece_summary, reliability = extended.compute_ece_nll(
        PH2_DIR, test_ids, temperature=protocol["temperature"]
    )
    reliability.to_csv(reliability_path, index=False)
    ece_summary.to_csv(ece_path, index=False)
display(ece_summary.round(5))

fig, ax = plt.subplots(figsize=(6, 5))
for variant, color in [("Raw", "#A23E48"), ("Temperature-scaled", "#146C72")]:
    subset = reliability[(reliability["variant"] == variant) & (reliability["count"] > 0)]
    ax.plot(subset["mean_conf"], subset["emp_freq"], marker="o", label=variant, color=color)
ax.plot([0, 1], [0, 1], "k--", label="Ideal calibration")
ax.set(xlabel="Mean predicted probability", ylabel="Observed lesion frequency",
       title="PH² pixel reliability (held-out cases)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "ph2_reliability.png", dpi=180, bbox_inches="tight")
plt.show()
"""
)

markdown("## 6. Qualitative segmentation inspection")

code(
    r"""
proxy_group = np.digitize(features[:, 0], crc.EDGES)
test_indices = np.flatnonzero(roles["role"].to_numpy() == "final test")
global_cut = int(
    np.abs(crc.GRID - thresholds.loc[thresholds["group"] == "all", "threshold"].iloc[0]).argmin()
)
size_thresholds = {
    name: int(np.abs(crc.GRID - row.threshold).argmin())
    for row in thresholds.itertuples(index=False)
    if row.group in set(crc.GROUPS)
    for name in [row.group]
}
representatives = []
for group in range(len(crc.GROUPS)):
    candidates = [i for i in test_indices if proxy_group[i] == group]
    if candidates:
        representatives.append(candidates[0])

fig, axes = plt.subplots(len(representatives), 5, figsize=(15, 4 * len(representatives)))
if len(representatives) == 1:
    axes = np.expand_dims(axes, axis=0)
for row_idx, case_index in enumerate(representatives):
    record = roles.iloc[case_index]
    image = cv2.cvtColor(cv2.imread(record["image"]), cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
    probability, truth = crc.maps_for(PH2_DIR, record["id"])
    group_name = str(record["proxy_group"])
    axes[row_idx, 0].imshow(image)
    axes[row_idx, 0].set_title(f"{record['id']} ({group_name})")
    axes[row_idx, 1].imshow(truth, cmap="gray")
    axes[row_idx, 1].set_title("Expert mask")
    for column, (title, cut) in enumerate([
        ("Fixed 0.5", 100), ("Global CRC", global_cut),
        ("Size-wise CRC", size_thresholds[group_name]),
    ], start=2):
        prediction = probability >= crc.GRID[cut]
        axes[row_idx, column].imshow(mask_overlay(truth, prediction))
        axes[row_idx, column].set_title(f"{title} (t={crc.GRID[cut]:.3f})")
    for axis in axes[row_idx]:
        axis.axis("off")
fig.suptitle("Green: true positive | Red: missed lesion | Amber: extra background")
fig.tight_layout()
fig.savefig(FIG_DIR / "ph2_qualitative_overlays.png", dpi=180, bbox_inches="tight")
plt.show()
"""
)

markdown(
    r"""
## Interpretation limits

PH² is a 200-case, single-institution external cohort. The fixed holdout is small, and a prediction-time subgroup may have too few calibration cases for a useful size-wise threshold; the finite-sample full-mask fallback is reported rather than bypassed. Pixel ECE/NLL are calibration diagnostics, not lesion-area guarantees. The split-to-split 5th–95th percentiles are descriptive because repeated splits overlap. No clinical deployment claim follows from these experiments.
"""
)

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python (lesion CRC)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
target_path = NOTEBOOKS / "PH2_CRC_Experiment.ipynb"
target_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote {target_path} with {len(cells)} cells.")

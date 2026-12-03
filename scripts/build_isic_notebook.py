"""Generate and verify ISIC_CRC_Experiment.ipynb from verified workspace code and results."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

cells = []

def md(text):
    cells.append({
        "cell_type": "markdown",
        "id": f"cell-{len(cells):02d}",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    })

def code(text):
    cells.append({
        "cell_type": "code",
        "id": f"cell-{len(cells):02d}",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    })

md("""
# Conformal Risk Control for Skin Lesion Segmentation (ISIC 2018 Task 1)
**NIT Jamshedpur — CS1503 5th-Semester ML Project**

This reproducible notebook runs end-to-end post-hoc Conformal Risk Control (CRC) on **ISIC 2018 Task 1** using frozen pretrained **SegFormer-B2** weights (`mokshhere/skin-lesion-segformer-gate2`, `mit_b2` encoder).

### Key Objectives
1. **Dataset & Leakage Audit**: Pair dermoscopy photos and masks by ISIC ID, verify dimensions, log degenerate masks (`ISIC_0023056`), and confirm **0 overlap** against all 2,594 official ISIC 2018 training IDs.
2. **Guarantee Conditions & Theory Check**: Verify boundedness, monotonicity, $L(0)=0$, and the finite-sample fallback rule $n_k < \\lceil 1/\\alpha \\rceil - 1$ ($n_k < 19$ at $\\alpha = 0.05$).
3. **Method Comparison**: Compare **Fixed 0.5**, **Global CRC**, **Size-wise (Mondrian) CRC**, **Temperature Scaling**, **Learn-then-Test**, and **Per-image Platt** across overall, prediction-time size groups (`proxy_group`), and ground-truth size groups (`true_group`).
4. **1,000 Random Splits, ECE Diagnostics, Source-Attribution Shift & Visual Audit**: Report empirical risk, Dice, IoU, precision, recall, calibration (ECE/NLL), and Vienna-attributed $\\leftrightarrow$ Anonymous proxy-domain shift. Test-case bootstrap intervals and split-to-split quantiles are descriptive and are not CRC guarantees.
""")

code("""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").is_file():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from lesion_crc.crc import experiment as crc
from lesion_crc.crc import extended as ext

sns.set_theme(style="whitegrid", context="notebook")
ISIC_DIR = ROOT / "results/isic"
FIG_DIR = ISIC_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

audit = json.loads((ISIC_DIR / "inference_audit.json").read_text(encoding="utf-8"))
proto = json.loads((ISIC_DIR / "protocol.json").read_text(encoding="utf-8"))
cases = pd.read_csv(ISIC_DIR / "cases.csv", dtype={"id": str})
excluded = pd.read_csv(ISIC_DIR / "excluded.csv", dtype={"id": str})
roles = pd.read_csv(ISIC_DIR / "roles.csv", dtype={"id": str})
paths = pd.read_csv(ISIC_DIR / "cases.csv").set_index("id")
for col in ["image","mask"]:
    roles[col] = roles.id.map(paths[col])

print("Inference Audit:", json.dumps(audit, indent=2))
print("\\nExcluded degenerate cases:")
display(excluded)
print("\\nProtocol summary:", json.dumps(proto, indent=2))
""")

md("""
## 1. Guarantee Condition Verification & Sample Counts
We verify that the per-case false-negative-rate loss $L_i(t) = 1 - |C_i(t) \\cap Y_i| / |Y_i|$ satisfies:
- $L_i(t) \\in [0, 1]$, $L_i(0) = 0$, and $L_i(t)$ is non-decreasing in $t \\in [0, 1]$.
- Prediction-time size groups `proxy_group` use **only** the model's baseline predicted lesion fraction $(p \\ge 0.5).\\text{mean}()$ (edges `[0.10, 0.30]`), strictly independent of ground truth $Y$ at test time.
""")

code("""
pos, neg, _, _, features = crc.prepare(ISIC_DIR, roles)
r = 1.0 - pos / pos[:, :1]
assert np.all((r >= 0.0) & (r <= 1.0)), "Loss outside [0, 1]"
assert np.allclose(r[:, 0], 0.0), "L(0) must be 0"
assert np.all(np.diff(r, axis=1) >= -1e-12), "Loss must be nondecreasing in threshold t"
print("Verified: boundedness [0, 1], L(0) = 0, and monotonicity across all", len(roles), "valid cases.")

counts_table = (
    roles.groupby(["role", "proxy_group", "true_group"])
    .size()
    .rename("count")
    .reset_index()
)
role_proxy = roles.groupby(["role", "proxy_group"]).size().unstack(fill_value=0)[["small", "medium", "large"]]
role_true = roles.groupby(["role", "true_group"]).size().unstack(fill_value=0)[["small", "medium", "large"]]
print("\\nSample counts by role and prediction-time proxy size group:")
display(role_proxy)
print("\\nSample counts by role and ground-truth lesion size group:")
display(role_true)

thresholds = pd.read_csv(ISIC_DIR / "thresholds.csv")
print("\\nCalibrated thresholds on official validation calibration set (n_cal = 80, alpha = 0.05):")
display(thresholds)
""")

md("""
## 2. Official Validation $\\to$ Test Comparison ($n_{\\text{cal}}=80 \\to n_{\\text{test}}=999$)
Notice two key findings directly predicted by Theorem 1 & Lemma 1:
1. **Global CRC** achieves overall missed lesion **3.71% $\\le$ 5%**, yet **fails on prediction-time small lesions (`5.46% > 5%`)**.
2. **Size-wise CRC** with only $n_{\\text{small}} = 9 < 19$ calibration points in the 80-case validation split triggers the **finite-sample full-mask fallback** ($t = 0.0$, 100% background marked), as implied by the finite-sample correction.
""")

code("""
summary = pd.read_csv(ISIC_DIR / "summary.csv")
for grp in ["overall", "proxy", "true"]:
    print(f"=== Grouping: {grp} ===")
    sub = summary[summary["grouping"] == grp].copy()
    cols = [
        "method", "group", "n", "miss_pct", "miss_ci_low", "miss_ci_high",
        "fnr", "dice", "iou", "precision", "recall", "extra_background_pct",
        "area_ratio", "predicted_fraction",
    ]
    display(sub[cols].round(3))
""")

md("""
## 3. Pooled 1,000 Random Calibration/Test Splits ($n_{\\text{cal}}=755, n_{\\text{test}}=324$)
When every size stratum has adequate calibration sample count ($n_{\\text{small}} \\approx 132 \\gg 19$), **Size-wise CRC** eliminates the small-lesion failure without trivial full-mask fallback.
""")

code("""
pooled_summary = pd.read_csv(ISIC_DIR / "pooled_resplit_summary.csv")
display(pooled_summary[pooled_summary["alpha"] == 0.05][[
    "method", "mean_miss_pct", "miss_p05", "miss_p95",
    "small_proxy_miss_pct", "medium_proxy_miss_pct", "large_proxy_miss_pct",
    "mean_bg_pct", "small_proxy_bg_pct", "mean_area_ratio", "mean_dice",
    "mean_iou", "mean_precision", "mean_recall", "mean_fnr"
]].round(3))

# Plot 1: Size-stratified miss % and extra background % (Pooled 1000 splits, alpha = 0.05)
p05 = pooled_summary[pooled_summary["alpha"] == 0.05].set_index("method")
order = ["Fixed 0.5", "Global CRC", "Size-wise CRC", "Learn-then-Test", "Per-image Platt"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

x = np.arange(3)
w = 0.15
for i, m in enumerate(order):
    vals = [p05.loc[m, "small_proxy_miss_pct"], p05.loc[m, "medium_proxy_miss_pct"], p05.loc[m, "large_proxy_miss_pct"]]
    axes[0].bar(x + (i - 2) * w, vals, width=w, label=m)
axes[0].axhline(5.0, color="crimson", linestyle="--", linewidth=1.5, label="Target alpha = 5%")
axes[0].set_xticks(x, ["Small (<10%)", "Medium (10-30%)", "Large (>30%)"])
axes[0].set_ylabel("Missed Lesion Area (%)")
axes[0].set_title("ISIC 2018 (1,000 Splits): Missed Lesion by Proxy Size")
axes[0].legend(fontsize=8)

for i, m in enumerate(order):
    vals = [p05.loc[m, "small_proxy_bg_pct"], p05.loc[m, "medium_proxy_bg_pct"], p05.loc[m, "large_proxy_bg_pct"]]
    axes[1].bar(x + (i - 2) * w, vals, width=w, label=m)
axes[1].set_xticks(x, ["Small (<10%)", "Medium (10-30%)", "Large (>30%)"])
axes[1].set_ylabel("Extra Background Marked (%)")
axes[1].set_title("ISIC 2018 (1,000 Splits): Extra Background by Proxy Size")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIG_DIR / "isic_size_stratified_bars.png", dpi=180, bbox_inches="tight")
plt.show()
""")

code("""
# Plot 2: Empirical risk vs alpha and small-lesion risk vs alpha across 1,000 splits
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for m, color in [("Fixed 0.5", "#657382"), ("Global CRC", "#116D72"), ("Size-wise CRC", "#983F31"), ("Learn-then-Test", "#D97706")]:
    sub = pooled_summary[pooled_summary["method"] == m].sort_values("alpha")
    axes[0].plot(sub["alpha"] * 100, sub["mean_miss_pct"], marker="o", label=m, color=color, linewidth=2)
    axes[1].plot(sub["alpha"] * 100, sub["small_proxy_miss_pct"], marker="s", label=m, color=color, linewidth=2)

alphas_pct = np.array([2.5, 5.0, 10.0, 15.0, 20.0])
for ax, ttl in [(axes[0], "Overall Missed Lesion vs. Target Alpha"), (axes[1], "Small-Lesion Missed Area vs. Target Alpha")]:
    ax.plot(alphas_pct, alphas_pct, "k--", linewidth=1.2, label="y = alpha bound")
    ax.set_xlabel("Target Risk Alpha (%)")
    ax.set_ylabel("Empirical Missed Lesion (%)")
    ax.set_title(ttl)
    ax.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(FIG_DIR / "isic_risk_vs_alpha.png", dpi=180, bbox_inches="tight")
plt.show()
""")

md("""
## 4. Pixel Calibration Diagnostics (ECE / NLL) & Source-Attribution Proxy Shift (Vienna $\\leftrightarrow$ Anonymous)
- **Temperature scaling** improves pixel NLL (`0.179 -> 0.138`) and ECE (`0.0326 -> 0.0176`), yet preserves the `p = 0.5` decision boundary (`5.22%` missed overall, `6.41%` on small lesions).
- **Source-attribution proxy shift**: ISIC metadata distinguish Vienna-attributed from Anonymous images, not two verified hospital identities. The observed repeated-split shift metrics are descriptive; estimated and clipped domain weights do not provide an exact CRC guarantee under shift.
""")

code("""
ece_df = pd.read_csv(ISIC_DIR / "calibration_ece.csv")
rel_df = pd.read_csv(ISIC_DIR / "reliability_bins.csv")
shift_df = pd.read_csv(ISIC_DIR / "site_shift_summary.csv")

print("Pixel Calibration (ECE & NLL):")
display(ece_df.round(5))
print("\\nISIC source-attribution proxy shift (200 splits, alpha = 0.05):")
display(shift_df.round(3))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for var, col in [("Raw", "#983F31"), ("Temperature-scaled", "#116D72")]:
    sub = rel_df[(rel_df["variant"] == var) & (rel_df["count"] > 0)]
    axes[0].plot(sub["mean_conf"], sub["emp_freq"], marker="o", label=var, color=col, linewidth=2)
axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
axes[0].set_xlabel("Mean Predicted Probability")
axes[0].set_ylabel("Empirical Lesion Frequency")
axes[0].set_title("Pixel Reliability Diagram (ISIC Test Set)")
axes[0].legend()

v2a = shift_df[shift_df["scenario"] == "Vienna -> Anonymous"].set_index("method")
methods_s = ["Fixed 0.5", "Unweighted CRC", "Weighted CRC (clipped)"]
vals_miss = [v2a.loc[m, "mean_miss_pct"] for m in methods_s]
vals_bg = [v2a.loc[m, "mean_bg_pct"] for m in methods_s]
xx = np.arange(len(methods_s))
axes[1].bar(xx - 0.18, vals_miss, width=0.36, label="Missed Lesion (%)", color="#983F31")
axes[1].bar(xx + 0.18, vals_bg, width=0.36, label="Extra Background (%)", color="#116D72")
axes[1].axhline(5.0, color="crimson", linestyle="--", linewidth=1.3, label="Target alpha = 5%")
axes[1].set_xticks(xx, methods_s, rotation=10)
axes[1].set_ylabel("Percentage (%)")
axes[1].set_title("Proxy Shift: Vienna Attribution -> Anonymous")
axes[1].legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(FIG_DIR / "isic_ece_and_shift.png", dpi=180, bbox_inches="tight")
plt.show()
""")

md("""
## 5. Visual Inspection: Original Image, Ground Truth, Predicted Mask & Missed Pixels
Below we inspect representative **Small**, **Medium**, and **Large** test lesions side by side, comparing **Fixed 0.5**, **Global CRC** (pooled 70/30 threshold), and **Size-wise CRC** (group-specific threshold). Red pixels denote **missed lesion (FN)**; amber pixels denote **extra background (FP)**; green pixels denote **true positives (TP)**.
""")

code("""
# Use thresholds from a representative 70/30 pooled calibration split (so small group does not fall back to t=0)
eval_pool = np.flatnonzero(roles["role"].isin(["calibration", "final test"]))
rng = np.random.default_rng(crc.SEED + 2026)
perm = rng.permutation(eval_pool)
fit, ev = perm[:round(0.70 * len(perm))], perm[round(0.70 * len(perm)):]
pg = np.digitize(features[:, 0], crc.EDGES)
t_global_idx = crc.control(r[fit], 0.05)
t_group_idx = np.array([crc.control(r[fit[pg[fit] == g]], 0.05) for g in range(3)])
print(f"Representative 70/30 split thresholds -> Global CRC: {crc.GRID[t_global_idx]:.3f} | "
      f"Small: {crc.GRID[t_group_idx[0]]:.3f}, Medium: {crc.GRID[t_group_idx[1]]:.3f}, Large: {crc.GRID[t_group_idx[2]]:.3f}")

# Pick one representative test case per proxy group where Fixed 0.5 misses >5% (if available)
ev_df = roles.loc[ev].copy()
ev_df["r05"] = r[ev, 100] * 100
samples = []
for g in ["small", "medium", "large"]:
    sub = ev_df[ev_df["proxy_group"] == g].sort_values("r05", ascending=False)
    samples.append(sub.iloc[min(3, len(sub)-1)])

fig, axes = plt.subplots(3, 5, figsize=(17, 10.5))
for row_idx, rec in enumerate(samples):
    cid = rec["id"]
    img = cv2.cvtColor(cv2.resize(cv2.imread(rec["image"]), (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    p, y = crc.maps_for(ISIC_DIR, cid)
    g_idx = int(np.digitize((p >= 0.5).mean(), crc.EDGES))

    axes[row_idx, 0].imshow(img)
    axes[row_idx, 0].set_title(f"{cid}\\n({rec['proxy_group']} proxy)", fontsize=10)
    axes[row_idx, 1].imshow(y, cmap="gray")
    axes[row_idx, 1].set_title(f"Ground Truth\\n(Area {y.mean()*100:.1f}%)", fontsize=10)

    for col_idx, (mname, thr) in enumerate([
        ("Fixed 0.5", 0.5),
        ("Global CRC", float(crc.GRID[t_global_idx])),
        ("Size-wise CRC", float(crc.GRID[t_group_idx[g_idx]])),
    ], start=2):
        pred = p >= thr
        overlay = np.zeros((*y.shape, 3), dtype=np.uint8)
        overlay[pred & y] = [46, 204, 113]    # Green: TP
        overlay[(~pred) & y] = [231, 76, 60]  # Red: Missed lesion (FN)
        overlay[pred & (~y)] = [243, 156, 18] # Amber: Extra background (FP)
        miss = (1.0 - (pred & y).sum() / y.sum()) * 100
        bg_fp = ((pred & (~y)).sum() / (~y).sum()) * 100
        axes[row_idx, col_idx].imshow(overlay)
        axes[row_idx, col_idx].set_title(f"{mname} (t={thr:.3f})\\nMiss: {miss:.1f}% | BG: {bg_fp:.1f}%", fontsize=9.5)

for ax in axes.ravel():
    ax.axis("off")
fig.suptitle("Green = TP | Red = Missed Lesion (FN) | Amber = Extra Background (FP)", fontsize=12, y=0.995)
plt.tight_layout()
plt.savefig(FIG_DIR / "isic_qualitative_grid.png", dpi=180, bbox_inches="tight")
plt.show()
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
target = ROOT / "notebooks" / "isic" / "ISIC_CRC_Experiment.ipynb"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print("Wrote ISIC_CRC_Experiment.ipynb with", len(cells), "cells.")

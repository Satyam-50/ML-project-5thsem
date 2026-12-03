"""Rebuild the manuscript's empirical tables from row-level resplit outputs.

Checks published aggregate CSVs against independent means before writing TeX.
Invoke from any directory. --check validates all rendered numeric table inputs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = ROOT / "paper" / "tables"
COHORTS = {"isic": "ISIC", "ph2": r"PH\textsuperscript{2}",
           "brats_unseen": "BraTS WT", "brats_tc": "BraTS TC"}
METHODS = ["Fixed 0.5", "Global CRC", "Size-wise CRC", "Temperature",
           "Learn-then-Test", "Per-image Platt"]
GROUPS = ["small", "medium", "large"]
LEVELS = [0.025, 0.05, 0.10]
TEX_EOL = r"\\"


def row(*cells):
    return " & ".join(str(x) for x in cells) + TEX_EOL


def table_content():
    output = {k: [] for k in ["resplit-values", "stratum-cost", "true-size",
                               "alpha-sensitivity", "ece", "holdout", "shift-values", "estimates"]}
    for cohort, label in COHORTS.items():
        d = RESULTS / cohort
        df = pd.read_csv(d / "pooled_resplits.csv")
        counts = df.groupby(["alpha", "method"]).split.nunique()
        if (set(df.alpha) != {*LEVELS, 0.15, 0.20} or set(df.method) != set(METHODS)
                or len(df) != 30000 or df.duplicated(["split", "method", "alpha"]).any()
                or len(counts) != 5 * len(METHODS) or not counts.eq(1000).all()):
            raise ValueError(f"{cohort}: expected six rules and five targets in each of 1000 splits")
        raw = df.groupby(["alpha", "method"]).mean(numeric_only=True)
        published = pd.read_csv(d / "pooled_resplit_summary.csv").set_index(["alpha", "method"])
        for lhs, rhs in [("miss_pct", "mean_miss_pct"), ("extra_background_pct", "mean_bg_pct"),
                         ("area_ratio", "mean_area_ratio")] + [
                (f"{g}_{metric}", f"{g}_{metric}") for g in GROUPS
                for metric in ["proxy_miss_pct", "proxy_bg_pct", "true_miss_pct"]]:
            np.testing.assert_allclose(raw[lhs].reindex(published.index), published[rhs], atol=1e-9)
        if cohort != "isic":
            for k in ["resplit-values", "stratum-cost", "true-size", "alpha-sensitivity"]:
                output[k].append(r"\midrule")
        base = raw.loc[0.05]
        for index, method in enumerate(METHODS):
            m = base.loc[method]
            output["resplit-values"].append(row(label if index == 0 else "", method, f"{m.miss_pct:.3f}",
                f"{m.small_proxy_miss_pct:.3f}", f"{m.extra_background_pct:.3f}"))
        s = base.loc["Size-wise CRC"]
        for i, g in enumerate(GROUPS):
            output["stratum-cost"].append(row(label if i == 0 else "", g.title(),
                f"{s[g+'_n_cal']:.1f}", f"{s[g+'_proxy_miss_pct']:.3f}", f"{s[g+'_proxy_bg_pct']:.3f}"))
        for i, method in enumerate(METHODS[1:3]):
            output["true-size"].append(row(label if i == 0 else "", method,
                *(f"{base.loc[method, g+'_true_miss_pct']:.3f}" for g in GROUPS)))
        for i, alpha in enumerate(LEVELS):
            output["alpha-sensitivity"].append(row(label if i == 0 else "", f"{alpha:.3f}",
                *(f"{raw.loc[(alpha, method), metric]:.3f}" for method in METHODS[1:3]
                  for metric in ["miss_pct", "extra_background_pct"])))
        diag = pd.read_csv(d / "calibration_ece.csv").set_index("variant")
        output["ece"].append(row(label, *(f"{diag.loc[variant, name]:.4f}" for name in ["nll", "ece"]
                                         for variant in ["Raw", "Temperature-scaled"])))
        fixed = pd.read_csv(d / "summary.csv").query("grouping == 'overall'").set_index("method")
        if fixed.n.nunique() != 1:
            raise ValueError(f"{cohort}: fixed-holdout methods use different case counts")
        output["holdout"].append(row(f"{label} ({int(fixed.n.iloc[0])})",
            *(f"{fixed.loc[m, 'miss_pct']:.3f}" for m in [*METHODS[:3], "Learn-then-Test"])))
        if cohort.startswith("brats"):
            reg = "WT" if cohort == "brats_unseen" else "TC"
            protocol = json.loads((d / "protocol.json").read_text())
            def get(name, value):
                output["estimates"].append("\\newcommand{\\" + reg + name + "}{" + value + "}")
            get("Edges", " and ".join(f"{x:.4f}\\%" for x in np.asarray(protocol["edges"]) * 100))
            get("Risk", f"{base.loc['Global CRC', 'miss_pct']:.2f}/{s.miss_pct:.2f}\\%")
            get("Cost", f"{s.extra_background_pct:.2f}\\%")
            get("Ratio", f"{s.area_ratio:.1f}")
    df = pd.read_csv(RESULTS / "hospital_shift" / "hospital_shift_splits.csv")
    if len(df) != 200 * 2 * 5 or df.duplicated(["split", "source_site", "method"]).any():
        raise ValueError("Expected 200 splits per transfer direction and method")
    means = df.groupby(["source_site", "method"]).mean(numeric_only=True)
    published = pd.read_csv(RESULTS / "hospital_shift" / "hospital_shift_summary.csv").set_index(
        ["source_site", "method"])
    for lhs, rhs in [("miss_pct", "mean_miss_pct"), ("extra_background_pct", "mean_extra_background_pct")]:
        np.testing.assert_allclose(means[lhs].reindex(published.index), published[rhs], atol=1e-9)
    for site, a, b in [("Hospital Pedro Hispano", "Pedro Hispano", "Vienna"),
                       ("Medical University of Vienna", "Vienna", "Pedro Hispano")]:
        if a == "Vienna":
            output["shift-values"].append(r"\midrule")
        output["shift-values"].append(r"\multicolumn{3}{l}{" + a + r" $\to$ " + b + "}" + TEX_EOL)
        for method in [*METHODS[:3], "Weighted CRC (estimated)", "Weighted Size-wise CRC (estimated)"]:
            m = means.loc[(site, method)]
            output["shift-values"].append(row(method, f"{m.miss_pct:.3f}", f"{m.extra_background_pct:.3f}"))
    return {k: "\n".join(v) + "\n" for k, v in output.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    TABLES.mkdir(exist_ok=True)
    for name, content in table_content().items():
        path = TABLES / (name + ".tex")
        if args.check:
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Stale table: {path}")
        else:
            path.write_text(content, encoding="utf-8")
    print("Validated all seven empirical tables and accompanying BraTS text estimates.")


if __name__ == "__main__":
    main()

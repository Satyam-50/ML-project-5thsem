"""Compare CRC across PH2 and the explicitly Vienna-attributed ISIC subset."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lesion_crc.crc import experiment as base
from lesion_crc.crc import extended
from lesion_crc.utils.paths import RESULTS_ROOT


SEED = 1577
MIN_SITE_N = 40


def _load_site(folder: Path, cases: pd.DataFrame):
    cases = cases.reset_index(drop=True)
    if cases.id.duplicated().any():
        raise ValueError(f"Duplicate cases in {folder}")
    pos, neg, _, _, features = base.prepare(folder, cases)
    domain_features = extended.extract_domain_features(folder, cases.id.tolist())
    return {
        "folder": folder,
        "cases": cases,
        "pos": pos,
        "neg": neg,
        "features": features,
        "domain_features": domain_features,
        "risk": 1.0 - pos / pos[:, :1],
        "size_group": np.digitize(features[:, 0], base.EDGES),
    }


def load_cohorts(isic_results: Path, ph2_results: Path):
    isic_cases = pd.read_csv(isic_results / "cases.csv", dtype={"id": str})
    isic_cases = isic_cases.loc[isic_cases["split"].str.lower() == "test"].copy()
    metadata = pd.read_csv(isic_results / "archive_collection_64.csv", dtype={"isic_id": str})
    metadata = metadata[["isic_id", "attribution"]].rename(columns={"isic_id": "id"})
    isic_cases = isic_cases.merge(metadata, on="id", how="left", validate="one_to_one")
    if isic_cases["attribution"].isna().any():
        raise ValueError("Missing ISIC test attribution metadata")
    vienna = isic_cases["attribution"].str.contains(
        "Department of Dermatology, Medical University of Vienna",
        case=False,
        regex=False,
        na=False,
    )
    vienna_cases = isic_cases.loc[vienna].drop(columns="attribution").reset_index(drop=True)
    if len(vienna_cases) != 299:
        raise ValueError(f"Expected 299 explicitly Vienna-attributed test cases; got {len(vienna_cases)}")
    ph2_cases = pd.read_csv(ph2_results / "cases.csv", dtype={"id": str})
    if len(ph2_cases) != 200 or ph2_cases["id"].duplicated().any():
        raise ValueError("Expected 200 unique PH2 cases")
    if set(vienna_cases.id) & set(ph2_cases.id):
        raise ValueError("PH2 and ISIC case IDs overlap unexpectedly")
    return _load_site(isic_results, vienna_cases), _load_site(ph2_results, ph2_cases), int((~vienna).sum())


def _domain_classifier(source_features, target_features):
    classifier_x = np.vstack([source_features, target_features])
    classifier_y = np.r_[
        np.zeros(len(source_features), dtype=np.int8),
        np.ones(len(target_features), dtype=np.int8),
    ]
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=500, random_state=SEED),
    )
    classifier.fit(classifier_x, classifier_y)
    auc = roc_auc_score(classifier_y, classifier.predict_proba(classifier_x)[:, 1])
    return classifier, float(auc)


def run(
    isic_results: Path = RESULTS_ROOT / "isic",
    ph2_results: Path = RESULTS_ROOT / "ph2",
    repeats: int = 200,
    alpha: float = 0.05,
    weight_clip: float = 5.0,
    domain_fit_fraction: float = 0.35,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if not 0 < domain_fit_fraction < 1 or weight_clip < 1:
        raise ValueError("Invalid domain-fit fraction or weight clipping bound")
    isic_results, ph2_results = Path(isic_results), Path(ph2_results)
    vienna, pedro, excluded_non_vienna = load_cohorts(isic_results, ph2_results)
    if min(len(vienna["cases"]), len(pedro["cases"])) < MIN_SITE_N:
        raise ValueError("Named source institutions do not both meet minimum cohort size")

    scenarios = [
        ("Hospital Pedro Hispano", pedro, "Medical University of Vienna", vienna),
        ("Medical University of Vienna", vienna, "Hospital Pedro Hispano", pedro),
    ]
    rng = np.random.default_rng(SEED)
    rows = []
    for source_name, source, target_name, target in scenarios:
        if min(len(source["cases"]), len(target["cases"])) < MIN_SITE_N:
            raise ValueError(f"Insufficient source/target cases for {source_name} -> {target_name}")
        source_indices = np.arange(len(source["cases"]))
        target_indices = np.arange(len(target["cases"]))
        for split in range(repeats):
            source_perm = rng.permutation(source_indices)
            target_perm = rng.permutation(target_indices)
            n_source_fit = round(domain_fit_fraction * len(source_perm))
            n_target_fit = round(domain_fit_fraction * len(target_perm))
            source_domain_fit, source_cal = source_perm[:n_source_fit], source_perm[n_source_fit:]
            target_domain_fit, target_test = target_perm[:n_target_fit], target_perm[n_target_fit:]
            if min(len(source_cal), len(target_test), len(source_domain_fit), len(target_domain_fit)) < MIN_SITE_N:
                raise ValueError("Split generated a site group below the predeclared minimum")

            classifier, domain_auc = _domain_classifier(
                source["domain_features"][source_domain_fit],
                target["domain_features"][target_domain_fit],
            )
            target_probability = np.clip(
                classifier.predict_proba(source["domain_features"][source_cal])[:, 1],
                1e-3,
                1.0 - 1e-3,
            )
            prior_odds = len(source_domain_fit) / len(target_domain_fit)
            raw_weights = prior_odds * target_probability / (1.0 - target_probability)
            weights = np.clip(raw_weights, 1.0 / weight_clip, weight_clip)
            ess = float(weights.sum() ** 2 / np.square(weights).sum())
            clipped_fraction = float(
                ((raw_weights < 1.0 / weight_clip) | (raw_weights > weight_clip)).mean()
            )

            source_risk = source["risk"][source_cal]
            source_groups = source["size_group"][source_cal]
            target_groups = target["size_group"][target_test]
            global_threshold = base.control(source_risk, alpha)
            size_thresholds = np.asarray(
                [
                    base.control(source_risk[source_groups == group], alpha)
                    for group in range(len(base.GROUPS))
                ],
                dtype=int,
            )
            weighted_threshold = extended.weighted_control(
                source_risk, weights, weight_clip, alpha
            )
            weighted_size_thresholds = np.asarray(
                [
                    extended.weighted_control(
                        source_risk[source_groups == group],
                        weights[source_groups == group],
                        weight_clip,
                        alpha,
                    )
                    for group in range(len(base.GROUPS))
                ],
                dtype=int,
            )
            thresholds = {
                "Fixed 0.5": np.full(len(target_test), 100, dtype=int),
                "Global CRC": np.full(len(target_test), global_threshold, dtype=int),
                "Size-wise CRC": size_thresholds[target_groups],
                "Weighted CRC (estimated)": np.full(
                    len(target_test), weighted_threshold, dtype=int
                ),
                "Weighted Size-wise CRC (estimated)": weighted_size_thresholds[target_groups],
            }
            for method, cut in thresholds.items():
                metrics = base.measures(target["pos"], target["neg"], target_test, cut)
                row = {
                    "split": split,
                    "source_site": source_name,
                    "target_site": target_name,
                    "method": method,
                    "n_source_domain_fit": len(source_domain_fit),
                    "n_source_calibration": len(source_cal),
                    "n_target_domain_fit_unlabeled": len(target_domain_fit),
                    "n_target_test": len(target_test),
                    "domain_auc_in_sample": domain_auc,
                    "effective_sample_size": ess,
                    "ess_ratio": ess / len(source_cal),
                    "weight_mean": float(weights.mean()),
                    "weight_max": float(weights.max()),
                    "weight_clip_fraction": clipped_fraction,
                    "threshold_mean": float(np.mean(base.GRID[cut])),
                    "miss_pct": float(metrics["miss_pct"].mean()),
                    "extra_background_pct": float(metrics["extra_background_pct"].mean()),
                    "area_ratio": float(metrics["area_ratio"].mean()),
                    "dice": float(metrics["dice"].mean()),
                    "iou": float(metrics["iou"].mean()),
                    "precision": float(base.mean_precision(metrics["precision"])),
                    "recall": float(metrics["recall"].mean()),
                    "fnr": float(metrics["fnr"].mean()),
                }
                for group_idx, group_name in enumerate(base.GROUPS):
                    target_group = target_groups == group_idx
                    row[f"{group_name}_n_target"] = int(target_group.sum())
                    row[f"{group_name}_miss_pct"] = (
                        float(metrics["miss_pct"][target_group].mean())
                        if target_group.any()
                        else np.nan
                    )
                rows.append(row)

    frame = pd.DataFrame(rows)
    output_dir = ph2_results.parent / "hospital_shift"
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "hospital_shift_splits.csv", index=False)
    summary = frame.groupby(["source_site", "target_site", "method"]).agg(
        n_source_cal=("n_source_calibration", "first"),
        n_target_test=("n_target_test", "first"),
        mean_domain_auc=("domain_auc_in_sample", "mean"),
        mean_ess=("effective_sample_size", "mean"),
        mean_ess_ratio=("ess_ratio", "mean"),
        mean_weight_clip_fraction=("weight_clip_fraction", "mean"),
        mean_threshold=("threshold_mean", "mean"),
        mean_miss_pct=("miss_pct", "mean"),
        miss_p05=("miss_pct", lambda values: values.quantile(0.05)),
        miss_p95=("miss_pct", lambda values: values.quantile(0.95)),
        mean_extra_background_pct=("extra_background_pct", "mean"),
        mean_area_ratio=("area_ratio", "mean"),
        mean_dice=("dice", "mean"),
        mean_iou=("iou", "mean"),
        mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"),
        mean_fnr=("fnr", "mean"),
    ).reset_index()
    summary.to_csv(output_dir / "hospital_shift_summary.csv", index=False)

    audit = {
        "analysis": "Named-institution domain shift between PH2 and the Vienna-attributed ISIC 2018 test subset",
        "sites": {
            "PH2": "Dermatology Service, Hospital Pedro Hispano, Matosinhos, Portugal",
            "ISIC": "Department of Dermatology, Medical University of Vienna (explicit attribution only)",
        },
        "isic_named_site_cases": int(len(vienna["cases"])),
        "ph2_site_cases": int(len(pedro["cases"])),
        "non_vienna_isic_attribution_labels_excluded": excluded_non_vienna,
        "anonymous_attribution_used_as_hospital": False,
        "minimum_group_size": MIN_SITE_N,
        "domain_fit_fraction": domain_fit_fraction,
        "source_calibration_and_target_test_fraction": 1.0 - domain_fit_fraction,
        "repeats_per_direction": repeats,
        "alpha": alpha,
        "density_ratio_model": "StandardScaler + logistic regression on prediction-time features",
        "density_ratio_clip": [1.0 / weight_clip, weight_clip],
        "weighted_crc_status": "Exploratory: estimated/clipped ratios are not exact known weights; no weighted-CRC guarantee is claimed.",
        "split_quantiles": "Descriptive repeated-split variability; splits overlap and quantiles are not confidence intervals.",
    }
    (output_dir / "hospital_shift_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )

    _plot_summary(summary, figure_dir / "hospital_shift_comparison.png")
    return frame, summary


def _plot_summary(summary: pd.DataFrame, path: Path) -> None:
    methods = [
        "Fixed 0.5",
        "Global CRC",
        "Size-wise CRC",
        "Weighted CRC (estimated)",
        "Weighted Size-wise CRC (estimated)",
    ]
    directions = list(
        zip(summary["source_site"].drop_duplicates(), summary["target_site"].drop_duplicates())
    )
    labels = [
        "Pedro Hispano → Vienna",
        "Vienna → Pedro Hispano",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#667085", "#146C72", "#A23E48", "#D98E04", "#6F42C1"]
    for axis, metric, ylabel, title in [
        (axes[0], "mean_miss_pct", "Missed lesion area (%)", "Target-site risk"),
        (axes[1], "mean_extra_background_pct", "Extra background (%)", "Segmentation cost"),
    ]:
        x = np.arange(len(directions))
        width = 0.15
        for index, method in enumerate(methods):
            values = []
            for source, target in directions:
                selected = summary[
                    (summary["source_site"] == source)
                    & (summary["target_site"] == target)
                    & (summary["method"] == method)
                ]
                values.append(float(selected[metric].iloc[0]) if len(selected) else np.nan)
            axis.bar(x + (index - 2) * width, values, width, color=colors[index], label=method)
        if metric == "mean_miss_pct":
            axis.axhline(5, color="crimson", linestyle="--", linewidth=1.2, label="Target alpha = 5%")
        axis.set_xticks(x, labels)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.legend(fontsize=7)
    fig.suptitle("Named-institution cross-site comparison (200 overlapping random splits per direction)")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isic-results", type=Path, default=RESULTS_ROOT / "isic")
    parser.add_argument("--ph2-results", type=Path, default=RESULTS_ROOT / "ph2")
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()
    _, summary = run(args.isic_results, args.ph2_results, repeats=args.repeats)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

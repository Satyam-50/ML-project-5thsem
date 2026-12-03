"""Build the cross-dataset figure from already-computed resplit CSVs."""

import matplotlib.pyplot as plt
import pandas as pd

from lesion_crc.crc.experiment import METHODS
from lesion_crc.utils.paths import RESULTS_ROOT


COHORTS = {
    "ISIC 2018": RESULTS_ROOT / "isic" / "pooled_resplit_summary.csv",
    "PH²": RESULTS_ROOT / "ph2" / "pooled_resplit_summary.csv",
    "BraTS WT": RESULTS_ROOT / "brats_unseen" / "pooled_resplit_summary.csv",
    "BraTS TC": RESULTS_ROOT / "brats_tc" / "pooled_resplit_summary.csv",
}


def main() -> None:
    rows = []
    for cohort, path in COHORTS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing completed resplit summary: {path}")
        frame = pd.read_csv(path)
        frame = frame.loc[frame["alpha"].eq(0.05)].set_index("method")
        missing = set(METHODS) - set(frame.index)
        if missing:
            raise ValueError(f"{path} lacks methods: {sorted(missing)}")
        for method in METHODS:
            row = frame.loc[method]
            rows.append(
                {
                    "cohort": cohort,
                    "method": method,
                    "miss_pct": row["mean_miss_pct"],
                    "small_miss_pct": row["small_proxy_miss_pct"],
                    "extra_background_pct": row["mean_bg_pct"],
                }
            )
    results = pd.DataFrame(rows)

    colors = ["#667085", "#146C72", "#A23E48", "#6F42C1", "#D98E04", "#3A78A1"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, metric, ylabel, title in [
        (axes[0], "miss_pct", "Missed lesion area (%)", "Overall empirical risk"),
        (axes[1], "small_miss_pct", "Missed lesion area (%)", "Prediction-time small group"),
        (axes[2], "extra_background_pct", "Extra background area (%)", "Segmentation cost"),
    ]:
        cohorts = list(COHORTS)
        x = range(len(cohorts))
        width = 0.12
        for method_index, method in enumerate(METHODS):
            selected = (
                results.loc[results["method"].eq(method)]
                .set_index("cohort")
                .reindex(cohorts)
            )
            axis.bar(
                [position + (method_index - 2.5) * width for position in x],
                selected[metric],
                width,
                label=method,
                color=colors[method_index],
            )
        if metric != "extra_background_pct":
            axis.axhline(5, color="crimson", linestyle="--", linewidth=1)
        axis.set_xticks(list(x), cohorts, rotation=18)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(
        "1,000 overlapping resplits at α = 0.05 "
        "(70/30 dermoscopy; 50/50 BraTS)"
    )
    fig.tight_layout()
    output = RESULTS_ROOT / "figures" / "cross_dataset_resplit_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(output)

    fig, axis = plt.subplots(figsize=(6.2, 4.2))
    calibration_sizes = range(1, 201)
    colors_by_alpha = {0.025: "#6F42C1", 0.05: "#146C72", 0.10: "#D98E04"}
    for alpha, color in colors_by_alpha.items():
        bound = [alpha - (1.0 - alpha) / size for size in calibration_sizes]
        minimum = int((1.0 / alpha - 1.0).__ceil__())
        feasible_sizes = range(minimum, 201)
        axis.plot(
            feasible_sizes,
            bound[minimum - 1 :],
            color=color,
            label=fr"$\alpha={alpha:.3f}$",
        )
        axis.axvspan(1, minimum, color=color, alpha=0.035)
        axis.axvline(minimum, color=color, linestyle=":", linewidth=0.9)
    axis.axhline(0.05, color="black", linestyle="--", linewidth=1, label="Target α = 0.05")
    axis.set(
        xlabel="Calibration cases in stratum, $m$",
        ylabel="Maximum calibration mean loss allowed",
        title="Finite-sample CRC risk budget",
        xlim=(1, 200),
        ylim=(0.0, 0.11),
    )
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    fig.tight_layout()
    correction_output = RESULTS_ROOT / "figures" / "finite_sample_correction.png"
    fig.savefig(correction_output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(correction_output)


if __name__ == "__main__":
    main()

"""Run volumetric CRC and multi-institution site-shift weighted CRC on BraTS 2020 (WT and TC)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from lesion_crc.crc import experiment as base
from lesion_crc.crc import extended as ext
from lesion_crc.crc import volumetric as vc


def run_brats_site_shift(folder: Path, alpha: float = 0.05, w_clip: float = 5.0, repeats: int = 200):
    cases = pd.read_csv(folder / "cases.csv", dtype={"id": str}).sort_values("id").reset_index(drop=True)
    hist = np.load(folder / "histograms.npz", allow_pickle=False)
    id_to_idx = {str(cid): i for i, cid in enumerate(hist["ids"])}
    order = np.array([id_to_idx[cid] for cid in cases["id"]])
    pos = hist["pos"][order]
    neg = hist["neg"][order]
    dom_x = hist["dom_x"][order]

    keep = (pos[:, 0] > 0) & (neg[:, 0] > 0)
    cases = cases.loc[keep].reset_index(drop=True)
    pos, neg, dom_x = pos[keep], neg[keep], dom_x[keep]
    r = 1.0 - pos / pos[:, :1]

    cbica = np.flatnonzero(cases["site"] == "CBICA")
    tcga = np.flatnonzero(cases["site"] == "TCGA/TCIA")
    b18 = np.flatnonzero(cases["in_brats2018"].astype(bool))
    post18 = np.flatnonzero(~cases["in_brats2018"].astype(bool))

    scenarios = []
    if len(cbica) >= 40 and len(tcga) >= 40:
        scenarios.append(("CBICA -> TCGA/TCIA", cbica, tcga))
        scenarios.append(("TCGA/TCIA -> CBICA", tcga, cbica))
    if len(b18) >= 40 and len(post18) >= 40:
        scenarios.append(("BraTS18-era -> Post-2018 Unseen", b18, post18))

    rng = np.random.default_rng(base.SEED + 55)
    rows = []
    for name, src_idx, tgt_idx in scenarios:
        for rep in range(repeats):
            sp = rng.permutation(src_idx)
            tp = rng.permutation(tgt_idx)
            sc, scal = sp[:round(0.35 * len(sp))], sp[round(0.35 * len(sp)):]
            tc, ttest = tp[:round(0.35 * len(tp))], tp[round(0.35 * len(tp)):]

            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
            clf.fit(np.vstack([dom_x[sc], dom_x[tc]]), np.concatenate([np.zeros(len(sc)), np.ones(len(tc))]))
            q = np.clip(clf.predict_proba(dom_x[scal])[:, 1], 1e-3, 1.0 - 1e-3)
            w_raw = (len(sc) / len(tc)) * (q / (1.0 - q))
            w = np.clip(w_raw, 1.0 / w_clip, w_clip)
            ess = float((w.sum() ** 2) / (w ** 2).sum())

            cu = base.control(r[scal], alpha)
            cw = ext.weighted_control(r[scal], w, w_clip, alpha)

            for method, cut in [("Fixed 0.5", 100), ("Unweighted CRC", cu), ("Weighted CRC (clipped)", cw)]:
                m = base.measures(pos, neg, ttest, cut)
                rows.append(dict(
                    scenario=name, split=rep, method=method,
                    n_src_cal=len(scal), n_tgt_test=len(ttest),
                    ess=ess, ess_ratio=ess / len(scal),
                    clip_frac=float(((w_raw > w_clip) | (w_raw < 1.0 / w_clip)).mean()),
                    threshold=float(base.GRID[cut]),
                    miss_pct=float(m["miss_pct"].mean()),
                    extra_background_pct=float(m["extra_background_pct"].mean()),
                    area_ratio=float(m["area_ratio"].mean()),
                    dice=float(m["dice"].mean()),
                    iou=float(m["iou"].mean()),
                    precision=float(base.mean_precision(m["precision"])),
                    recall=float(m["recall"].mean()),
                    fnr=float(m["fnr"].mean()),
                ))

    if not rows:
        columns = [
            "scenario", "split", "method", "n_src_cal", "n_tgt_test", "ess",
            "ess_ratio", "clip_frac", "threshold", "miss_pct",
            "extra_background_pct", "area_ratio", "dice", "iou", "precision",
            "recall", "fnr",
        ]
        df = pd.DataFrame(columns=columns)
        base.atomic_csv(df, folder / "site_shift_splits.csv")
        summary = pd.DataFrame(columns=[
            "scenario", "method", "n_src_cal", "n_tgt_test", "ess_mean",
            "ess_ratio_mean", "clip_frac_mean", "mean_threshold",
            "mean_miss_pct", "miss_p95", "mean_bg_pct", "mean_area_ratio",
            "mean_dice", "mean_iou", "mean_precision", "mean_recall",
            "mean_fnr",
        ])
        base.atomic_csv(summary, folder / "site_shift_summary.csv")
        return summary

    df = pd.DataFrame(rows)
    base.atomic_csv(df, folder / "site_shift_splits.csv")
    summary = df.groupby(["scenario", "method"]).agg(
        n_src_cal=("n_src_cal", "first"),
        n_tgt_test=("n_tgt_test", "first"),
        ess_mean=("ess", "mean"),
        ess_ratio_mean=("ess_ratio", "mean"),
        clip_frac_mean=("clip_frac", "mean"),
        mean_threshold=("threshold", "mean"),
        mean_miss_pct=("miss_pct", "mean"),
        miss_p95=("miss_pct", lambda s: s.quantile(0.95)),
        mean_bg_pct=("extra_background_pct", "mean"),
        mean_area_ratio=("area_ratio", "mean"),
        mean_dice=("dice", "mean"),
        mean_iou=("iou", "mean"),
        mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"),
        mean_fnr=("fnr", "mean"),
    ).reset_index()
    base.atomic_csv(summary, folder / "site_shift_summary.csv")
    return summary


if __name__ == "__main__":
    for sub in ["results/brats_unseen", "results/brats_tc"]:
        folder = Path(sub)
        if (folder / "histograms.npz").exists():
            print("=== Running volumetric CRC on", sub, "===")
            s, r = vc.run_volumetric(folder, default_edges="tertiles", repeats=1000)
            print(s[s["grouping"] == "overall"][["method", "n", "miss_pct", "extra_background_pct", "area_ratio"]].to_string(index=False))
            print("--- 1000-split alpha=0.05 ---")
            print(r[r["alpha"] == 0.05][["method", "mean_miss_pct", "small_proxy_miss_pct", "medium_proxy_miss_pct", "large_proxy_miss_pct", "mean_bg_pct"]].to_string(index=False))
            sh = run_brats_site_shift(folder)
            print("--- Site Shift ---")
            print(sh.to_string(index=False))

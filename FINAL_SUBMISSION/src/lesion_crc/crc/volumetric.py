"""Run Conformal Risk Control, baselines, ECE, and 1,000-split evaluation on precomputed 3D voxel histograms."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

from lesion_crc.crc import experiment as base
from lesion_crc.crc import extended as ext


def run_volumetric(folder: Path, default_edges=(0.005, 0.025), repeats: int = 1000, eval_split_seed: int = 1503):
    folder = Path(folder)
    cases = pd.read_csv(folder / "cases.csv", dtype={"id": str}).sort_values("id").reset_index(drop=True)
    if cases.id.duplicated().any():
        raise ValueError("Duplicate case IDs")

    hist = np.load(folder / "histograms.npz", allow_pickle=False)
    id_to_idx = {str(cid): i for i, cid in enumerate(hist["ids"])}
    order = np.array([id_to_idx[cid] for cid in cases["id"]])
    pos = hist["pos"][order]
    neg = hist["neg"][order]
    features = hist["features"][order]
    sample_x = hist["sample_x"][order]
    sample_y = hist["sample_y"][order]
    raw_probs = hist["sample_p"][order]
    raw_labels = sample_y
    hist.close()

    keep = (pos[:, 0] > 0) & (neg[:, 0] > 0)
    excluded = cases.loc[~keep, ["id"]].copy()
    excluded["reason"] = np.where(pos[~keep, 0] == 0, "empty lesion", "no background")
    base.atomic_csv(excluded, folder / "excluded.csv")

    cases = cases.loc[keep].reset_index(drop=True)
    pos, neg, features = pos[keep], neg[keep], features[keep]
    sample_x = [a for a, k in zip(sample_x, keep) if k]
    sample_y = [a for a, k in zip(sample_y, keep) if k]
    raw_probs, raw_labels = raw_probs[keep], raw_labels[keep]

    r = 1.0 - pos / pos[:, :1]
    assert np.all(np.diff(r, axis=1) >= -1e-12) and np.allclose(r[:, 0], 0.0)

    # Fit the grouping rule on an independent tuning set and freeze it before
    # examining calibration or final-test cases. Pooled resplits exclude tuning.
    n = len(cases)
    if n < 4:
        raise ValueError("At least four eligible volumes are needed for tuning, calibration and testing")
    perm = np.random.default_rng(eval_split_seed).permutation(n)
    ntune = min(n - 2, max(10, min(30, round(0.10 * n))))
    tune = perm[:ntune]
    cal, test = np.array_split(perm[ntune:], [round(0.5 * (n - ntune))])
    proxy_vals = features[:, 0]
    true_vals = pos[:, 0] / (pos[:, 0] + neg[:, 0])
    edges = (np.quantile(proxy_vals[tune], [1 / 3, 2 / 3]).tolist()
             if default_edges == "tertiles" else list(default_edges))
    pg = np.digitize(proxy_vals, edges)
    tg = np.digitize(true_vals, edges)

    platt, settings = base.platt_fit(sample_x, sample_y, tune, features)
    cases["role"] = "unused"
    for idx, role in [(tune, "baseline tuning"), (cal, "calibration"), (test, "final test")]:
        cases.loc[idx, "role"] = role
    cases["proxy_group"] = base.GROUPS[pg]
    cases["true_group"] = base.GROUPS[tg]
    cases["proxy_frac"] = proxy_vals
    cases["true_frac"] = true_vals
    base.atomic_csv(cases, folder / "roles.csv")

    cuts, group_t = base.choose(r, pg, cal, test, 0.05, platt)
    records, summaries, thresholds = [], [], []
    for method_idx, (method, cut) in enumerate(zip(base.METHODS, cuts)):
        df = cases.loc[test, ["id", "proxy_group", "true_group"]].reset_index(drop=True).copy()
        df["method"], df["threshold"] = method, base.GRID[cut]
        for name, vals in base.measures(pos, neg, test, cut).items():
            df[name] = vals
        records.append(df)
        for grouping_idx, (grouping, values) in enumerate([("overall", ["all"]), ("proxy", base.GROUPS), ("true", base.GROUPS)]):
            for group_idx, group in enumerate(values):
                sub = df if grouping == "overall" else df[df[grouping + "_group"] == group]
                row = dict(method=method, grouping=grouping, group=group, n=len(sub))
                if len(sub):
                    row.update(sub[list(base.measures(pos, neg, test, cut))].mean().to_dict())
                ci_low, ci_high = base.bootstrap_mean_interval(
                    sub.get("miss_pct", pd.Series(dtype=float)),
                    eval_split_seed + 100 * method_idx + 10 * grouping_idx + group_idx,
                )
                row["miss_ci_low"] = ci_low
                row["miss_ci_high"] = ci_high
                summaries.append(row)

    for name, ids, cut in [("all", cal, cuts[1])] + [(base.GROUPS[g], cal[pg[cal] == g], group_t[g]) for g in range(3)]:
        upper = (r[ids, cut].sum() + 1) / (len(ids) + 1) if len(ids) else 1.0
        thresholds.append(dict(
            group=name, n_cal=len(ids), threshold=float(base.GRID[cut]),
            corrected_risk=float(upper), full_mask_fallback=bool(upper > 0.05 + 1e-14), target=0.05
        ))

    base.atomic_csv(pd.concat(records), folder / "case_metrics.csv")
    base.atomic_csv(pd.DataFrame(summaries), folder / "summary.csv")
    base.atomic_csv(pd.DataFrame(thresholds), folder / "thresholds.csv")

    # 1,000 random 50/50 calibration/test splits across all non-tuning cases
    eval_pool = np.concatenate([cal, test])
    rng_rep = np.random.default_rng(eval_split_seed + 2026)
    rows = []
    for rep in range(repeats):
        p_idx = rng_rep.permutation(eval_pool)
        n_fit = round(0.50 * len(p_idx))
        fit, ev = p_idx[:n_fit], p_idx[n_fit:]
        for alpha in ext.ALPHAS_CURVE:
            t_rep, _ = base.choose(r, pg, fit, ev, alpha, platt)
            for method, cut in zip(base.METHODS, t_rep):
                m = base.measures(pos, neg, ev, cut)
                row = dict(
                    split=rep, alpha=alpha, method=method, n_cal=len(fit), n_test=len(ev),
                    miss_pct=float(m["miss_pct"].mean()),
                    extra_background_pct=float(m["extra_background_pct"].mean()),
                    area_ratio=float(m["area_ratio"].mean()),
                    dice=float(m["dice"].mean()),
                    iou=float(m["iou"].mean()),
                    precision=float(base.mean_precision(m["precision"])),
                    recall=float(m["recall"].mean()),
                    fnr=float(m["fnr"].mean()),
                )
                for g_idx, g_name in enumerate(base.GROUPS):
                    mp = pg[ev] == g_idx
                    mt = tg[ev] == g_idx
                    row[f"{g_name}_proxy_miss_pct"] = float(m["miss_pct"][mp].mean()) if mp.any() else np.nan
                    row[f"{g_name}_proxy_bg_pct"] = float(m["extra_background_pct"][mp].mean()) if mp.any() else np.nan
                    row[f"{g_name}_true_miss_pct"] = float(m["miss_pct"][mt].mean()) if mt.any() else np.nan
                    row[f"{g_name}_n_cal"] = int((pg[fit] == g_idx).sum())
                rows.append(row)

    rdf = pd.DataFrame(rows)
    base.atomic_csv(rdf, folder / "pooled_resplits.csv")
    resplit_summary = rdf.groupby(["alpha", "method"]).agg(
        mean_miss_pct=("miss_pct", "mean"),
        miss_p05=("miss_pct", lambda s: s.quantile(0.05)),
        miss_p95=("miss_pct", lambda s: s.quantile(0.95)),
        mean_bg_pct=("extra_background_pct", "mean"),
        mean_area_ratio=("area_ratio", "mean"),
        mean_dice=("dice", "mean"),
        mean_iou=("iou", "mean"),
        mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"),
        mean_fnr=("fnr", "mean"),
        small_proxy_miss_pct=("small_proxy_miss_pct", "mean"),
        medium_proxy_miss_pct=("medium_proxy_miss_pct", "mean"),
        large_proxy_miss_pct=("large_proxy_miss_pct", "mean"),
        small_proxy_bg_pct=("small_proxy_bg_pct", "mean"),
        medium_proxy_bg_pct=("medium_proxy_bg_pct", "mean"),
        large_proxy_bg_pct=("large_proxy_bg_pct", "mean"),
        small_true_miss_pct=("small_true_miss_pct", "mean"),
        medium_true_miss_pct=("medium_true_miss_pct", "mean"),
        large_true_miss_pct=("large_true_miss_pct", "mean"),
        small_n_cal_mean=("small_n_cal", "mean"),
    ).reset_index()
    base.atomic_csv(resplit_summary, folder / "pooled_resplit_summary.csv")

    # Voxel ECE / NLL on test set
    pr = np.clip(raw_probs[test].ravel().astype(np.float64), 1e-6, 1.0 - 1e-6)
    yy = raw_labels[test].ravel().astype(np.float64)
    logits = np.log(pr / (1.0 - pr))
    pt = 1.0 / (1.0 + np.exp(-logits / settings["temperature"]))
    ece_rows = []
    for var, prob in [("Raw", pr), ("Temperature-scaled", pt)]:
        nll = float(-np.mean(yy * np.log(prob) + (1.0 - yy) * np.log(1.0 - prob)))
        bins = np.linspace(0.0, 1.0, 16)
        ece = 0.0
        for b in range(15):
            msk = (prob >= bins[b]) & (prob < bins[b + 1] if b < 14 else prob <= bins[b + 1])
            if msk.any():
                ece += (msk.sum() / len(prob)) * abs(float(yy[msk].mean()) - float(prob[msk].mean()))
        ece_rows.append(dict(variant=var, temperature=1.0 if var == "Raw" else settings["temperature"], nll=nll, ece=float(ece)))
    base.atomic_csv(pd.DataFrame(ece_rows), folder / "calibration_ece.csv")

    settings.update(
        seed=eval_split_seed, target=0.05, panel="3D volumetric holdout",
        tuning=len(tune), calibration=len(cal), test=len(test),
        repeats=repeats, edges=edges, edge_source="independent tuning cases" if default_edges == "tertiles" else "prespecified", excluded=int(len(excluded)),
        support="positive lesion volumes with background"
    )
    (folder / "protocol.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return pd.DataFrame(summaries), resplit_summary

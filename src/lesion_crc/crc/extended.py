"""Extended CRC analyses: calibration diagnostics (ECE/NLL), pooled 1000-split verification,
and domain-classifier weighted CRC under hospital/site shift."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from lesion_crc.crc import experiment as base

ALPHAS_CURVE = (0.025, 0.05, 0.10, 0.15, 0.20)


def compute_ece_nll(folder: Path, case_ids, temperature: float, n_bins: int = 15):
    """Compute pixel-level ECE and NLL before and after temperature scaling on test cases."""
    rng = np.random.default_rng(base.SEED + 99)
    probs_raw, probs_temp, labels = [], [], []
    for cid in case_ids:
        p, y = base.maps_for(folder, cid)
        idx = rng.choice(p.size, min(2048, p.size), replace=False)
        pr = np.clip(p.ravel()[idx].astype(np.float64), 1e-6, 1 - 1e-6)
        logits = np.log(pr / (1.0 - pr))
        pt = 1.0 / (1.0 + np.exp(-logits / temperature))
        probs_raw.append(pr)
        probs_temp.append(pt)
        labels.append(y.ravel()[idx].astype(np.float64))

    pr = np.concatenate(probs_raw)
    pt = np.concatenate(probs_temp)
    yy = np.concatenate(labels)

    def _stats(prob):
        nll = float(-np.mean(yy * np.log(prob) + (1.0 - yy) * np.log(1.0 - prob)))
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        rel_rows = []
        for b in range(n_bins):
            lo, hi = bins[b], bins[b + 1]
            mask = (prob >= lo) & (prob < hi if b < n_bins - 1 else prob <= hi)
            cnt = int(mask.sum())
            if cnt > 0:
                conf = float(prob[mask].mean())
                acc = float(yy[mask].mean())
                ece += (cnt / len(prob)) * abs(acc - conf)
                rel_rows.append(dict(bin_low=lo, bin_high=hi, count=cnt, mean_conf=conf, emp_freq=acc))
            else:
                rel_rows.append(dict(bin_low=lo, bin_high=hi, count=0, mean_conf=np.nan, emp_freq=np.nan))
        return nll, float(ece), pd.DataFrame(rel_rows)

    nll_raw, ece_raw, rel_raw = _stats(pr)
    nll_tmp, ece_tmp, rel_tmp = _stats(pt)
    rel_raw["variant"] = "Raw"
    rel_tmp["variant"] = "Temperature-scaled"
    rel = pd.concat([rel_raw, rel_tmp], ignore_index=True)
    summary = pd.DataFrame([
        dict(variant="Raw", temperature=1.0, nll=nll_raw, ece=ece_raw),
        dict(variant="Temperature-scaled", temperature=float(temperature), nll=nll_tmp, ece=ece_tmp),
    ])
    return summary, rel


def run_pooled_resplits(folder: Path, repeats: int = 1000):
    """Run 1,000 random 70/30 calibration/test splits across all non-tuning cases
    and record the observed per-stratum calibration counts."""
    roles = pd.read_csv(folder / "roles.csv", dtype={"id": str})
    pos, neg, sample_x, sample_y, features = base.prepare(folder, roles)
    r = 1.0 - pos / pos[:, :1]
    pg = np.digitize(features[:, 0], base.EDGES)
    tg = np.digitize(pos[:, 0] / (pos[:, 0] + neg[:, 0]), base.EDGES)

    eval_pool = np.flatnonzero(roles["role"].isin(["calibration", "final test"]))
    tune_ids = np.flatnonzero(roles["role"] == "baseline tuning")
    # Reuse independently fitted Platt thresholds from roles/protocol
    platt, _ = base.platt_fit(sample_x, sample_y, tune_ids, features)

    rng = np.random.default_rng(base.SEED + 2026)
    rows = []
    for rep in range(repeats):
        perm = rng.permutation(eval_pool)
        n_cal = round(0.70 * len(perm))
        fit, ev = perm[:n_cal], perm[n_cal:]
        for alpha in ALPHAS_CURVE:
            cuts, group_t = base.choose(r, pg, fit, ev, alpha, platt)
            for method, cut in zip(base.METHODS, cuts):
                m = base.measures(pos, neg, ev, cut)
                cut_arr = np.broadcast_to(cut, len(ev))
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
                    msk_p = pg[ev] == g_idx
                    msk_t = tg[ev] == g_idx
                    row[f"{g_name}_proxy_miss_pct"] = float(m["miss_pct"][msk_p].mean()) if msk_p.any() else np.nan
                    row[f"{g_name}_proxy_bg_pct"] = float(m["extra_background_pct"][msk_p].mean()) if msk_p.any() else np.nan
                    row[f"{g_name}_true_miss_pct"] = float(m["miss_pct"][msk_t].mean()) if msk_t.any() else np.nan
                    row[f"{g_name}_n_cal"] = int((pg[fit] == g_idx).sum())
                rows.append(row)

    df = pd.DataFrame(rows)
    base.atomic_csv(df, folder / "pooled_resplits.csv")

    agg_cols = {
        "mean_miss_pct": ("miss_pct", "mean"),
        "miss_p05": ("miss_pct", lambda s: s.quantile(0.05)),
        "miss_p95": ("miss_pct", lambda s: s.quantile(0.95)),
        "mean_bg_pct": ("extra_background_pct", "mean"),
        "mean_area_ratio": ("area_ratio", "mean"),
        "mean_dice": ("dice", "mean"),
        "mean_iou": ("iou", "mean"),
        "mean_precision": ("precision", "mean"),
        "mean_recall": ("recall", "mean"),
        "mean_fnr": ("fnr", "mean"),
        "small_proxy_miss_pct": ("small_proxy_miss_pct", "mean"),
        "medium_proxy_miss_pct": ("medium_proxy_miss_pct", "mean"),
        "large_proxy_miss_pct": ("large_proxy_miss_pct", "mean"),
        "small_proxy_bg_pct": ("small_proxy_bg_pct", "mean"),
        "medium_proxy_bg_pct": ("medium_proxy_bg_pct", "mean"),
        "large_proxy_bg_pct": ("large_proxy_bg_pct", "mean"),
        "small_true_miss_pct": ("small_true_miss_pct", "mean"),
        "medium_true_miss_pct": ("medium_true_miss_pct", "mean"),
        "large_true_miss_pct": ("large_true_miss_pct", "mean"),
        "small_n_cal_mean": ("small_n_cal", "mean"),
    }
    summary = df.groupby(["alpha", "method"]).agg(**agg_cols).reset_index()
    base.atomic_csv(summary, folder / "pooled_resplit_summary.csv")
    return summary


def weighted_control(risks: np.ndarray, weights: np.ndarray, w_max: float, alpha: float) -> int:
    """Weighted CRC threshold selection:
    (sum_i w_i * L_i(t) + W_max) / (sum_i w_i + W_max) <= alpha."""
    denom = float(weights.sum() + w_max)
    if denom <= 0:
        return 0
    weighted_sum = (weights[:, None] * risks).sum(axis=0) + w_max
    feasible = np.flatnonzero(weighted_sum / denom <= alpha + 1e-14)
    return int(feasible[-1]) if len(feasible) else 0


def extract_domain_features(folder: Path, case_ids):
    """Extract prediction-time image & probability features (no ground-truth labels) for domain classifier."""
    feats = []
    for cid in case_ids:
        p, _ = base.maps_for(folder, cid)
        p_clip = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
        ent = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
        proxy = float((p >= 0.5).mean())
        p_mean = float(p.mean())
        p_std = float(p.std())
        p_q90 = float(np.quantile(p, 0.90))
        p_q99 = float(np.quantile(p, 0.99))
        unc_frac = float(((p > 0.1) & (p < 0.9)).mean())
        # Spatial gradient energy of probability map
        gx = np.abs(np.diff(p, axis=1)).mean()
        gy = np.abs(np.diff(p, axis=0)).mean()
        feats.append([proxy, p_mean, p_std, p_q90, p_q99, float(ent.mean()), unc_frac, float(gx + gy)])
    return np.array(feats, dtype=np.float64)


def run_isic_site_shift(folder: Path, alpha: float = 0.05, w_clip: float = 5.0, repeats: int = 200):
    """Run exploratory weighted CRC for ISIC source-attribution proxy groups.

    Anonymous labels are not treated as verified hospital identities.
    """
    c62 = pd.read_csv(folder / "archive_collection_62.csv")[["isic_id", "attribution"]]
    c64 = pd.read_csv(folder / "archive_collection_64.csv")[["isic_id", "attribution"]]
    meta = pd.concat([c62, c64], ignore_index=True).rename(columns={"isic_id": "id"})

    roles = pd.read_csv(folder / "roles.csv", dtype={"id": str}).merge(meta, on="id", how="left")
    if roles["attribution"].isna().any():
        raise ValueError("Missing attribution for some ISIC cases")

    pos, neg, _, _, features = base.prepare(folder, roles)
    r = 1.0 - pos / pos[:, :1]
    dom_x = extract_domain_features(folder, roles["id"])
    res_feats = dom_x

    vienna_mask = roles["attribution"].str.contains("Vienna", case=False, na=False).to_numpy()
    anon_mask = ~vienna_mask

    scenarios = [
        ("Vienna -> Anonymous", np.flatnonzero(vienna_mask), np.flatnonzero(anon_mask)),
        ("Anonymous -> Vienna", np.flatnonzero(anon_mask), np.flatnonzero(vienna_mask)),
    ]

    rng = np.random.default_rng(base.SEED + 77)
    rows = []
    for name, src_idx, tgt_idx in scenarios:
        for rep in range(repeats):
            s_perm = rng.permutation(src_idx)
            t_perm = rng.permutation(tgt_idx)
            # Split source into domain-clf fit (35%) and CRC calibration (65%)
            n_s_clf = max(20, round(0.35 * len(s_perm)))
            s_clf, s_cal = s_perm[:n_s_clf], s_perm[n_s_clf:]
            # Split target into unlabeled domain-clf fit (35%) and held-out target test (65%)
            n_t_clf = max(20, round(0.35 * len(t_perm)))
            t_clf, t_test = t_perm[:n_t_clf], t_perm[n_t_clf:]

            X_dom = np.vstack([res_feats[s_clf], res_feats[t_clf]])
            y_dom = np.concatenate([np.zeros(len(s_clf)), np.ones(len(t_clf))])
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
            clf.fit(X_dom, y_dom)

            # Target probability q(x) on s_cal, converted to likelihood ratio dP_T / dP_S
            q_cal = np.clip(clf.predict_proba(res_feats[s_cal])[:, 1], 1e-3, 1.0 - 1e-3)
            prior_odds = len(s_clf) / len(t_clf)
            w_raw = prior_odds * (q_cal / (1.0 - q_cal))
            w_clipped = np.clip(w_raw, 1.0 / w_clip, w_clip)
            ess = float((w_clipped.sum() ** 2) / np.sum(w_clipped ** 2))

            cut_fixed = 100
            cut_unweighted = base.control(r[s_cal], alpha)
            cut_weighted = weighted_control(r[s_cal], w_clipped, w_clip, alpha)

            for method, cut in [
                ("Fixed 0.5", cut_fixed),
                ("Unweighted CRC", cut_unweighted),
                ("Weighted CRC (clipped)", cut_weighted),
            ]:
                m = base.measures(pos, neg, t_test, cut)
                rows.append(dict(
                    scenario=name, split=rep, method=method,
                    n_src_cal=len(s_cal), n_tgt_test=len(t_test),
                    ess=ess, ess_ratio=ess / len(s_cal),
                    w_mean=float(w_clipped.mean()), w_max=float(w_clipped.max()),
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


def run_all(folder_str: str = "results/isic"):
    folder = Path(folder_str)
    proto = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    roles = pd.read_csv(folder / "roles.csv", dtype={"id": str})
    test_ids = roles.loc[roles["role"] == "final test", "id"].tolist()

    ece_summary, rel = compute_ece_nll(folder, test_ids, proto["temperature"])
    base.atomic_csv(ece_summary, folder / "calibration_ece.csv")
    base.atomic_csv(rel, folder / "reliability_bins.csv")

    pooled = run_pooled_resplits(folder, repeats=1000)
    shift = run_isic_site_shift(folder, alpha=0.05, w_clip=5.0, repeats=200)
    return ece_summary, pooled, shift


if __name__ == "__main__":
    ece, pooled, shift = run_all("results/isic")
    print("=== Calibration Diagnostics (ECE / NLL) ===")
    print(ece.to_string(index=False))
    print("\n=== Pooled 1000-Split Summary (alpha = 0.05) ===")
    print(pooled[pooled["alpha"] == 0.05][["method", "mean_miss_pct", "small_proxy_miss_pct", "medium_proxy_miss_pct", "large_proxy_miss_pct", "mean_bg_pct", "small_proxy_bg_pct"]].to_string(index=False))
    print("\n=== ISIC Site-Shift Summary (200 splits, alpha = 0.05) ===")
    print(shift.to_string(index=False))

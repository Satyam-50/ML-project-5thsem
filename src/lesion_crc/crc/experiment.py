"""Post-hoc segmentation risk control. All fractions are computed per case."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logit, xlogy
from sklearn.linear_model import LogisticRegression
from lesion_crc.utils.paths import RESULTS_ROOT

GRID = np.arange(201) / 200
EDGES = [0.10, 0.30]
GROUPS = np.array(["small", "medium", "large"])
METHODS = ["Fixed 0.5", "Global CRC", "Size-wise CRC", "Temperature", "Learn-then-Test", "Per-image Platt"]
LEVELS = (0.025, 0.05, 0.10)
SEED = 1503


def atomic_csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def bootstrap_mean_interval(values, seed, repeats=2000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(repeats, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def maps_for(folder, case_id):
    folder = Path(folder)
    cache_manifest = folder / "cache_paths.json"
    if cache_manifest.is_file():
        cache_dir = Path(json.loads(cache_manifest.read_text(encoding="utf-8"))["map_dir"])
    else:
        cache_dir = folder / "maps"
    with np.load(cache_dir / (str(case_id) + ".npz"), allow_pickle=False) as data:
        p, y = data["prob"], data["mask"]
    if p.shape != y.shape or p.ndim < 2 or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError(f"Invalid probabilities, shape or alignment: {case_id}")
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"Nonbinary mask: {case_id}")
    return p, y.astype(bool)


def prepare(folder, cases):
    pos, neg, sample_x, sample_y, feats = [], [], [], [], []
    for cid in cases.id:
        p, y = maps_for(folder, cid)
        # Histogram yields exact >= decisions on this grid, including zero and one.
        b = np.searchsorted(GRID, p, side="right") - 1
        for arr, selected in [(pos, y), (neg, ~y)]:
            h = np.bincount(b[selected], minlength=len(GRID))
            arr.append(h[::-1].cumsum()[::-1])
        proxy = (p >= 0.5).mean()
        feats.append([proxy, p.mean(), p.std()])
        seed = int.from_bytes(hashlib.sha256(str(cid).encode()).digest()[:4], "little")
        rr = np.random.default_rng(seed)
        pick = rr.choice(p.size, min(2048, p.size), replace=False)
        z = logit(np.clip(p.ravel()[pick].astype(float), 1e-6, 1-1e-6))
        sample_x.append(np.column_stack([z, np.full(len(z), proxy)]))
        sample_y.append(y.ravel()[pick])
    return np.array(pos), np.array(neg), sample_x, sample_y, np.array(feats)


def control(risks, alpha):
    n = len(risks)
    if not n:
        return 0
    feasible = np.flatnonzero((risks.sum(axis=0) + 1) / (n + 1) <= alpha + 1e-14)
    return int(feasible[-1]) if len(feasible) else 0


def learn_test(risks, alpha, delta=0.05):
    # Fixed-sequence tests of E[loss]>=alpha in ascending threshold order.
    # Chernoff-Hoeffding KL p-value for independent [0,1]-bounded case losses.
    mean = risks.mean(axis=0)
    kl = xlogy(mean, mean / alpha) + xlogy(1-mean, (1-mean) / (1-alpha))
    reject = (mean < alpha) & (len(risks) * kl >= -np.log(delta))
    fail = np.flatnonzero(~reject[1:])
    return int(fail[0]) if len(fail) else len(GRID)-1


def platt_fit(x, y, ids, features):
    X, Y = np.concatenate([x[i] for i in ids]), np.concatenate([y[i] for i in ids])
    if len(np.unique(Y)) < 2:
        raise ValueError("Insufficient classes in the independent baseline tuning set")
    model = LogisticRegression(C=10, max_iter=300).fit(X, Y)
    slope, size_effect = model.coef_[0]
    if slope <= 0:
        raise ValueError("Fitted Platt slope is nonpositive; increasing-score model required")
    from scipy.special import expit
    raw = expit(-(model.intercept_[0] + size_effect * features[:, 0]) / slope)
    # The same prespecified operating grid as CRC.
    cut = np.abs(raw[:, None] - GRID).argmin(axis=1)
    def nll(logtemp):
        logits = X[:, 0] / np.exp(logtemp)
        return np.mean(np.logaddexp(0, logits) - Y * logits)
    temp = np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x)
    return cut, dict(temperature=float(temp), platt_slope=float(slope),
                     platt_size_effect=float(size_effect), platt_intercept=float(model.intercept_[0]))


def split_roles(cases):
    rng = np.random.default_rng(SEED)
    official = cases.get("split", pd.Series([""]*len(cases))).astype(str).str.lower()
    test = np.flatnonzero(official == "test")
    if len(test) and (official == "validation").any():
        dev = rng.permutation(np.flatnonzero(official == "validation"))
        panel = "supplied validation and official test cohorts"
    else:
        ids = rng.permutation(len(cases))
        ntest = max(1, round(len(ids)*0.25))
        test, dev = ids[:ntest], ids[ntest:]
        panel = "seeded case-level holdout"
    if len(dev) < 3:
        raise ValueError("Need at least 3 development cases")
    ntune = min(max(1, round(0.2*len(dev))), len(dev)-2)
    return dev[:ntune], dev[ntune:], test, panel


def choose(r, pg, fit, test, alpha, platt):
    global_t = control(r[fit], alpha)
    group_t = np.array([control(r[fit[pg[fit] == g]], alpha) for g in range(3)])
    ltt = learn_test(r[fit], alpha)
    return [100, global_t, group_t[pg[test]], 100, ltt, platt[test]], group_t


def mean_precision(values):
    """Macro precision among cases with a nonempty prediction."""
    defined = values[np.isfinite(values)]
    return float(defined.mean()) if len(defined) else np.nan


def measures(pos, neg, test, cut):
    tp, fp = pos[test, cut], neg[test, cut]
    lesion, bg = pos[test, 0], neg[test, 0]
    fn = lesion - tp
    predicted_positive = tp + fp
    precision = np.divide(
        tp, predicted_positive, out=np.full(tp.shape, np.nan, dtype=float),
        where=predicted_positive > 0,
    )
    return dict(
        miss_pct=100 * fn / lesion,
        fnr=fn / lesion,
        extra_background_pct=100 * fp / bg,
        area_ratio=predicted_positive / lesion,
        fp_over_lesion_pct=100 * fp / lesion,
        predicted_fraction=predicted_positive / (lesion + bg),
        dice=2 * tp / (2 * tp + fp + fn),
        iou=tp / (tp + fp + fn),
        precision=precision,
        recall=tp / lesion,
    )


def run(folder, repeats=1000):
    folder = Path(folder)
    cases = pd.read_csv(folder/"cases.csv", dtype={"id": str}).sort_values("id").reset_index(drop=True)
    if cases.id.duplicated().any():
        raise ValueError("Duplicate case IDs")
    pos, neg, x, y, features = prepare(folder, cases)
    keep = (pos[:, 0]>0) & (neg[:, 0]>0)
    excluded = cases.loc[~keep, ["id"]].copy()
    excluded["reason"] = np.where(pos[~keep,0]==0,"empty lesion","no background")
    atomic_csv(excluded, folder/"excluded.csv")
    cases = cases.loc[keep].reset_index(drop=True)
    pos, neg, features = pos[keep], neg[keep], features[keep]
    x, y = [a for a,k in zip(x,keep) if k], [a for a,k in zip(y,keep) if k]
    r = 1 - pos / pos[:, :1]
    assert np.all(np.diff(r, axis=1)>=0) and np.all(r[:,0]==0)
    pg = np.digitize(features[:,0], EDGES)
    tg = np.digitize(pos[:,0]/(pos[:,0]+neg[:,0]), EDGES)
    tune, cal, test, panel = split_roles(cases)
    assert not (set(tune)&set(cal) or set(tune)&set(test) or set(cal)&set(test))
    platt, settings = platt_fit(x, y, tune, features)
    cases["role"] = "unused"
    for idx, role in [(tune,"baseline tuning"),(cal,"calibration"),(test,"final test")]:
        cases.loc[idx,"role"] = role
    cases["proxy_group"], cases["true_group"] = GROUPS[pg], GROUPS[tg]
    atomic_csv(cases, folder/"roles.csv")
    cuts, group_t = choose(r, pg, cal, test, .05, platt)
    records, summaries, thresholds = [], [], []
    for method_idx, (method, cut) in enumerate(zip(METHODS, cuts)):
        df = cases.loc[test, ["id","proxy_group","true_group"]].reset_index(drop=True).copy()
        df["method"], df["threshold"] = method, GRID[cut]
        for name, vals in measures(pos, neg, test, cut).items():
            df[name] = vals
        records.append(df)
        for grouping_idx, (grouping, values) in enumerate([("overall", ["all"]),("proxy", GROUPS),("true", GROUPS)]):
            for group_idx, group in enumerate(values):
                sub = df if grouping=="overall" else df[df[grouping+"_group"]==group]
                row = dict(method=method, grouping=grouping, group=group, n=len(sub))
                row.update(sub[list(measures(pos,neg,test,cut))].mean().to_dict())
                ci_low, ci_high = bootstrap_mean_interval(
                    sub["miss_pct"], SEED + 100 * method_idx + 10 * grouping_idx + group_idx
                )
                row["miss_ci_low"] = ci_low
                row["miss_ci_high"] = ci_high
                summaries.append(row)
    for name, ids, cut in [("all", cal, cuts[1])] + [(GROUPS[g],cal[pg[cal]==g],group_t[g]) for g in range(3)]:
        upper = (r[ids,cut].sum()+1)/(len(ids)+1)
        thresholds.append(dict(group=name,n_cal=len(ids),threshold=GRID[cut],corrected_risk=upper,
                      full_mask_fallback=bool(upper>.05+1e-14),target=.05))
    atomic_csv(pd.concat(records), folder/"case_metrics.csv")
    atomic_csv(pd.DataFrame(summaries), folder/"summary.csv")
    atomic_csv(pd.DataFrame(thresholds), folder/"thresholds.csv")
    rng = np.random.default_rng(SEED+1)
    rows = []
    for rep in range(repeats):
        ids = rng.permutation(cal)
        nf = min(len(ids)-1,max(1,round(.70*len(ids))))
        fit, ev = ids[:nf], ids[nf:]
        for alpha in LEVELS:
            thresholds_rep, _ = choose(r,pg,fit,ev,alpha,platt)
            for method,cut in zip(METHODS,thresholds_rep):
                m = measures(pos,neg,ev,cut)
                rows.append((rep,alpha,method,len(fit),len(ev),m["miss_pct"].mean(),
                             m["extra_background_pct"].mean(),m["area_ratio"].mean(),
                             m["dice"].mean(),m["iou"].mean(),mean_precision(m["precision"]),
                             m["recall"].mean(),m["fnr"].mean(),
                             *[r[ev[pg[ev]==g], np.broadcast_to(cut,len(ev))[pg[ev]==g]].mean()*100
                               if (pg[ev]==g).any() else np.nan for g in range(3)]))
    rdf=pd.DataFrame(rows,columns=["split","alpha","method","n_cal","n_test","miss_pct","extra_background_pct",
                                    "area_ratio","dice","iou","precision","recall","fnr",
                                    "small_proxy_miss_pct","medium_proxy_miss_pct","large_proxy_miss_pct"])
    atomic_csv(rdf,folder/"resplits.csv")
    stats = rdf.groupby(["alpha","method"]).agg(mean_miss_pct=("miss_pct","mean"),
                split_p05=("miss_pct",lambda a:a.quantile(.05)),split_p95=("miss_pct",lambda a:a.quantile(.95)),
                mean_background_pct=("extra_background_pct","mean"),mean_area_ratio=("area_ratio","mean"),
                mean_dice=("dice","mean"),mean_iou=("iou","mean"),
                mean_precision=("precision","mean"),mean_recall=("recall","mean"),
                mean_fnr=("fnr","mean")).reset_index()
    atomic_csv(stats,folder/"resplit_summary.csv")
    settings.update(seed=SEED, target=.05, panel=panel, tuning=len(tune), calibration=len(cal), test=len(test),
                    repeats=repeats, edges=EDGES, excluded=len(excluded), support="positive cases with background")
    (folder/"protocol.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    return pd.DataFrame(summaries)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path, default=RESULTS_ROOT / "isic")
    parser.add_argument("--repeats",type=int,default=1000)
    args=parser.parse_args()
    print(run(args.folder,args.repeats).query("grouping=='overall'").to_string(index=False))

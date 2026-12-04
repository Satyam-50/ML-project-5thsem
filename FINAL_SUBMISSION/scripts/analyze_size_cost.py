"""Additional alpha / per-stratum calibration-count experiment. Cached scores only."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from lesion_crc.crc.experiment import prepare,control,GRID
out=ROOT/"results/size_cost"
out.mkdir(exist_ok=True)
rows=[]
for slug in ["isic","ph2","brats_unseen","brats_tc"]:
 folder=ROOT/"results"/slug
 roles=pd.read_csv(folder/"roles.csv")
 if slug.startswith("brats"):
  with np.load(folder/"histograms.npz") as z:
   order=pd.Index(z["ids"].astype(str)).get_indexer(roles.id)
   assert (order>=0).all()
   pos,neg=z["pos"][order],z["neg"][order]
 else: pos,neg,*_=prepare(folder,roles)
 risk=1-pos/pos[:,:1]
 assert np.all(np.diff(risk,axis=1)>=0)
 for group in ["small","medium","large"]:
  pool=np.flatnonzero((roles.role=="calibration")&(roles.proxy_group==group))
  test=np.flatnonzero((roles.role=="final test")&(roles.proxy_group==group))
  if not len(pool) or not len(test): continue
  counts=sorted(set([n for n in [5,10,20,40,80,160] if n<=len(pool)]+[len(pool)]))
  rng=np.random.default_rng(1503)
  for rep in range(100):
   order=rng.permutation(pool)
   for n in counts:
    selected=order[:n]
    for alpha in [.025,.05,.10,.20]:
     cut=control(risk[selected],alpha)
     fp=neg[test,cut]
     rows.append([slug,group,rep,alpha,n,len(pool),len(test),GRID[cut],risk[test,cut].mean()*100,
       (fp/neg[test,0]).mean()*100,(fp/pos[test,0]).mean()*100,
       ((pos[test,cut]+fp)/pos[test,0]).mean(),float((risk[selected,cut].sum()+1)/(n+1)>alpha+1e-14)])
df=pd.DataFrame(rows,columns=["dataset","group","repeat","alpha","n_k","available_cal","n_test","threshold","miss_pct","extra_background_pct","extra_over_lesion_pct","area_ratio","fallback"])
df.to_csv(out/"draws.csv",index=False)
summary=df.groupby(["dataset","group","alpha","n_k"],as_index=False).agg(n_test=("n_test","first"),mean_miss_pct=("miss_pct","mean"),extra_background_pct=("extra_background_pct","mean"),extra_over_lesion_pct=("extra_over_lesion_pct","mean"),area_ratio=("area_ratio","mean"),fallback_rate=("fallback","mean"),background_p05=("extra_background_pct",lambda v:v.quantile(.05)),background_p95=("extra_background_pct",lambda v:v.quantile(.95)))
summary.to_csv(out/"summary.csv",index=False)
fig,axes=plt.subplots(4,3,figsize=(11,10),sharey=True)
for i,slug in enumerate(df.dataset.unique()):
 for j,g in enumerate(["small","medium","large"]):
  ax=axes[i,j]
  s=summary.query("dataset==@slug and group==@g")
  for a in sorted(s.alpha.unique()):
   v=s.query("alpha==@a");ax.plot(v.n_k,v.extra_background_pct,"o-",label=f"{a:g}",markersize=3)
  ax.set_title(f"{slug} / {g}",fontsize=9);ax.set_xlabel("Calibration count");ax.grid(alpha=.2)
  if j==0:ax.set_ylabel("Extra background (%)")
axes[0,2].legend(title="Risk target",fontsize=7)
fig.tight_layout();fig.savefig(out/"size_cost.png",dpi=180);plt.close(fig)
(out/"protocol.json").write_text(json.dumps(dict(seed=1503,repeats=100,alphas=[.025,.05,.10,.20],selection="Nested subsets of existing calibration roles only; final test fixed; original proxy groups frozen",interpretation="Overlapping subsamples; percentiles describe sensitivity, not independent confidence intervals. Existing cohort/provenance caveats apply."),indent=2))
assert np.isfinite(summary.select_dtypes("number")).all().all()
print(len(df),"draws;",len(summary),"table rows")

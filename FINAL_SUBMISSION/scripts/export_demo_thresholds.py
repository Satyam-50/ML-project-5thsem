"""Export operating thresholds using only the saved calibration roles."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from lesion_crc.crc.experiment import prepare,control,GRID
for slug in ["isic","ph2","brats_unseen","brats_tc"]:
    folder=ROOT/"results"/slug
    cal=pd.read_csv(folder/"roles.csv").query("role=='calibration'").reset_index(drop=True)
    if slug.startswith("brats"):
        with np.load(folder/"histograms.npz") as z:
            order=pd.Index(z["ids"].astype(str)).get_indexer(cal.id)
            assert min(order)>=0
            pos=z["pos"][order]
    else:
        pos=prepare(folder,cal)[0]
    risk=1-pos/pos[:,:1]
    rows=[]
    for alpha in (.025,.05,.10):
        for group in ("all","small","medium","large"):
            a=risk if group=="all" else risk[cal.proxy_group==group]
            rows.append(dict(group=group,target=alpha,n_cal=len(a),threshold=GRID[control(a,alpha)]))
    out=pd.DataFrame(rows)
    original=pd.read_csv(folder/"thresholds.csv").set_index("group")
    assert np.allclose(out.query("target==.05").set_index("group").loc[original.index,"threshold"],original.threshold)
    out.to_csv(folder/"demo_thresholds.csv",index=False)

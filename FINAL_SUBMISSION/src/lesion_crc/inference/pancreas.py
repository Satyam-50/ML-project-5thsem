"""Run frozen MONAI DiNTS (MSD Task07_Pancreas pretrained) inference on CT volumes.
Extracts pancreatic tumour (class 2) voxel-wise probability histograms on GRID = 0..1."""
import argparse
import hashlib
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import DiNTS, TopologyInstance
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd, ScaleIntensityRanged, EnsureTyped

from lesion_crc.inference.brats import summarize_volume, hash_file
from lesion_crc.utils.paths import DATA_ROOT, MODEL_ROOT, PROJECT_ROOT, RESULTS_ROOT

ROOT = PROJECT_ROOT
MODEL_PATH = MODEL_ROOT / "pancreas" / "model.pt"
ARCH_PATH = MODEL_ROOT / "pancreas" / "search_code_18590.pt"


def extract_msd(tar_path: Path, dest_dir: Path):
    marker = dest_dir / ".extracted_ok"
    if marker.exists():
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {tar_path} to {dest_dir}...", flush=True)
    with tarfile.open(tar_path, "r") as tf:
        members = [m for m in tf.getmembers() if not Path(m.name).name.startswith("._")]
        tf.extractall(dest_dir, members=members)
    marker.write_text("ok", encoding="utf-8")


def run(data_dir: Path, tar_path: Path, out_dir: Path, max_cases: int, threads: int):
    if tar_path.exists():
        extract_msd(tar_path, data_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "slices").mkdir(parents=True, exist_ok=True)

    task_dirs = list(data_dir.rglob("dataset.json"))
    if not task_dirs:
        raise FileNotFoundError(f"dataset.json not found in {data_dir}")
    task_root = task_dirs[0].parent
    ds_meta = json.loads(task_dirs[0].read_text(encoding="utf-8"))
    pairs = ds_meta["training"]
    if max_cases > 0:
        pairs = pairs[:max_cases]

    torch.set_num_threads(threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ARCH_PATH, map_location="cpu", weights_only=False)
    space = TopologyInstance(
        channel_mul=1, num_blocks=12, num_depths=4, use_downsample=True,
        arch_code=[np.asarray(ckpt["arch_code_a"]), np.asarray(ckpt["arch_code_c"])], device=device
    )
    net = DiNTS(
        dints_space=space, in_channels=1, num_classes=3,
        use_downsample=True, node_a=torch.as_tensor(ckpt["node_a"])
    )
    sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=True)
    net.to(device).eval()

    pre = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"], a_min=-87.0, a_max=199.0, b_min=0.0, b_max=1.0, clip=True),
        EnsureTyped(keys=["image", "label"]),
    ])

    recs, rows = [], []
    t0 = time.time()
    for idx, item in enumerate(pairs, 1):
        img_p = task_root / item["image"]
        lbl_p = task_root / item["label"]
        cid = img_p.name.replace(".nii.gz", "")
        data = pre({"image": str(img_p), "label": str(lbl_p)})
        img_t = data["image"].unsqueeze(0).to(device)  # (1, 1, H, W, D)
        lbl = data["label"][0].cpu().numpy()

        # Restrict sliding window to body bounding box (intensity > 0.05) + margin to keep CPU inference tractable
        img_np = data["image"][0].cpu().numpy()
        fg = img_np > 0.05
        if fg.any():
            xs, ys, zs = np.where(fg)
            s0 = slice(max(0, xs.min() - 16), min(img_np.shape[0], xs.max() + 16))
            s1 = slice(max(0, ys.min() - 16), min(img_np.shape[1], ys.max() + 16))
            s2 = slice(max(0, zs.min() - 8), min(img_np.shape[2], zs.max() + 8))
        else:
            s0, s1, s2 = slice(None), slice(None), slice(None)

        prob_full = np.zeros_like(img_np, dtype=np.float32)
        with torch.inference_mode():
            sub_in = img_t[:, :, s0, s1, s2]
            logits = sliding_window_inference(
                sub_in, roi_size=(96, 96, 96), sw_batch_size=2, predictor=net, overlap=0.25
            )
            prob_sub = torch.softmax(logits, dim=1)[0, 2].cpu().numpy()
        prob_full[s0, s1, s2] = prob_sub

        mask = lbl == 2  # Pancreatic tumor class = 2
        if not mask.any():
            continue

        z_sums = mask.sum(axis=(0, 1))
        z_mid = int(np.argmax(z_sums))
        np.savez_compressed(
            out_dir / "slices" / f"{cid}.npz",
            ct=img_np[:, :, z_mid].astype(np.float32),
            prob=prob_full[:, :, z_mid].astype(np.float32),
            mask=mask[:, :, z_mid].astype(np.uint8),
            z_slice=z_mid,
        )

        recs.append(summarize_volume(prob_full, mask, cid))
        rows.append(dict(id=cid, shape="x".join(map(str, mask.shape)), tumor_voxels=int(mask.sum())))
        if idx % 5 == 0 or idx == len(pairs):
            print(f"Pancreas {idx}/{len(pairs)} ({time.time()-t0:.1f}s)", flush=True)

    pd.DataFrame(rows).to_csv(out_dir / "cases.csv", index=False)
    np.savez_compressed(
        out_dir / "histograms.npz",
        ids=np.array([r["id"] for r in rows]),
        pos=np.array([r[0] for r in recs], dtype=np.int64),
        neg=np.array([r[1] for r in recs], dtype=np.int64),
        features=np.array([r[2] for r in recs], dtype=np.float64),
        dom_x=np.array([r[3] for r in recs], dtype=np.float64),
        sample_x=np.array([r[4] for r in recs], dtype=np.float64),
        sample_y=np.array([r[5] for r in recs], dtype=np.uint8),
        sample_p=np.array([r[6] for r in recs], dtype=np.float64),
    )
    audit = dict(
        dataset="MSD Task07_Pancreas (target: Pancreatic Tumor class 2)",
        model="MONAI/pancreas_ct_dints_segmentation (DiNTS)",
        model_sha256=hash_file(MODEL_PATH),
        processed=len(rows),
        overlap_note="MONAI DiNTS bundle trained on 196/281 Task07_Pancreas volumes via local glob/seed=123 split; exact training IDs unverified -> results labeled exploratory",
        unit="3D CT voxel volume (1x1x1 mm RAS)",
        strict_state_dict=True,
    )
    (out_dir / "inference_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DATA_ROOT / "pancreas")
    p.add_argument("--tar-path", type=Path, default=DATA_ROOT / "Task07_Pancreas.tar")
    p.add_argument("--out-dir", type=Path, default=RESULTS_ROOT / "pancreas")
    p.add_argument("--max-cases", type=int, default=60)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    run(args.data_dir, args.tar_path, args.out_dir, args.max_cases, args.threads)

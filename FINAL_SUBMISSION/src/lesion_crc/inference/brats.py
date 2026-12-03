"""Run frozen MONAI SegResNet (BraTS 2018 pretrained) inference on BraTS 2020 3D MRI volumes.
Saves exact 3D voxel-wise histogram counts on GRID = 0..1 (step 0.005) for Whole Tumor (WT)
and Tumor Core (TC), plus prediction-time domain features and 2D mid-tumor visualization slices."""
import argparse
import csv
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import SegResNet
from monai.transforms import NormalizeIntensity

from lesion_crc.utils.paths import DATA_ROOT, MODEL_ROOT, PROJECT_ROOT, RESULTS_ROOT

ROOT = PROJECT_ROOT
MODEL_PATH = MODEL_ROOT / "brats" / "model.pt"
MODEL_HASH = "860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae"
GRID = np.arange(201) / 200.0


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_brats(zip_path: Path, dest_dir: Path):
    marker = dest_dir / ".extracted_ok"
    if marker.exists():
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} to {dest_dir}...", flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    marker.write_text("ok", encoding="utf-8")


def find_subjects(data_root: Path):
    """Find BraTS training subject directories containing all 4 modalities + seg mask."""
    mapping_files = list(data_root.rglob("name_mapping.csv"))
    mapping_df = pd.read_csv(mapping_files[0]) if mapping_files else None

    subjects = []
    for seg_path in sorted(data_root.rglob("*_seg.nii*")):
        sub_dir = seg_path.parent
        cid = sub_dir.name
        if "Training" not in cid:
            continue
        files = {}
        for mod in ["t1ce", "t1", "t2", "flair"]:
            matches = list(sub_dir.glob(f"*_{mod}.nii*"))
            if not matches:
                break
            files[mod] = matches[0]
        if len(files) == 4:
            files["seg"] = seg_path
            files["id"] = cid
            subjects.append(files)
    return subjects, mapping_df


def summarize_volume(prob: np.ndarray, mask: np.ndarray, cid: str):
    b = np.searchsorted(GRID, prob, side="right") - 1
    pos_h = np.bincount(b[mask], minlength=len(GRID))[::-1].cumsum()[::-1]
    neg_h = np.bincount(b[~mask], minlength=len(GRID))[::-1].cumsum()[::-1]

    proxy = float((prob >= 0.5).mean())
    p_clip = np.clip(prob.astype(np.float64), 1e-6, 1.0 - 1e-6)
    # Compute summary stats on non-zero brain bounding or full volume
    p_mean = float(prob.mean())
    p_std = float(prob.std())
    p_q90 = float(np.quantile(prob[::2, ::2, ::2], 0.90))
    p_q99 = float(np.quantile(prob[::2, ::2, ::2], 0.99))
    sub_p = p_clip[::2, ::2, ::2]
    ent = float(-(sub_p * np.log(sub_p) + (1.0 - sub_p) * np.log(1.0 - sub_p)).mean())
    unc_frac = float(((prob > 0.1) & (prob < 0.9)).mean())
    dom_x = np.array([proxy, p_mean, p_std, p_q90, p_q99, ent, unc_frac], dtype=np.float64)
    feat = np.array([proxy, p_mean, p_std], dtype=np.float64)

    seed = int.from_bytes(hashlib.sha256(cid.encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    # Stratified sample across predicted foreground/near-boundary and background for Platt/ECE
    flat_p = prob.ravel()
    flat_y = mask.ravel()
    hi_idx = np.flatnonzero(flat_p >= 0.01)
    lo_idx = np.flatnonzero(flat_p < 0.01)
    n_hi = min(1024, len(hi_idx))
    n_lo = min(2048 - n_hi, len(lo_idx))
    pick_hi = rng.choice(hi_idx, n_hi, replace=False) if n_hi else np.array([], dtype=int)
    pick_lo = rng.choice(lo_idx, n_lo, replace=False) if n_lo else np.array([], dtype=int)
    pick = np.concatenate([pick_hi, pick_lo])
    if len(pick) < 2048:
        extra = rng.choice(flat_p.size, 2048 - len(pick), replace=False)
        pick = np.concatenate([pick, extra])

    sp = np.clip(flat_p[pick].astype(np.float64), 1e-6, 1.0 - 1e-6)
    sy = flat_y[pick].astype(np.uint8)
    z = np.log(sp / (1.0 - sp))
    sx = np.column_stack([z, np.full(len(z), proxy)])
    return pos_h, neg_h, feat, dom_x, sx, sy, sp


def predict_volume(net, image: torch.Tensor, device: str):
    """Use mixed precision and smaller ROIs on CUDA OOM; fall back to CPU if needed."""
    rois = [(128, 128, 128), (96, 96, 96), (64, 64, 64)]
    for roi in rois:
        try:
            net.to(device)
            image_device = image.to(device)
            with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=device == "cuda"
            ):
                logits = sliding_window_inference(
                    image_device,
                    roi_size=roi,
                    sw_batch_size=1,
                    predictor=net,
                    overlap=0.25,
                )
                probs = torch.sigmoid(logits.float())[0].cpu().numpy()
            return probs, device
        except torch.cuda.OutOfMemoryError:
            if device != "cuda":
                raise
            torch.cuda.empty_cache()

    if device == "cuda":
        net.to("cpu")
        image_device = image.cpu()
        with torch.inference_mode():
            logits = sliding_window_inference(
                image_device,
                roi_size=rois[0],
                sw_batch_size=1,
                predictor=net,
                overlap=0.25,
            )
            probs = torch.sigmoid(logits)[0].numpy()
        return probs, "cpu"
    raise RuntimeError("Inference did not complete on the configured device")


def run(
    data_dir: Path,
    zip_path: Path,
    out_dir: Path,
    max_cases: int,
    threads: int,
    unseen_only: bool = False,
    prediction_dir: Path | None = None,
):
    if zip_path.exists():
        extract_brats(zip_path, data_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    tc_dir = out_dir.parent / "brats_tc"
    tc_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "slices").mkdir(parents=True, exist_ok=True)
    (tc_dir / "slices").mkdir(parents=True, exist_ok=True)

    subjects, mapping_df = find_subjects(data_dir)
    if not subjects:
        raise FileNotFoundError(f"No BraTS subjects found in {data_dir}")
    map_lookup = {}
    if mapping_df is not None:
        id_col = [c for c in mapping_df.columns if "2020" in c][0]
        for _, row in mapping_df.iterrows():
            map_lookup[str(row[id_col])] = row.to_dict()

    if unseen_only:
        if mapping_df is None or "BraTS_2018_subject_ID" not in mapping_df.columns:
            raise ValueError("Cannot establish BraTS-2018 exclusion without name_mapping.csv")
        missing = [sub["id"] for sub in subjects if sub["id"] not in map_lookup]
        if missing:
            raise ValueError(f"Missing mapping rows for {len(missing)} subjects, including {missing[0]}")
        subjects = [
            sub for sub in subjects
            if str(map_lookup[sub["id"]]["BraTS_2018_subject_ID"])
            in ("nan", "NA", "None", "")
        ]
    if max_cases > 0:
        subjects = subjects[:max_cases]
    if not subjects:
        raise ValueError("No eligible BraTS subjects remain after applying the requested filters")

    torch.set_num_threads(threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_hash = hash_file(MODEL_PATH)
    if model_hash != MODEL_HASH:
        raise ValueError(f"BraTS checkpoint SHA-256 mismatch: {model_hash}")
    net = SegResNet(
        blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1],
        init_filters=16, in_channels=4, out_channels=3, dropout_prob=0.2
    )
    sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=True)
    net.to(device).eval()
    norm = NormalizeIntensity(nonzero=True, channel_wise=True)

    prediction_dir = prediction_dir or out_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    wt_records, tc_records = [], []
    rows = []
    t_start = time.time()

    for idx, sub in enumerate(subjects, 1):
        cid = sub["id"]
        imgs = [nib.load(str(sub[m])).get_fdata(dtype=np.float32) for m in ["t1ce", "t1", "t2", "flair"]]
        seg = nib.load(str(sub["seg"])).get_fdata(dtype=np.float32)
        arr = np.stack(imgs, axis=0)  # (4, H, W, D)
        mask_wt = seg > 0
        mask_tc = (seg == 1) | (seg == 4)
        input_fingerprint = hashlib.sha256(
            "|".join(
                [model_hash] + [
                    f"{p.stat().st_size}:{p.stat().st_mtime_ns}"
                    for p in (sub["t1ce"], sub["t1"], sub["t2"], sub["flair"], sub["seg"])
                ]
            ).encode("utf-8")
        ).hexdigest()
        prediction_path = prediction_dir / f"{cid}.npz"
        cached = False
        if prediction_path.is_file():
            with np.load(prediction_path, allow_pickle=False) as saved:
                cached = str(saved["fingerprint"]) == input_fingerprint
                if cached:
                    prob_wt = saved["prob_wt"]
                    prob_tc = saved["prob_tc"]
                    pred_wt = saved["pred_wt"]
                    pred_tc = saved["pred_tc"]

        if not cached:
            x = norm(arr)
            x_t = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).to(device)
            probs, device = predict_volume(net, x_t, device)

            # MONAI's BraTS bundle maps channels 0, 1, 2 to labels 1, 2, 4.
            # Max aggregation preserves the bundle's per-channel thresholded union.
            prob_tc = np.maximum(probs[0], probs[2])
            prob_wt = np.max(probs, axis=0)
            pred_wt = prob_wt >= 0.5
            pred_tc = prob_tc >= 0.5
            part = prediction_path.with_suffix(".npz.part")
            with part.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    prob_wt=prob_wt.astype(np.float32),
                    prob_tc=prob_tc.astype(np.float32),
                    pred_wt=pred_wt.astype(np.uint8),
                    pred_tc=pred_tc.astype(np.uint8),
                    fingerprint=input_fingerprint,
                )
            os.replace(part, prediction_path)
            del x_t, probs
            if device == "cuda":
                torch.cuda.empty_cache()

        # Save mid-tumor axial slice for qualitative plotting
        z_sums = mask_wt.sum(axis=(0, 1))
        z_mid = int(np.argmax(z_sums)) if z_sums.max() > 0 else seg.shape[2] // 2
        flair_slice = arr[3, :, :, z_mid]
        t1ce_slice = arr[0, :, :, z_mid]

        np.savez_compressed(
            out_dir / "slices" / f"{cid}.npz",
            flair=flair_slice.astype(np.float32),
            t1ce=t1ce_slice.astype(np.float32),
            prob=prob_wt[:, :, z_mid].astype(np.float32),
            mask=mask_wt[:, :, z_mid].astype(np.uint8),
            prediction=pred_wt[:, :, z_mid].astype(np.uint8),
            z_slice=z_mid,
        )
        np.savez_compressed(
            tc_dir / "slices" / f"{cid}.npz",
            flair=flair_slice.astype(np.float32),
            t1ce=t1ce_slice.astype(np.float32),
            prob=prob_tc[:, :, z_mid].astype(np.float32),
            mask=mask_tc[:, :, z_mid].astype(np.uint8),
            prediction=pred_tc[:, :, z_mid].astype(np.uint8),
            z_slice=z_mid,
        )

        wt_records.append(summarize_volume(prob_wt, mask_wt, cid))
        tc_records.append(summarize_volume(prob_tc, mask_tc, cid))

        meta = map_lookup.get(cid, {})
        b18 = str(meta.get("BraTS_2018_subject_ID", "NA"))
        b19 = str(meta.get("BraTS_2019_subject_ID", "NA"))
        tcia = str(meta.get("TCGA_TCIA_subject_ID", "NA"))
        grade = str(meta.get("Grade", "Unknown"))
        if tcia != "nan" and tcia != "NA":
            site = "TCGA/TCIA"
        elif "CBICA" in b18 or "CBICA" in b19:
            site = "CBICA"
        else:
            site = "Other-Clinical"

        rows.append(dict(
            id=cid,
            grade=grade,
            brats2018_id="" if b18 in ("nan", "NA") else b18,
            in_brats2018=b18 not in ("nan", "NA"),
            tcia_id="" if tcia in ("nan", "NA") else tcia,
            site=site,
            shape="x".join(map(str, seg.shape)),
            inference_device=device,
            probability_cache=str(prediction_path.resolve()),
            cache_reused=cached,
        ))

        if idx % 20 == 0 or idx == len(subjects):
            elapsed = time.time() - t_start
            print(f"BraTS {idx}/{len(subjects)} ({elapsed:.1f}s)", flush=True)

    ids_arr = np.array([r["id"] for r in rows])
    for target_dir, recs, target_name in [(out_dir, wt_records, "Whole Tumor (WT)"), (tc_dir, tc_records, "Tumor Core (TC)")]:
        pd.DataFrame(rows).to_csv(target_dir / "cases.csv", index=False)
        np.savez_compressed(
            target_dir / "histograms.npz",
            ids=ids_arr,
            pos=np.array([r[0] for r in recs], dtype=np.int64),
            neg=np.array([r[1] for r in recs], dtype=np.int64),
            features=np.array([r[2] for r in recs], dtype=np.float64),
            dom_x=np.array([r[3] for r in recs], dtype=np.float64),
            sample_x=np.array([r[4] for r in recs], dtype=np.float64),
            sample_y=np.array([r[5] for r in recs], dtype=np.uint8),
            sample_p=np.array([r[6] for r in recs], dtype=np.float64),
        )
        audit = dict(
            dataset="BraTS 2020 (target: " + target_name + ")",
            model="MONAI/brats_mri_segmentation (SegResNet)",
            model_sha256=model_hash,
            processed=len(rows),
            in_brats2018_era=int(sum(r["in_brats2018"] for r in rows)),
            strictly_post2018_unseen=int(sum(not r["in_brats2018"] for r in rows)),
            eligibility_rule="Subjects with no BraTS_2018_subject_ID in name_mapping.csv" if unseen_only else "All labelled BraTS 2020 subjects; includes possible pretraining overlap",
            overlap_note="The MONAI bundle targets BraTS 2018. All subjects mapped to a BraTS 2018 ID are excluded from unseen-only evaluation; the exact bundle training fold is not available.",
            unit="3D MRI voxel volume",
            strict_state_dict=True,
            saved_probability_maps=True,
            saved_threshold_predictions=True,
            resumable_per_case_cache=True,
            device=device,
        )
        (target_dir / "inference_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DATA_ROOT / "brats2020")
    p.add_argument("--zip-path", type=Path, default=DATA_ROOT / "BRATS-2020.zip")
    p.add_argument("--out-dir", type=Path, default=RESULTS_ROOT / "brats")
    p.add_argument("--max-cases", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--unseen-only", action="store_true",
                   help="Exclude every subject mapped to a BraTS 2018 ID")
    p.add_argument("--prediction-dir", type=Path, default=None,
                   help="Directory for full-volume probability/prediction caches (may be on another drive)")
    args = p.parse_args()
    run(
        args.data_dir, args.zip_path, args.out_dir, args.max_cases, args.threads,
        args.unseen_only, args.prediction_dir,
    )

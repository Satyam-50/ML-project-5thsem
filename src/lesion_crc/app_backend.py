"""Application adapters for cached samples and single-case frozen-model inference."""
from __future__ import annotations

import hashlib
import io
import json
import re
import tempfile
import zipfile
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd

from lesion_crc.utils.paths import DATA_ROOT, MODEL_ROOT, PROJECT_ROOT, RESULTS_ROOT

GRID = np.arange(201, dtype=np.float64) / 200.0
ALPHAS = (0.025, 0.05, 0.10)
SIZE_GROUPS = ("small", "medium", "large")
DATASET_DIRS = {
    "ISIC 2018": "isic",
    "PH²": "ph2",
    "BraTS 2020": "brats_unseen",
}


def size_group(foreground_fraction: float) -> str:
    return SIZE_GROUPS[int(np.digitize(float(foreground_fraction), [0.10, 0.30]))]


def crc_thresholds(
    positive_counts: np.ndarray,
    calibration_groups: list[str] | np.ndarray,
    alpha: float,
) -> dict:
    """Derive CRC thresholds from existing calibration counts, without model fitting."""
    from lesion_crc.crc.experiment import control

    positive_counts = np.asarray(positive_counts, dtype=np.float64)
    groups = np.asarray(calibration_groups, dtype=str)
    if positive_counts.ndim != 2 or positive_counts.shape[1] != len(GRID):
        raise ValueError("Calibration counts must have one column per threshold-grid value")
    if positive_counts.shape[0] != len(groups):
        raise ValueError("Calibration group labels do not align with calibration counts")
    if not 0 < alpha < 1:
        raise ValueError("Risk tolerance must be between zero and one")
    if np.any(positive_counts[:, 0] <= 0):
        raise ValueError("CRC calibration requires a non-empty reference lesion for every case")

    risks = 1.0 - positive_counts / positive_counts[:, :1]

    def select(mask: np.ndarray) -> dict:
        selected = risks[mask]
        n_cal = len(selected)
        if n_cal == 0:
            return {
                "threshold": float(GRID[0]),
                "index": 0,
                "n_cal": 0,
                "corrected_risk": 1.0,
                "full_mask_fallback": True,
            }
        index = control(selected, alpha)
        corrected = float((selected[:, index].sum() + 1.0) / (n_cal + 1))
        return {
            "threshold": float(GRID[index]),
            "index": int(index),
            "n_cal": int(n_cal),
            "corrected_risk": corrected,
            "full_mask_fallback": bool(index == 0 and corrected > alpha + 1e-14),
        }

    return {
        "alpha": float(alpha),
        "global": select(np.ones(len(groups), dtype=bool)),
        "size_wise": {
            group: select(groups == group)
            for group in SIZE_GROUPS
        },
    }


def _result_dir(dataset: str, region: str) -> Path:
    if dataset not in DATASET_DIRS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    folder = DATASET_DIRS[dataset]
    if dataset == "BraTS 2020" and region == "Tumour Core":
        folder = "brats_tc"
    return RESULTS_ROOT / folder


def _case_table(dataset: str, region: str) -> pd.DataFrame:
    path = _result_dir(dataset, region) / "cases.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Existing {dataset} sample index is missing: {path}")
    return pd.read_csv(path, dtype={"id": str})


def available_samples(dataset: str, region: str = "Whole Tumour") -> list[str]:
    frame = _case_table(dataset, region)
    roles_path = _result_dir(dataset, region) / "roles.csv"
    if not roles_path.is_file():
        raise FileNotFoundError(f"Existing evaluation roles are missing: {roles_path}")
    roles = pd.read_csv(roles_path, dtype={"id": str})
    held_out = set(
        roles.loc[
            roles["role"].astype(str).str.strip().str.lower() == "final test", "id"
        ].astype(str)
    )
    return sorted(set(frame["id"].astype(str)) & held_out)


def load_sample(dataset: str, case_id: str, region: str = "Whole Tumour") -> dict:
    frame = _case_table(dataset, region)
    rows = frame.loc[frame["id"].astype(str) == str(case_id)]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one indexed record for {case_id}")
    row = rows.iloc[0]

    if dataset != "BraTS 2020":
        from lesion_crc.crc.experiment import maps_for

        image_path = Path(row["image"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Sample image is not available: {image_path}")
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unable to decode sample image: {image_path}")
        probability, truth = maps_for(_result_dir(dataset, region), str(case_id))
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        proxy = float((probability >= 0.5).mean())
        return {
            "dataset": dataset,
            "case_id": str(case_id),
            "scope": "512 × 512 image grid",
            "image": image,
            "probability": probability.astype(np.float32),
            "truth": truth.astype(bool),
            "proxy_fraction": proxy,
            "slice_index": None,
            "affine": None,
        }

    result_dir = _result_dir(dataset, region)
    slice_path = result_dir / "slices" / f"{case_id}.npz"
    if not slice_path.is_file():
        raise FileNotFoundError(f"Cached BraTS visualisation is missing: {slice_path}")
    cache_path = Path(str(row["probability_cache"]))
    if not cache_path.is_file():
        raise FileNotFoundError(f"Cached BraTS probability volume is missing: {cache_path}")
    probability_key = "prob_tc" if region == "Tumour Core" else "prob_wt"
    with np.load(slice_path, allow_pickle=False) as data:
        image = data["flair"].astype(np.float32)
        slice_probability = data["prob"].astype(np.float32)
        truth = data["mask"].astype(bool)
        slice_index = int(data["z_slice"])
    with np.load(cache_path, allow_pickle=False) as data:
        probability_volume = data[probability_key].astype(np.float32)
    roles_path = result_dir / "roles.csv"
    roles = pd.read_csv(roles_path, dtype={"id": str})
    role_row = roles.loc[roles["id"] == str(case_id)]
    if len(role_row) != 1:
        raise ValueError(f"BraTS calibration role is not indexed for {case_id}")
    proxy = float(role_row.iloc[0]["proxy_frac"])
    image = np.nan_to_num(image)
    lo, hi = np.percentile(image, [1, 99])
    display_image = np.clip((image - lo) / max(float(hi - lo), 1e-8), 0, 1)
    display_image = np.round(display_image * 255).astype(np.uint8)
    return {
        "dataset": dataset,
        "case_id": str(case_id),
        "scope": "cached mid-tumour axial slice (metrics are slice-level)",
        "image": display_image,
        "probability": slice_probability,
        "probability_volume": probability_volume,
        "truth": truth,
        "proxy_fraction": proxy,
        "slice_index": slice_index,
        "affine": None,
    }


def calibration_thresholds(dataset: str, region: str, alpha: float) -> dict:
    result_dir = _result_dir(dataset, region)
    roles_path = result_dir / "roles.csv"
    if not roles_path.is_file():
        raise FileNotFoundError(f"CRC calibration roles are missing: {roles_path}")
    roles = pd.read_csv(roles_path, dtype={"id": str})
    calibration = roles.loc[roles["role"].astype(str).str.lower() == "calibration"].copy()
    if calibration.empty:
        raise ValueError(f"No calibration cases are recorded for {dataset}")

    if dataset == "BraTS 2020":
        histogram_path = result_dir / "histograms.npz"
        if not histogram_path.is_file():
            raise FileNotFoundError(f"BraTS calibration histograms are missing: {histogram_path}")
        with np.load(histogram_path, allow_pickle=False) as histograms:
            ids = histograms["ids"].astype(str)
            key = "pos" if region != "Tumour Core" else "pos"
            index = {case_id: i for i, case_id in enumerate(ids)}
            missing = set(calibration["id"]) - set(index)
            if missing:
                raise ValueError(f"BraTS histogram cache lacks calibration case {sorted(missing)[0]}")
            positions = [index[case_id] for case_id in calibration["id"]]
            positive_counts = histograms[key][positions]
            groups = calibration["proxy_group"].astype(str).to_numpy()
    else:
        from lesion_crc.crc.experiment import GRID as CRC_GRID, maps_for

        if not np.array_equal(CRC_GRID, GRID):
            raise ValueError("Application threshold grid does not match the CRC backend")
        counts = []
        groups = []
        for case_id in calibration["id"].astype(str):
            probability, truth = maps_for(result_dir, case_id)
            bins = np.searchsorted(GRID, probability, side="right") - 1
            hist = np.bincount(bins[truth], minlength=len(GRID))
            counts.append(hist[::-1].cumsum()[::-1])
            groups.append(size_group(float((probability >= 0.5).mean())))
        positive_counts = np.asarray(counts)
        groups = np.asarray(groups)

    return crc_thresholds(positive_counts, groups, alpha)


def apply_thresholds(data: dict, selected_thresholds: dict) -> dict[str, np.ndarray]:
    group = size_group(float(data["proxy_fraction"]))
    probability = np.asarray(data["probability"], dtype=np.float32)
    return {
        "Fixed threshold": probability >= 0.5,
        "Global CRC": probability >= selected_thresholds["global"]["threshold"],
        "Size-wise CRC": probability
        >= selected_thresholds["size_wise"][group]["threshold"],
    }


def segmentation_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    truth = np.asarray(truth, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    if truth.shape != prediction.shape:
        raise ValueError("Ground-truth mask and prediction must have matching shapes")
    lesion = int(truth.sum())
    background = int((~truth).sum())
    if lesion == 0 or background == 0:
        raise ValueError("Metrics require a mask containing both lesion and background pixels/voxels")
    true_positive = int((truth & prediction).sum())
    false_positive = int((~truth & prediction).sum())
    false_negative = lesion - true_positive
    predicted = true_positive + false_positive
    return {
        "missed_area_pct": 100.0 * false_negative / lesion,
        "extra_background_pct": 100.0 * false_positive / background,
        "dice": 2.0 * true_positive / (2 * true_positive + false_positive + false_negative),
        "iou": true_positive / (true_positive + false_positive + false_negative),
        "recall": true_positive / lesion,
        "area_ratio": predicted / lesion,
    }


def load_skin_model():
    import segmentation_models_pytorch as smp
    import torch

    from lesion_crc.inference import ph2

    if not ph2.WEIGHT.is_file():
        from lesion_crc.utils.download import download_resumable

        download_resumable(
            f"{ph2.MODEL}/resolve/{ph2.MODEL_REVISION}/real_only/best.pt",
            ph2.WEIGHT,
            expected_size=99_002_337,
        )
    actual_hash = ph2.sha256_file(ph2.WEIGHT)
    if actual_hash != ph2.MODEL_SHA256:
        raise ValueError(f"SegFormer checkpoint SHA-256 mismatch: {actual_hash}")
    model = smp.Segformer(
        encoder_name="mit_b2", encoder_weights=None, in_channels=3, classes=1
    )
    checkpoint = torch.load(ph2.WEIGHT, map_location="cpu", weights_only=True)
    model.load_state_dict(
        {
            key.removeprefix("model."): value
            for key, value in checkpoint["model"].items()
        },
        strict=True,
    )
    return model.eval()


def infer_dermoscopy(
    image_bytes: bytes,
    ground_truth_bytes: bytes | None = None,
    model=None,
) -> dict:
    import torch

    from lesion_crc.data.preprocessing import preprocess_binary_pair

    image_bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Uploaded file is not a readable colour image")
    truth_grid = None
    if ground_truth_bytes:
        raw_mask = cv2.imdecode(
            np.frombuffer(ground_truth_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
        )
        if raw_mask is None or raw_mask.shape != image_bgr.shape[:2]:
            raise ValueError("Ground-truth image mask must be readable and match image dimensions")
        binary_mask = np.where(raw_mask > 127, 255, 0).astype(np.uint8)
        tensor, truth_grid = preprocess_binary_pair(image_bgr, binary_mask, 512)
    else:
        dummy = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
        tensor, _ = preprocess_binary_pair(image_bgr, dummy, 512)
    model = model if model is not None else load_skin_model()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    input_tensor = torch.from_numpy(tensor).unsqueeze(0)
    try:
        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(input_tensor.to(device))
            else:
                logits = model(input_tensor.to(device))
            probability = logits.sigmoid()[0, 0].float().cpu().numpy()
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        if device.type != "cuda" or "out of memory" not in str(error).lower():
            raise
        torch.cuda.empty_cache()
        device = torch.device("cpu")
        model.to(device)
        with torch.inference_mode():
            probability = model(input_tensor).sigmoid()[0, 0].float().cpu().numpy()
    if not np.isfinite(probability).all():
        raise ValueError("Pretrained model returned non-finite probability scores")
    return {
        "dataset": "uploaded dermoscopy image",
        "case_id": "uploaded",
        "scope": "512 × 512 image grid",
        "image": cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
        "probability": probability.astype(np.float32),
        "truth": truth_grid,
        "proxy_fraction": float((probability >= 0.5).mean()),
        "slice_index": None,
        "affine": None,
        "device": str(device),
    }


def _brats_uploaded_files(files: list[tuple[str, bytes]]) -> dict[str, bytes]:
    candidates: list[tuple[str, bytes]] = []
    for name, content in files:
        if Path(name).suffix.lower() == ".zip":
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    base = Path(member.filename).name
                    if re.search(r"_(t1ce|t1|t2|flair|seg)\.nii(?:\.gz)?$", base, re.I):
                        candidates.append((base, archive.read(member)))
        else:
            candidates.append((Path(name).name, content))

    modalities: dict[str, bytes] = {}
    for name, content in candidates:
        match = re.search(r"_(t1ce|t1|t2|flair|seg)\.nii(?:\.gz)?$", name, re.I)
        if match:
            modality = match.group(1).lower()
            if modality in modalities:
                raise ValueError(f"More than one uploaded file was identified as {modality}")
            modalities[modality] = content
    required = {"t1ce", "t1", "t2", "flair"}
    missing = required - modalities.keys()
    if missing:
        raise ValueError(
            "Upload all four BraTS modalities named with _t1ce, _t1, _t2, and _flair "
            f"suffixes; missing: {', '.join(sorted(missing))}"
        )
    return modalities


def load_brats_model():
    import torch
    from monai.networks.nets import SegResNet

    from lesion_crc.inference import brats

    model_path = MODEL_ROOT / "brats" / "model.pt"
    if not model_path.is_file():
        raise FileNotFoundError(f"BraTS pretrained checkpoint is not available: {model_path}")
    actual_hash = brats.hash_file(model_path)
    if actual_hash != brats.MODEL_HASH:
        raise ValueError(f"BraTS checkpoint SHA-256 mismatch: {actual_hash}")
    model = SegResNet(
        blocks_down=[1, 2, 2, 4],
        blocks_up=[1, 1, 1],
        init_filters=16,
        in_channels=4,
        out_channels=3,
        dropout_prob=0.2,
    )
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def infer_brats(
    files: list[tuple[str, bytes]],
    region: str = "Whole Tumour",
    model=None,
) -> dict:
    import torch
    from monai.transforms import NormalizeIntensity

    from lesion_crc.inference import brats

    modalities = _brats_uploaded_files(files)
    with tempfile.TemporaryDirectory(prefix="lesion-crc-brats-") as directory:
        paths = {}
        for modality, content in modalities.items():
            filename = modality + (".nii.gz" if content[:2] == b"\x1f\x8b" else ".nii")
            path = Path(directory) / filename
            path.write_bytes(content)
            paths[modality] = path
        volumes = {name: nib.load(str(path)) for name, path in paths.items()}
        reference = volumes["t1ce"]
        shape = reference.shape
        if len(shape) != 3 or any(volume.shape != shape for volume in volumes.values()):
            raise ValueError("All BraTS NIfTI files must be aligned 3D volumes of equal shape")
        for name, volume in volumes.items():
            if not np.allclose(volume.affine, reference.affine, atol=1e-3):
                raise ValueError(f"BraTS modality {name} has a different spatial affine")
        array = np.stack(
            [volumes[name].get_fdata(dtype=np.float32) for name in ("t1ce", "t1", "t2", "flair")]
        )
        ground_truth_volume = None
        if "seg" in paths:
            seg_image = nib.load(str(paths["seg"]))
            if seg_image.shape != shape or not np.allclose(seg_image.affine, reference.affine, atol=1e-3):
                raise ValueError("Uploaded BraTS segmentation must align with all four MRI modalities")
            labels = seg_image.get_fdata(dtype=np.float32)
            ground_truth_volume = labels > 0 if region == "Whole Tumour" else np.isin(labels, [1, 4])
        del volumes

        model = model if model is not None else load_brats_model()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        normalizer = NormalizeIntensity(nonzero=True, channel_wise=True)
        normalized = normalizer(array)
        image_tensor = torch.from_numpy(np.ascontiguousarray(normalized)).unsqueeze(0)
        try:
            probabilities, device = brats.predict_volume(model, image_tensor, device)
        except RuntimeError as error:
            if device != "cuda" or "out of memory" not in str(error).lower():
                raise
            torch.cuda.empty_cache()
            model.to("cpu")
            with torch.inference_mode():
                logits = brats.sliding_window_inference(
                    image_tensor.cpu(),
                    roi_size=(128, 128, 128),
                    sw_batch_size=1,
                    predictor=model,
                    overlap=0.25,
                )
                probabilities = torch.sigmoid(logits.float())[0].cpu().numpy()
            device = "cpu"
        probability_volume = (
            np.maximum(probabilities[0], probabilities[2])
            if region == "Tumour Core"
            else np.max(probabilities, axis=0)
        ).astype(np.float32)
        if probability_volume.shape != shape or not np.isfinite(probability_volume).all():
            raise ValueError("BraTS model output is not aligned with the uploaded MRI volume")
        display_mask = (
            ground_truth_volume
            if ground_truth_volume is not None
            else probability_volume >= 0.5
        )
        z_slice = int(
            np.argmax(display_mask.sum(axis=(0, 1)))
            if display_mask.any()
            else shape[2] // 2
        )
        flair = array[3, :, :, z_slice]
        lo, hi = np.percentile(flair, [1, 99])
        display_image = np.round(
            np.clip((flair - lo) / max(float(hi - lo), 1e-8), 0, 1) * 255
        ).astype(np.uint8)
        truth_slice = (
            ground_truth_volume[:, :, z_slice]
            if ground_truth_volume is not None
            else None
        )
        proxy = float((probability_volume >= 0.5).mean())
        return {
            "dataset": "uploaded BraTS volume",
            "case_id": "uploaded",
            "scope": "full 3D MRI volume",
            "image": display_image,
            "probability": probability_volume,
            "truth": ground_truth_volume,
            "truth_slice": truth_slice,
            "proxy_fraction": proxy,
            "slice_index": z_slice,
            "affine": reference.affine.copy(),
            "device": device,
        }


def download_archive(result: dict, selected_thresholds: dict) -> bytes:
    predictions = apply_thresholds(result, selected_thresholds)
    metadata = {
        "dataset": result["dataset"],
        "case_id": result["case_id"],
        "scope": result["scope"],
        "risk_tolerance": selected_thresholds["alpha"],
        "size_proxy_fraction": float(result["proxy_fraction"]),
        "size_group": size_group(float(result["proxy_fraction"])),
        "thresholds": {
            "fixed": 0.5,
            "global_crc": selected_thresholds["global"]["threshold"],
            "size_wise_crc": selected_thresholds["size_wise"][
                size_group(float(result["proxy_fraction"]))
            ]["threshold"],
        },
        "device": result.get("device", "cached prediction"),
        "contains_ground_truth": result.get("truth") is not None,
    }
    buffer = io.BytesIO()
    arrays = {
        "probability": np.asarray(result["probability"], dtype=np.float32),
        "prediction_fixed": predictions["Fixed threshold"].astype(np.uint8),
        "prediction_global_crc": predictions["Global CRC"].astype(np.uint8),
        "prediction_size_wise_crc": predictions["Size-wise CRC"].astype(np.uint8),
        "metadata_json": np.asarray(json.dumps(metadata)),
    }
    truth = result.get("truth")
    if truth is not None and np.shape(truth) == np.shape(result["probability"]):
        arrays["ground_truth"] = np.asarray(truth, dtype=np.uint8)
    if result.get("affine") is not None:
        arrays["affine"] = np.asarray(result["affine"], dtype=np.float64)
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()

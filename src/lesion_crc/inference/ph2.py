"""Run frozen ISIC-trained SegFormer inference on the PH2 external cohort."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import zipfile
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from lesion_crc.data.preprocessing import preprocess_binary_pair
from lesion_crc.utils.download import download_resumable
from lesion_crc.utils.paths import DATA_ROOT, MODEL_ROOT, PROJECT_ROOT, PREDICTION_ROOT, RESULTS_ROOT

ROOT = PROJECT_ROOT
ARCHIVE = DATA_ROOT / "ph2" / "PH2.zip"
ARCHIVE_URL = "https://zenodo.org/records/17498821/files/PH2.zip?download=1"
ARCHIVE_SIZE = 424_765_398
ARCHIVE_MD5 = "a37f6a83c777ca861f055fdf49757991"
DATASET = DATA_ROOT / "ph2" / "dataset"
IMAGE_DIR = DATASET / "images"
MASK_DIR = DATASET / "masks"
OUT = RESULTS_ROOT / "ph2"
MAP_DIR = PREDICTION_ROOT / "ph2" / "maps"
WEIGHT = MODEL_ROOT / "isic" / "segformer-real-best.pt"
MODEL = "https://huggingface.co/mokshhere/skin-lesion-segformer-gate2"
MODEL_SHA256 = "d5a92fa31296a4f7c32e87cdf84683119d07dc64410253103bfa285aacb93f87"
MODEL_REVISION = "19ca826598cb59a6ac5b18b6a5636ba9298851b5"
GRID = 512
PROTOCOL = f"segformer512-ph2-v1-{MODEL_SHA256}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def case_id(path: str, mask: bool = False) -> str:
    stem = Path(path).stem
    if mask:
        stem = re.sub(r"_lesion$", "", stem)
    if not re.fullmatch(r"IMD\d{3}", stem):
        raise ValueError(f"Unexpected PH2 filename: {path}")
    return stem


def extract_pairs(archive: Path = ARCHIVE) -> tuple[dict[str, Path], dict[str, Path]]:
    download_resumable(
        ARCHIVE_URL,
        archive,
        expected_size=ARCHIVE_SIZE,
        expected_md5=ARCHIVE_MD5,
    )
    if archive.stat().st_size != ARCHIVE_SIZE:
        raise ValueError(f"PH2 archive has unexpected size: {archive}")
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        image_members = sorted(
            name for name in zipped.namelist()
            if name.startswith("trainx/") and name.lower().endswith(".bmp")
        )
        mask_members = sorted(
            name for name in zipped.namelist()
            if name.startswith("trainy/") and name.lower().endswith(".bmp")
        )
        images = {case_id(name): name for name in image_members}
        masks = {case_id(name, mask=True): name for name in mask_members}
        if len(images) != 200 or len(masks) != 200 or images.keys() != masks.keys():
            raise ValueError(
                f"Expected 200 paired PH2 images/masks; found {len(images)}/{len(masks)}"
            )
        for key in sorted(images):
            for name, folder in ((images[key], IMAGE_DIR), (masks[key], MASK_DIR)):
                target = folder / f"{key}.bmp"
                if target.is_file() and target.stat().st_size == zipped.getinfo(name).file_size:
                    continue
                partial = target.with_suffix(".bmp.part")
                with zipped.open(name) as source, partial.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                partial.replace(target)
    image_paths = {path.stem: path for path in IMAGE_DIR.glob("IMD*.bmp")}
    mask_paths = {path.stem: path for path in MASK_DIR.glob("IMD*.bmp")}
    if image_paths.keys() != mask_paths.keys() or len(image_paths) != 200:
        raise ValueError("Extracted PH2 file pairs do not match")
    return image_paths, mask_paths


def preprocess(image_path: Path, mask_path: Path) -> tuple[torch.Tensor, np.ndarray, tuple[int, int]]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    try:
        x, y = preprocess_binary_pair(image, mask, GRID)
    except ValueError as error:
        raise ValueError(f"Invalid PH2 pair {image_path.name}: {error}") from error
    original_size = (int(image.shape[1]), int(image.shape[0]))
    return torch.from_numpy(x).unsqueeze(0), y, original_size


def run(max_cases: int | None = None, threads: int = 4) -> dict:
    if not WEIGHT.is_file():
        download_resumable(
            f"{MODEL}/resolve/{MODEL_REVISION}/real_only/best.pt",
            WEIGHT,
            expected_size=99_002_337,
            expected_md5=None,
        )
    weight = WEIGHT
    actual_hash = sha256_file(weight)
    if actual_hash != MODEL_SHA256:
        raise ValueError(f"SegFormer checkpoint hash mismatch: {actual_hash}")

    image_paths, mask_paths = extract_pairs()
    cases = sorted(image_paths)
    if max_cases is not None:
        if max_cases < 1:
            raise ValueError("--max-cases must be positive")
        cases = cases[:max_cases]

    OUT.mkdir(parents=True, exist_ok=True)
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    (OUT / "cache_paths.json").write_text(
        json.dumps({"map_dir": str(MAP_DIR.resolve())}, indent=2),
        encoding="utf-8",
    )

    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Segformer(
        encoder_name="mit_b2", encoder_weights=None, in_channels=3, classes=1
    )
    checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    model.load_state_dict(
        {key.removeprefix("model."): value for key, value in checkpoint["model"].items()},
        strict=True,
    )
    model.to(device).eval()
    initial_device = str(device)
    fallback_reason = None

    rows = []
    for index, key in enumerate(cases, start=1):
        image_path, mask_path = image_paths[key], mask_paths[key]
        fingerprint = hashlib.sha256(
            "|".join(
                [
                    PROTOCOL,
                    sha256_file(image_path),
                    sha256_file(mask_path),
                ]
            ).encode("ascii")
        ).hexdigest()
        destination = MAP_DIR / f"{key}.npz"
        cached = False
        if destination.is_file():
            with np.load(destination, allow_pickle=False) as stored:
                cached = (
                    str(stored["fingerprint"]) == fingerprint
                    and stored["prob"].shape == (GRID, GRID)
                    and stored["mask"].shape == (GRID, GRID)
                )
        if not cached:
            x, y, original_size = preprocess(image_path, mask_path)
            try:
                with torch.inference_mode():
                    context = (
                        torch.autocast("cuda", dtype=torch.float16)
                        if device.type == "cuda"
                        else nullcontext()
                    )
                    with context:
                        probability = model(x.to(device)).sigmoid()[0, 0].float().cpu().numpy()
            except RuntimeError as error:
                if device.type != "cuda" or "out of memory" not in str(error).lower():
                    raise
                fallback_reason = str(error)
                print("CUDA out of memory; continuing PH2 inference on CPU.", flush=True)
                torch.cuda.empty_cache()
                device = torch.device("cpu")
                model.to(device)
                with torch.inference_mode():
                    probability = model(x).sigmoid()[0, 0].float().cpu().numpy()
            if probability.shape != y.shape or not np.isfinite(probability).all():
                raise ValueError(f"Invalid model output for {key}")
            partial = destination.with_suffix(".npz.part")
            with partial.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    prob=probability.astype(np.float32),
                    mask=y.astype(np.uint8),
                    fingerprint=fingerprint,
                )
            os.replace(partial, destination)
        else:
            _, _, original_size = preprocess(image_path, mask_path)
        rows.append(
            {
                "id": key,
                "split": "external",
                "dataset": "PH2",
                "institution": "Hospital Pedro Hispano",
                "image": str(image_path.resolve()),
                "mask": str(mask_path.resolve()),
                "width": original_size[0],
                "height": original_size[1],
                "grid_width": GRID,
                "grid_height": GRID,
            }
        )
        if index % 20 == 0 or index == len(cases):
            print(f"PH2 {index}/{len(cases)} ({device})", flush=True)

    cases_path = OUT / "cases.csv"
    temporary = cases_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(cases_path)
    audit = {
        "dataset": "PH2",
        "source": "Mendonca et al., IEEE EMBC 2013, DOI 10.1109/EMBC.2013.6610779",
        "cohort_institution": "Dermatology Service, Hospital Pedro Hispano, Matosinhos, Portugal",
        "dataset_accession": "Zenodo 10.5281/zenodo.17498821; PH2.zip MD5 a37f6a83c777ca861f055fdf49757991",
        "n_cases": len(rows),
        "processed": len(rows),
        "score_grid": [GRID, GRID],
        "model": "mokshhere/skin-lesion-segformer-gate2, SegFormer-B2 / MiT-B2",
        "model_revision": MODEL_REVISION,
        "model_training_data": "2,594 ISIC 2018 Task 1 training images (model card)",
        "model_sha256": actual_hash,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_type": checkpoint.get("which"),
        "initial_device": initial_device,
        "device": str(device),
        "cuda_fallback_reason": fallback_reason,
        "resumable_cache": str(MAP_DIR.resolve()),
        "interpretation": "External-cohort evaluation; no model retraining or tuning on PH2.",
    }
    (OUT / "inference_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run(args.max_cases, args.threads), indent=2))


if __name__ == "__main__":
    main()

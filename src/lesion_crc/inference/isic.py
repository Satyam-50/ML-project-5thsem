"""Create model-grid ISIC 2018 probability maps from frozen SegFormer weights."""
import argparse
import csv
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

from lesion_crc.data.preprocessing import preprocess_binary_pair
from lesion_crc.utils.download import download_resumable
from lesion_crc.utils.paths import DATA_ROOT, MODEL_ROOT, PROJECT_ROOT, PREDICTION_ROOT, RESULTS_ROOT

ROOT = PROJECT_ROOT
OUT = RESULTS_ROOT / "isic"
WEIGHT = MODEL_ROOT / "isic" / "segformer-real-best.pt"
MAP_DIR = PREDICTION_ROOT / "isic" / "maps"
REV = "19ca826598cb59a6ac5b18b6a5636ba9298851b5"
MODEL = "https://huggingface.co/mokshhere/skin-lesion-segformer-gate2"
HASH = "d5a92fa31296a4f7c32e87cdf84683119d07dc64410253103bfa285aacb93f87"
ARCHIVE = "https://isic-archive.s3.amazonaws.com/challenges/2018/"
COUNTS = {"validation": 100, "test": 1000}
GRID = 512
PROTOCOL = "segformer512-v1-" + HASH


def download(url, target):
    return download_resumable(url, target)


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def indexed_files(folder, suffix, mask):
    result = {}
    pattern = r"(ISIC_\d{7})" + ("_segmentation" if mask else "")
    for path in sorted(folder.rglob("*" + suffix)):
        match = re.fullmatch(pattern, path.stem)
        if not match:
            continue
        key = match.group(1)
        if key in result:
            raise ValueError(f"Duplicate ID {key} in {folder}")
        result[key] = path
    return result


def paths_for(split, cache, fetch):
    def kind(mask):
        suffix = ".png" if mask else ".jpg"
        prefix = "ISIC2018_Task1_" if mask else "ISIC2018_Task1-2_"
        folder = prefix + split.title() + ("_GroundTruth" if mask else "_Input")
        for root in (DATA_ROOT / "datasets" / "isic", cache):
            found = indexed_files(root / folder, suffix, mask)
            if len(found) == COUNTS[split]:
                return found
        if not fetch:
            raise FileNotFoundError(f"Missing full {folder}. Run with --fetch.")
        archive = cache / (folder + ".zip")
        download(ARCHIVE + archive.name, archive)
        target = cache / folder
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                name = Path(member.filename).name
                if re.fullmatch(r"ISIC_\d{7}" + ("_segmentation.png" if mask else ".jpg"), name):
                    with zipped.open(member) as source, (target / name).open("wb") as dest:
                        import shutil
                        shutil.copyfileobj(source, dest)
        found = indexed_files(target, suffix, mask)
        if len(found) != COUNTS[split]:
            raise ValueError(f"Expected {COUNTS[split]} cases, found {len(found)} in {folder}")
        return found
    photos, masks = kind(False), kind(True)
    if photos.keys() != masks.keys():
        raise ValueError(f"Image/mask ID mismatch in {split}")
    return photos, masks


def training_ids(cache):
    roster = OUT / "official_training_ids.txt"
    if not roster.exists():
        archive = cache / "ISIC2018_Task1_Training_GroundTruth.zip"
        download(ARCHIVE + archive.name, archive)
        with zipfile.ZipFile(archive) as zipped:
            ids = {Path(i).name.split("_segmentation")[0] for i in zipped.namelist()
                   if re.fullmatch(r"ISIC_\d{7}_segmentation.png", Path(i).name)}
        if len(ids) != 2594:
            raise ValueError("Unexpected official training ID count")
        roster.write_text("\n".join(sorted(ids)) + "\n", encoding="ascii")
    return set(roster.read_text().splitlines())


def read_case(photo, mask):
    image = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    truth = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
    try:
        x, truth_grid = preprocess_binary_pair(image, truth, GRID)
    except ValueError as error:
        raise ValueError(f"Invalid pair: {photo}, {mask}: {error}") from error
    return torch.from_numpy(x).unsqueeze(0), truth_grid


def run(splits, cache, fetch, refresh, threads):
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    download(f"{MODEL}/resolve/{REV}/real_only/best.pt", WEIGHT)
    if hash_file(WEIGHT) != HASH:
        raise ValueError("Weight SHA-256 mismatch")
    train = training_ids(cache)
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Segformer(encoder_name="mit_b2", encoder_weights=None, in_channels=3, classes=1)
    checkpoint = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("model."): v for k, v in checkpoint["model"].items()}, strict=True)
    model.to(device).eval()
    rows = []
    seen = set()
    for split in splits:
        photos, masks = paths_for(split, cache, fetch)
        if set(photos) & (seen | train):
            raise ValueError("Official split ID overlap detected")
        seen.update(photos)
        for idx, (case, photo) in enumerate(sorted(photos.items()), 1):
            mask = masks[case]
            with Image.open(photo) as im, Image.open(mask) as gt:
                width, height = im.size
                if im.size != gt.size:
                    raise ValueError(f"Original dimensions differ: {case}")
            fingerprint = "|".join([PROTOCOL] + [str(value) for p in (photo, mask)
                              for value in (p.stat().st_size, p.stat().st_mtime_ns)])
            dest = MAP_DIR / (case + ".npz")
            cached = False
            if dest.is_file() and not refresh:
                with np.load(dest, allow_pickle=False) as result:
                    cached = str(result["fingerprint"]) == fingerprint
            if not cached:
                x, truth = read_case(photo, mask)
                with torch.inference_mode():
                    prob = model(x.to(device)).sigmoid()[0, 0].cpu().numpy()
                if prob.shape != truth.shape or not np.isfinite(prob).all():
                    raise ValueError(f"Invalid output: {case}")
                part = dest.with_suffix(".part")
                with part.open("wb") as handle:
                    np.savez_compressed(handle, prob=prob, mask=truth, fingerprint=fingerprint)
                os.replace(part, dest)
            rows.append(dict(id=case, split=split, image=str(photo), mask=str(mask),
                             width=width, height=height, grid_width=GRID, grid_height=GRID))
            if idx % 25 == 0:
                print(f"{split} {idx}/{len(photos)}", flush=True)
        temp = OUT / "cases.csv.tmp"
        with temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(OUT / "cases.csv")
        audit = dict(official_training_ids=len(train), processed=len(rows),
                     duplicate_official_ids=len(rows)-len(seen), training_id_overlap=len(seen & train),
                     split_counts={s: sum(row["split"] == s for row in rows) for s in splits},
                     device=device, model_sha256=HASH, epoch=checkpoint["epoch"], checkpoint_type=checkpoint["which"],
                     score_grid=[GRID,GRID], unit="2D image area", strict_state_dict=True)
        (OUT / "inference_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=list(COUNTS), default=list(COUNTS))
    parser.add_argument("--cache", type=Path, default=DATA_ROOT / "cache" / "isic")
    parser.add_argument("--fetch", action="store_true", help="Download missing official split archives")
    parser.add_argument("--refresh", action="store_true", help="Regenerate cached maps")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.splits, args.cache.resolve(), args.fetch, args.refresh, args.threads)

"""Replay a frozen checkpoint on one fixed final-test case per dataset and check saved scores."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from monai.networks.nets import SegResNet
from monai.transforms import NormalizeIntensity

from lesion_crc.inference import brats, isic, ph2
from lesion_crc.utils.paths import DATA_ROOT, RESULTS_ROOT


def score_comparison(fresh, saved, mask, folder, case):
    if fresh.shape != saved.shape or saved.shape != mask.shape:
        raise AssertionError(f"Map shape mismatch on {case}")
    delta = np.abs(fresh - saved)
    stored_binary = saved >= 0.5
    mask = mask.astype(bool)
    rows = pd.read_csv(folder / "case_metrics.csv")
    expected = rows.loc[(rows.id == case) & (rows.method == "Fixed 0.5")].iloc[0]
    fnr = 100 * ((~stored_binary) & mask).sum() / mask.sum()
    fpr = 100 * (stored_binary & (~mask)).sum() / (~mask).sum()
    np.testing.assert_allclose([fnr, fpr], [expected.miss_pct, expected.extra_background_pct],
                               rtol=0, atol=1e-10)
    return dict(case=case, max_abs_diff=float(delta.max()), mean_abs_diff=float(delta.mean()),
                threshold_disagreements=int(((fresh >= 0.5) != stored_binary).sum()),
                elements=int(mask.size), saved_fnr_pct=float(fnr), saved_fpr_pct=float(fpr))


def replay_skin(dataset):
    folder = RESULTS_ROOT / dataset
    roles = pd.read_csv(folder / "roles.csv")
    cases = pd.read_csv(folder / "cases.csv").set_index("id")
    case = sorted(roles.id[roles.role == "final test"])[0]
    photo, label = (Path(cases.at[case, key]) for key in ("image", "mask"))
    weight_hash = isic.hash_file(isic.WEIGHT)
    assert weight_hash == isic.HASH
    model = smp.Segformer(encoder_name="mit_b2", encoder_weights=None, in_channels=3, classes=1)
    weights = torch.load(isic.WEIGHT, weights_only=True, map_location="cpu")["model"]
    model.load_state_dict({k.removeprefix("model."): v for k, v in weights.items()}, strict=True)
    device = "cuda" if dataset == "ph2" and torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    x, mask = isic.read_case(photo, label)
    with torch.inference_mode(), torch.autocast("cuda", enabled=device == "cuda"):
        prob = model(x.to(device)).sigmoid()[0, 0].float().cpu().numpy()
    mapdir = isic.MAP_DIR if dataset == "isic" else ph2.MAP_DIR
    with np.load(mapdir / f"{case}.npz") as saved:
        np.testing.assert_array_equal(mask, saved["mask"])
        check = score_comparison(prob, saved["prob"], mask, folder, case)
    return {**check, "device": device, "weight_sha256": weight_hash}


def replay_brats():
    folder = RESULTS_ROOT / "brats_unseen"
    roles = pd.read_csv(folder / "roles.csv")
    case = sorted(roles.id[roles.role == "final test"])[0]
    cases = pd.read_csv(folder / "cases.csv").set_index("id")
    volume_dir = next(p for p in (DATA_ROOT / "brats2020").rglob(case) if p.is_dir())
    paths = {mod: next(volume_dir.glob(f"*_{mod}.nii*")) for mod in ("t1ce","t1","t2","flair","seg")}
    nii = {mod: nib.load(path) for mod, path in paths.items()}
    for image in nii.values():
        np.testing.assert_allclose(image.affine, nii["seg"].affine, atol=1e-5)
    imgs = np.stack([nii[m].get_fdata(dtype=np.float32) for m in ("t1ce", "t1", "t2", "flair")])
    truth = np.asarray(nii["seg"].dataobj)
    x = NormalizeIntensity(nonzero=True, channel_wise=True)(imgs).unsqueeze(0)
    net = SegResNet(blocks_down=[1,2,2,4], blocks_up=[1,1,1], init_filters=16,
                    in_channels=4, out_channels=3, dropout_prob=0.2)
    model_hash = brats.hash_file(brats.MODEL_PATH)
    assert model_hash == brats.MODEL_HASH
    net.load_state_dict(torch.load(brats.MODEL_PATH, map_location="cpu", weights_only=True), strict=True)
    prob, device = brats.predict_volume(net.eval(), x, "cpu")
    result = {"weight_sha256": model_hash, "device": device}
    with np.load(cases.at[case, "probability_cache"]) as cached:
        for region, fresh, mask, source in [
            ("wt", np.max(prob, axis=0), truth > 0, folder),
            ("tc", np.maximum(prob[0], prob[2]), (truth == 1) | (truth == 4), RESULTS_ROOT/"brats_tc"),
        ]:
            saved = cached["prob_" + region]
            np.testing.assert_array_equal(saved >= 0.5, cached["pred_" + region])
            result[region] = score_comparison(fresh, saved, mask, source, case)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["isic", "ph2", "brats"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = replay_brats() if args.dataset == "brats" else replay_skin(args.dataset)
    print(json.dumps(result, indent=2))

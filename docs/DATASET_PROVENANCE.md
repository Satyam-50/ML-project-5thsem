# Dataset and model provenance

Large images, weights, and prediction caches are kept under `D:\cs1503-data`; they are not redistributed with this repository. For exact local file hashes and original-to-D: copy verification, see `D:\cs1503-data\relocation_manifest.json`.

## ISIC 2018 Task 1

- Evaluation cohort: official validation (100 pairs) and test (1,000 pairs), with 2,594 model-training IDs in the official training cohort. The frozen model card identifies the ISIC 2018 Task 1 training dataset.
- Model: SegFormer-B2 / MiT-B2, `mokshhere/skin-lesion-segformer-gate2`, revision `19ca826598cb59a6ac5b18b6a5636ba9298851b5`; checkpoint SHA-256 `d5a92fa31296a4f7c32e87cdf84683119d07dc64410253103bfa285aacb93f87`. The [pinned model card](https://huggingface.co/mokshhere/skin-lesion-segformer-gate2/tree/19ca826598cb59a6ac5b18b6a5636ba9298851b5) identifies the ISIC training cohort.
- The existing inference audit reports 1,100 evaluated images and no official training-ID intersection. Maps are 512×512; risk measures 2D image area, not physical tumour volume.
- Metadata records 299 ISIC test images with explicit attribution to the Department of Dermatology, Medical University of Vienna. The remaining 701 attribution labels are not treated as verified hospitals.
- The [ISIC Archive terms](https://raw.githubusercontent.com/ImageMarkup/isic-archive/master/isic-archive-gui/src/Legal/legal/terms_of_use.html) specify image-specific CC0, CC-BY, or CC-BY-NC contributor licenses, with annotations inheriting the image license. Case-level images and segmentation overlays are therefore omitted from the final package pending verification of each image's license.
- Audits: `results/isic/inference_audit.json`, `results/isic/protocol.json`, and `results/isic/official_training_ids.txt`.

## PH² dermoscopy

- Cohort: 200 paired dermoscopic images and expert lesion masks, attributed in the original PH² publication to the Dermatology Service at Hospital Pedro Hispano, Matosinhos, Portugal.
- Original publication: T. Mendonça et al., “PH²—A dermoscopic image database for research and benchmarking,” 35th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC), 2013, DOI `10.1109/EMBC.2013.6610779`.
- Accessed archive: Zenodo record `10.5281/zenodo.17498821`, `PH2.zip`, 424,765,398 bytes, MD5 `a37f6a83c777ca861f055fdf49757991`. The project code can retrieve the archive from Zenodo when it is absent.
- Usage terms accompanying the PH² dataset state research/educational use only; redistribution and commercial use are not allowed. The archive is therefore excluded from the submission.
- Frozen model: the same SegFormer checkpoint above; its card reports training on 2,594 ISIC 2018 Task 1 images. No fine-tuning or threshold calibration uses PH². Exact decoded-pixel and 64-bit perceptual-hash screens found zero matches among the 2,594 training images and zero among the 1,100 ISIC evaluation images (including zero candidates at Hamming distance ≤4). This is a screening result, not proof against all transformed or unobserved duplicates. The 11.17 GB official ISIC training image archive is stored on D: solely for this audit and is not included in the repository.
- Probability maps use a 512×512 grid and are cached outside the project. Audit outputs: `results/ph2/inference_audit.json`, `results/ph2/independence_audit.json` (after completion).

## BraTS 2020

- Data: authorized local `BRATS-2020.zip`, extracted under `D:\cs1503-data\brats2020`. The original archive URL and checksum were not captured; do not redistribute the archive.
- Eligibility: 368 labelled subjects have all four MRI modalities and a segmentation file. All cases with a `BraTS_2018_subject_ID` mapping are excluded; the 83 unmapped labelled cases are the only evaluated BraTS cohort. This conservative rule does not prove that the bundle has no other training overlap.
- Model: frozen [MONAI BraTS MRI SegResNet bundle](https://github.com/Project-MONAI/model-zoo/tree/dev/models/brats_mri_segmentation), checkpoint SHA-256 `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae`. The upstream bundle documentation identifies BraTS 2018 as the training dataset, but the exact checkpoint training IDs are unavailable.
- Whole tumour is the union of all three sigmoid channels; tumour core is the union of label-1 and label-4 channels. Scores are not calibrated posterior probabilities. The WT/TC analyses are two regions from one dataset, not two independent datasets.
- Audits and case manifests are under `results/brats_unseen` and `results/brats_tc`; original BraTS-2018 training-fold IDs are unavailable.

## MSD Task07 Pancreas (audit only)

- The local MONAI DiNTS checkpoint targets Task07_Pancreas, and its exact training case IDs are unavailable. Labelled Task07 training cases cannot be treated as an independent test cohort.
- The previous Task07 archive and model are preserved on D: for provenance, but no pancreas CRC result is reported. PH² replaces it as the third dataset.

# Lesion Segmentation Conformal Risk Control

Post-hoc risk-control experiments on frozen medical image segmentation models. The repository keeps source code, notebooks, experiment outputs, and the manuscript separate. Dataset archives, pretrained weights, and prediction caches live outside the repository under `D:\cs1503-data` by default.

## Project layout

```text
configs/                 Experiment and model-bundle configuration
docs/                    Dataset provenance and project status
paper/                   IEEEtran source and compiled manuscript
results/{isic,brats*,ph2,hospital_shift}/
scripts/                 Notebook builders and submission helpers
FINAL_SUBMISSION/        Curated source, sanitized notebooks, results, figures, and paper
FINAL_SUBMISSION/notebooks/{isic,brats,ph2}/
VIVA_PREPARATION.md      Beginner-friendly viva notes and 30 answers
src/lesion_crc/
  crc/                   Global, size-wise, weighted, and volumetric CRC
  data/                  Dataset preprocessing and independence audits
  evaluation/            Cohort and site-shift evaluations
  inference/             Frozen-model inference entry points
  utils/                 Shared paths and helpers
  visualization/         Segmentation visualization helpers
```

PH², ISIC, BraTS, model weights, and prediction caches are not bundled. PH² is research/education-only and may not be redistributed. See [dataset provenance](docs/DATASET_PROVENANCE.md), [final status](FINAL_STATUS.md), and the curated [final submission](FINAL_SUBMISSION/) before interpreting results.

## Environment and paths

Use Python 3.10 or newer. Install the project and requirements in a virtual environment:

```powershell
python -m pip install -e .
```

For GPU inference, install a PyTorch build compatible with the local NVIDIA driver, then verify `torch.cuda.is_available()`. Set `LESION_CRC_DATA_ROOT` to change the external data directory. On this workstation the validated root is `D:\cs1503-data`; the PH² inference used the RTX 3050 with CUDA.

Expected external layout:

```text
D:\cs1503-data\
  datasets\isic\
  ph2\PH2.zip
  models\{isic,brats,pancreas}\
  predictions\{isic,ph2,brats}\
```

The scripts use the existing checkpoints and per-case prediction caches. They resume valid caches and should not be run with `--refresh` unless regeneration is intended.

## Reproduce analyses

Run notebooks from the project root or their own directory. The notebooks locate the root by `pyproject.toml` and load source from `src`.

```powershell
# Post-hoc CRC on existing ISIC maps
python -m lesion_crc.crc.experiment .\results\isic --repeats 1000

# PH² download (if needed), frozen-model inference (valid caches are reused), and CRC
python -m lesion_crc.inference.ph2
python -m lesion_crc.crc.experiment .\results\ph2 --repeats 1000

# Named-institution cross-site comparison (200 overlapping splits per direction)
python -m lesion_crc.evaluation.hospital_shift --repeats 200

# Focused unit tests
python -m unittest discover -s .\tests -v
```

The PH² inference module downloads its source archive from the cited Zenodo record when absent, verifies its size and MD5, and stores it under the external data root. Use remains subject to the original research/education-only terms. The PH²/model-training overlap audit screened all 2,594 official ISIC training images and 1,100 ISIC evaluation images: it found no exact decoded-pixel matches and no 64-bit pHash candidates at Hamming distance ≤4. This screening supports, but cannot prove, image-level independence.

BraTS and ISIC inference/CRC outputs are preserved. Do not rerun inference merely to reproduce an already generated result. The BraTS checkpoint training fold is not fully disclosed; its 83-case cohort excludes all mapped BraTS 2018 cases, and this conservative exclusion is not proof of no other overlap.

The paper source uses the official IEEEtran conference class in [paper/main.tex](paper/main.tex); compile instructions are in [paper/README.md](paper/README.md). Author names and affiliations were not supplied, so the manuscript marks that field rather than inventing it.

## Streamlit research demonstration

The local dashboard reuses frozen checkpoints, calibration records, and cached predictions; it does not retrain models or rerun completed experiments. From Windows, launch [run_app.bat](run_app.bat), or follow [HOW_TO_RUN.md](HOW_TO_RUN.md). Uploaded dermoscopy images and BraTS NIfTI volumes are processed locally with CUDA when available and CPU fallback. The app compares Fixed 0.5, Global CRC, and Size-wise CRC, and exposes completed research tables, figures, and the paper. It is not a clinical diagnostic tool.

## Interpretation

Global CRC offers a finite-sample marginal expected-risk guarantee only under exchangeability and bounded monotone loss. Size-wise CRC applies the argument within prediction-time-defined strata; small strata may trigger the full-mask fallback. Repeated random splits overlap and their quantiles are descriptive, not confidence intervals. The cross-institution weighted analysis estimates and clips density ratios, so it is exploratory and has no exact weighted-CRC guarantee.

## Remaining requirement completion, 2026-12-04

- Completed the weighted-CRC perturbation derivation in paper/main.tex. With independent weight fitting, covariate shift, bounded losses and clipped positive weights v, target risk is bounded by alpha + TV(Q,Q_v), hence by alpha + E_P|w-v|. Clipping adds lower/upper tail bias. Conditional label shift adds conditional total variation. These bounds require valid error budgets; none is measured for the existing hospital experiment.
- Added results/size_cost with 14,800 cache-based evaluations, 148 aggregate settings and a 12-panel graph. Four risk tolerances and nested calibration subsets were evaluated with 100 overlapping subsamples and fixed final tests. No new inference or model training was performed.
- scripts/analyze_size_cost.py reproduces the new analysis. Existing size-group definitions and cohort limitations are retained.
- PH² is the replacement for MSD Pancreas because exact checkpoint training membership and an independent labelled pancreas cohort could not be verified. PH² falls outside the original PDF options. Professor approval is unknown and has not been assumed.
- The dashboard Research results page includes the cost graph, downloadable table and weighted-error explanation.

Viva clarification: increasing alpha relaxes the risk constraint and reduces mask area for a fixed calibration set. More calibration cases reduce the correction, but observed area need not decrease monotonically because new cases change empirical risk. If n_k < 1/alpha - 1, the corrected rule requires the full-mask fallback. Overlapping subsample ranges are descriptive and provide no independent-replicate confidence interval.

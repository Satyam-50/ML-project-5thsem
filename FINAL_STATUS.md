# Final status and progress checklist

Last updated 2026-12-04. This checklist reports verified work, not planned or placeholder outputs. The original assignment is [Project 1 (About this project).pdf](<docs/Project 1 (About this project).pdf>).

## Completed and verified

- [x] Preserved the existing ISIC and BraTS inference maps, CRC outputs, 1,000-resplit CSVs, figures, and notebooks; no old inference was repeated.
- [x] Selected PH² as the third cohort and verified 200 paired images/masks, Zenodo archive size/MD5, model revision and weight hash. Compared all 200 cases against 2,594 ISIC training images and 1,100 evaluation images: zero exact decoded-pixel matches and zero pHash candidates at Hamming distance ≤4. This screening does not rule out all transformed duplicates.
- [x] Completed frozen SegFormer inference for all 200 PH² cases on the RTX 3050 with CUDA. Resumable per-case probability maps live at `D:\cs1503-data\predictions\ph2\maps`.
- [x] Ran PH² Global CRC, Size-wise CRC, Fixed 0.5, Temperature, Learn-then-Test, and Per-image Platt; completed 1,000 random resplits and wrote CSV results.
- [x] Executed 200 repeated cross-institution splits in both directions for the 299 explicitly Vienna-attributed ISIC test cases and 200 PH² cases. Global CRC, Size-wise CRC, estimated weighted CRC, and weighted Size-wise CRC were compared with Fixed 0.5. Weighted results are exploratory because density ratios are estimated and clipped.
- [x] Kept ISIC `Anonymous` attribution labels out of the verified hospital comparison. The ISIC attribution-proxy analysis remains labelled as a proxy.
- [x] Relocated ISIC validation/test images, masks, model weights, and the 1,100-map cache to D:. Per-file SHA-256 checks matched before the redundant C: copies were removed; `results/isic/cache_paths.json` points to the external cache.
- [x] Reorganized Python code under `src/lesion_crc/{crc,data,evaluation,inference,utils,visualization}`, builders under `scripts/`, notebooks by dataset, and model configuration under `configs/`.
- [x] Added an installable `src/` package, shared 2D preprocessing/overlay helpers, and focused unit tests. Editable package installation and all three unit tests passed.
- [x] Detected the NVIDIA RTX 3050 and installed a CUDA-enabled PyTorch 2.9.1 environment on D:. Verified CUDA availability and a GPU matrix operation.
- [x] Created `VIVA_PREPARATION.md` with project explanations and 30 beginner-friendly questions and answers.
- [x] Replaced the legacy paper with editable IEEEtran LaTeX and bibliography, proved the CRC theorem and size-stratum lemma, added all baselines, 1,000-resplit analysis, site-shift results, PH² calibration diagnostics, and risk-target sensitivity. The final source and submission PDF compile to exactly eight pages.
- [x] Completed and schema-validated the PH² notebook, then executed it in a clean `lesion-crc-cuda` kernel; it reused existing inference and experiment outputs.
- [x] Generated aggregate resplit, finite-sample-correction, and named-site shift figures from existing results.

## Final verification

- [x] Rebuilt the updated paper; verified eight pages, resolved bibliography entries, and all referenced figures.
- [x] Assembled `FINAL_SUBMISSION/` with 96 files; verified required deliverables and no dataset/model/cache file extensions.
- [x] Compared the completed work and limitations against the original problem statement.

## Current PH² fixed-holdout result

The fixed, seeded PH² holdout contains 50 test cases. Observed missed lesion area was 0.64% for Fixed 0.5, 2.12% for Global CRC, 1.25% for Size-wise CRC, 0.07% for Learn-then-Test, and 3.18% for Per-image Platt. These are empirical observations on the held-out cases, not CRC guarantees. PH² 1,000-resplit metrics are in `results/ph2/resplit_summary.csv`.

## Hospital-shift result interpretation

Each direction used 35% of each named-site cohort for unlabeled domain fitting and the remaining cases for source calibration/target evaluation. Per split, source calibration/target test sizes were 130/194 for Pedro Hispano → Vienna and 194/130 for Vienna → Pedro Hispano. Two hundred overlapping splits were run per direction. The repeated-split quantiles are descriptive, not confidence intervals. The estimated/clipped weighted methods have no exact weighted-CRC guarantee. BraTS site-shift groups did not meet the prespecified minimum size.

## Guarantee and reporting limits

The theorem concerns expected marginal risk under exchangeability for a threshold selected by the finite-sample correction. Test-set means are empirical; repeated-split quantiles are not independent-sample confidence intervals. Size strata use prediction-time information; small calibration groups may trigger the full-mask fallback. BraTS WT and TC are two regions within one dataset, not separate independent datasets.

## Requirement-by-requirement conclusion

- CRC theorem and size-stratum lemma with proofs: completed.
- Three evaluated datasets without retraining: ISIC 2018, PH², and BraTS 2020; BraTS regions are not counted as separate datasets.
- Covariate-shift/hospital analysis: completed as a named-institution cross-cohort comparison; institution is confounded with dataset, and estimated-weight procedures have no exact guarantee.
- Baselines, lesion-size diagnostics, predicted-area cost, and 1,000 resplits: completed and reported.
- Pancreas: not evaluated because checkpoint training IDs and an independent labelled cohort could not be verified.
- Remaining scientific limitations: exact BraTS checkpoint training IDs are unknown; PH² hash screening cannot exclude every transformed duplicate; author details were not supplied; case-level images/overlays are omitted from the distributable package due dataset terms.

## Remaining requirement completion, 2026-12-04

- Completed the weighted-CRC perturbation derivation in paper/main.tex. With independent weight fitting, covariate shift, bounded losses and clipped positive weights v, target risk is bounded by alpha + TV(Q,Q_v), hence by alpha + E_P|w-v|. Clipping adds lower/upper tail bias. Conditional label shift adds conditional total variation. These bounds require valid error budgets; none is measured for the existing hospital experiment.
- Added results/size_cost with 14,800 cache-based evaluations, 148 aggregate settings and a 12-panel graph. Four risk tolerances and nested calibration subsets were evaluated with 100 overlapping subsamples and fixed final tests. No new inference or model training was performed.
- scripts/analyze_size_cost.py reproduces the new analysis. Existing size-group definitions and cohort limitations are retained.
- PH² is the replacement for MSD Pancreas because exact checkpoint training membership and an independent labelled pancreas cohort could not be verified. PH² falls outside the original PDF options. Professor approval is unknown and has not been assumed.
- The dashboard Research results page includes the cost graph, downloadable table and weighted-error explanation.

Viva clarification: increasing alpha relaxes the risk constraint and reduces mask area for a fixed calibration set. More calibration cases reduce the correction, but observed area need not decrease monotonically because new cases change empirical risk. If n_k < 1/alpha - 1, the corrected rule requires the full-mask fallback. Overlapping subsample ranges are descriptive and provide no independent-replicate confidence interval.

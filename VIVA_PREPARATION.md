# Viva Preparation: Conformal Risk Control for Lesion Segmentation

## Project in simple words

This project takes segmentation probability maps from already-trained medical image models and chooses a threshold using labelled calibration examples. The goal is to limit the expected fraction of lesion pixels or voxels that a new mask misses, without retraining the model. We compare one threshold for everyone (Global CRC) with separate thresholds for groups defined by the model's predicted lesion size (Size-wise CRC).

### Important terms

- **Lesion segmentation:** marking which pixels or voxels belong to a lesion.
- **Probability/score map:** a model's score for each pixel or voxel. It is treated as a score; it is not assumed to be a clinically calibrated probability.
- **Calibration data:** labelled examples used to choose a post-processing threshold. They are separate from the final test cases.
- **Conformal Risk Control (CRC):** a finite-sample method for choosing a prediction rule so that its expected bounded risk is at most a target, provided the examples are exchangeable and the loss is bounded and monotone.
- **Missed-lesion loss:** for one case, the fraction of labelled lesion area not included in the predicted mask.
- **Global CRC:** one threshold is calibrated using all calibration cases.
- **Size-wise CRC:** one threshold is calibrated per prediction-time size-proxy group. It does not guarantee risk conditional on the true lesion size.
- **Full-mask fallback:** when a stratum has too few calibration cases to choose a useful threshold, the method predicts the whole image/volume. This avoids missed lesion area but can produce extreme over-segmentation.

## Complete workflow

1. Keep each segmentation network frozen and reuse its existing weights and prediction maps.
2. Verify dataset, model, and image-level provenance before making an independence claim.
3. Keep baseline-tuning, CRC-calibration, and final-test examples separate.
4. Form nested masks by thresholding the score map on a fixed grid.
5. Select Global CRC and Size-wise CRC thresholds with the finite-sample correction.
6. Compare against Fixed 0.5, Temperature, Learn-then-Test, and per-image Platt baselines.
7. Report missed lesion area together with extra-background fraction and predicted-area ratio.
8. Repeat the analysis on 1,000 seeded, overlapping random splits. Treat these summaries as descriptive, not confidence intervals.
9. Run a separate cross-institution, cross-dataset analysis. Keep estimated-weight results exploratory.

## Main contributions

- A reproducible comparison of Global CRC, Size-wise CRC, and four established threshold baselines on frozen segmentation models, without retraining.
- A finite-sample marginal-risk theorem and a within-prediction-stratum lemma, with assumptions stated explicitly.
- A joint report of missed-lesion risk and over-segmentation cost, including the full-mask fallback when strata are too small.
- A 1,000-resplit stability analysis and a named-institution cross-cohort experiment that does not treat anonymous labels as verified hospitals.
- A reorganized, testable codebase with dataset notebooks, provenance records, and reproducible result tables.

## Datasets and frozen models

- **ISIC 2018 Task 1:** dermoscopic images and lesion masks. The frozen SegFormer-B2 checkpoint reports training on 2,594 ISIC training images. The evaluated IDs were checked against the official training IDs.
- **PH²:** 200 dermoscopic images with expert masks, attributed to Hospital Pedro Hispano. It uses the same frozen SegFormer model. Exact decoded-pixel and 64-bit perceptual-hash screening found no matches or candidates at Hamming distance ≤4 against 2,594 ISIC training images or 1,100 ISIC evaluation images; this reduces, but cannot eliminate, duplicate risk.
- **BraTS 2020:** 83 eligible labelled MRI cases were used with a frozen MONAI SegResNet. Available BraTS 2018-mapped cases were excluded, but the checkpoint's full training fold is unknown. Whole tumour and tumour core are two regions of one dataset, not two independent datasets.
- **MSD Task07 Pancreas:** kept as audit-only because the local DiNTS checkpoint's exact training IDs are unavailable; its labelled training cases cannot serve as an independent evaluation cohort.

The PH² archive is research/education only and is not included in the project submission. Large data, model weights, and prediction caches are stored outside the repository on D:.

## Verified experimental observations

At target risk \(\alpha=0.05\), the 1,000-resplit means for Global CRC / Size-wise CRC were:

| Cohort | Overall missed lesion area (%) | Small prediction-time proxy (%) | Extra background (%) |
|---|---:|---:|---:|
| ISIC 2018 | 4.91 / 4.69 | 6.21 / 4.56 | 6.08 / 6.42 |
| PH² | 4.20 / 3.19 | 2.93 / 0.00 | 2.53 / 8.45 |
| BraTS whole tumour | 2.41 / 0.00 | 3.56 / 0.00 | 0.38 / 100.00 |
| BraTS tumour core | 2.58 / 0.00 | 2.23 / 0.00 | 0.22 / 100.00 |

The BraTS size-wise and LTT zero-risk observations use full-mask fallbacks in the small calibration strata; the large extra-background fraction makes clear that zero missed area is not a useful segmentation by itself. BraTS WT and TC are one dataset.

The PH² fixed holdout contained 50 test cases. Its observed missed area was 0.64% for Fixed 0.5, 2.12% for Global CRC, 1.25% for Size-wise CRC, 0.07% for LTT, and 3.18% for per-image Platt. The ISIC official-test holdout contained 999 valid cases; Global and Size-wise CRC observed 3.71% and 1.80% missed area. These are test-set observations, not finite-sample guarantee proofs.

For the named-institution cross-dataset analysis, Pedro Hispano-to-Vienna observed mean missed area was 5.35% for Global CRC, 3.97% for Size-wise CRC, and 0.76% for estimated weighted CRC. The corresponding extra-background fractions were 1.46%, 13.13%, and 17.93%. Reverse-direction values were 3.55%, 2.92%, and 2.27% missed area, with 2.83%, 5.29%, and 4.52% extra background. Weighted Size-wise CRC was highly conservative. There were 200 overlapping splits per direction; split quantiles are descriptive. Dataset and institution are confounded, so this is not a causal estimate of a hospital effect.

## Limitations to remember

- The theorem guarantees expected marginal risk under exchangeability; it does not guarantee a maximum loss for every patient.
- The risk is a per-case pixel/voxel fraction, not a physical volume in millilitres or a pooled voxel-weighted population risk.
- Size-wise guarantees use the model's predicted foreground fraction as a proxy. True-size subgroup results are descriptive only.
- Small calibration groups can force full-mask fallback and extreme over-segmentation.
- Positive temperature scaling preserves the 0.5 decision boundary, so its hard-mask results equal Fixed 0.5.
- The PH² overlap screen cannot rule out every transformed duplicate, and the BraTS checkpoint training fold is not fully disclosed.
- The two named sites come from different datasets and acquisition pipelines.
- Estimated/clipped density ratios do not provide an exact weighted-CRC guarantee.
- The system was not evaluated in a clinical workflow and should not be used for diagnosis or treatment.

## 30 probable viva questions and simple answers

1. **What does this project do?**  
   It chooses segmentation thresholds after training so that the expected fraction of missed lesion area can be controlled.

2. **Why did you select this project?**  
   The project brief asks how to make lesion masks safer, especially for small lesions, using post-hoc calibration rather than retraining.

3. **What is lesion segmentation?**  
   It is identifying the lesion boundary by labelling each image pixel or MRI voxel as lesion or background.

4. **What is a segmentation score map?**  
   It is an array of model scores, one for each pixel or voxel, which can be thresholded into a mask.

5. **What is Conformal Risk Control?**  
   CRC uses labelled calibration examples to choose a prediction rule with a finite-sample expected-risk guarantee under stated assumptions.

6. **What is calibration data?**  
   It is labelled data reserved for selecting the threshold. It is not the final test set.

7. **What is the missed-lesion loss here?**  
   It is the proportion of expert-labelled lesion pixels or voxels omitted by the predicted mask for one case.

8. **What does alpha equal to 0.05 mean?**  
   Under the theorem's assumptions, the expected missed-lesion loss on a new exchangeable case is at most 5%.

9. **Does CRC guarantee that every patient's missed area is below 5%?**  
   No. It controls expected marginal risk, not a worst-case bound for every patient.

10. **What is Global CRC?**  
    It selects one threshold using all calibration cases and applies that threshold to future cases.

11. **What is Size-wise CRC?**  
    It calibrates a separate threshold for each group defined by a model-predicted lesion-size proxy.

12. **Does Size-wise CRC guarantee a bound for true small lesions?**  
    Not in this implementation. The guaranteed group is based on a prediction-time proxy; true lesion-size groups are only evaluated after seeing labels.

13. **Why use a finite threshold grid?**  
    It makes the candidate masks nested and allows the finite-sample correction to select a threshold by direct search.

14. **Why is the loss monotone in the threshold?**  
    Raising the threshold removes predicted-positive pixels, so it cannot add pixels that overlap the true lesion.

15. **What is exchangeability?**  
    Informally, it means the calibration and future examples have the same joint distribution and can be reordered without changing that distribution.

16. **What is the finite-sample correction?**  
    It adds one to the calibration loss sum and divides by \(n+1\), accounting for the unseen test example in the CRC argument.

17. **Why might a group predict the full image or volume?**  
    The group may have too few calibration cases for a nontrivial threshold to pass the correction, so the safe fallback is threshold zero.

18. **Is a full mask a good clinical segmentation?**  
    No. It has zero missed lesion area but labels all background as lesion, so it is an intentionally conservative fallback.

19. **What does extra-background fraction measure?**  
    It is the fraction of expert-labelled background that the method incorrectly predicts as lesion.

20. **What does area ratio measure?**  
    It is predicted-positive area divided by expert lesion area; a very large value signals over-segmentation.

21. **Which datasets were studied?**  
    ISIC 2018, PH², and BraTS 2020. BraTS whole tumour and tumour core are two regions of one dataset.

22. **Which pretrained model was used for dermoscopy?**  
    A frozen SegFormer-B2 checkpoint whose model card reports training on 2,594 ISIC images; no model retraining was performed.

23. **How did we check that PH² images were not in model training?**  
    We compared decoded-image and perceptual hashes against all 2,594 ISIC training images and found no exact match or close candidate; no screen proves every possible transformed image absent.

24. **Why was Pancreas not used as the independent third dataset?**  
    The local checkpoint's exact training IDs were unavailable, and the labelled training cohort could overlap with model training.

25. **Why run 1,000 random resplits?**  
    They show how results vary under repeated calibration/evaluation partitions, but the splits overlap and are not 1,000 independent trials.

26. **Why did Temperature and Fixed 0.5 have the same hard-mask results?**  
    Positive temperature scaling changes score calibration but preserves which scores are above 0.5.

27. **What is Learn-then-Test?**  
    It tests candidate thresholds using a multiple-testing procedure to control a risk criterion; it can be conservative with limited calibration data.

28. **How was hospital/site shift studied?**  
    We compared the named Hospital Pedro Hispano PH² cohort with explicitly Vienna-attributed ISIC cases in both directions.

29. **Are the weighted CRC results guaranteed?**  
    No. The density ratios were estimated by a domain classifier and clipped, so these results are exploratory rather than exact weighted-CRC guarantees.

30. **What is the main conclusion and a key limitation?**  
    Risk should be reported together with segmentation cost, because small-group CRC can become a full mask. Independence and shift assumptions, especially the PH² overlap audit and BraTS checkpoint provenance, limit the claims.

## Remaining requirement completion, 2026-12-04

- Completed the weighted-CRC perturbation derivation in paper/main.tex. With independent weight fitting, covariate shift, bounded losses and clipped positive weights v, target risk is bounded by alpha + TV(Q,Q_v), hence by alpha + E_P|w-v|. Clipping adds lower/upper tail bias. Conditional label shift adds conditional total variation. These bounds require valid error budgets; none is measured for the existing hospital experiment.
- Added results/size_cost with 14,800 cache-based evaluations, 148 aggregate settings and a 12-panel graph. Four risk tolerances and nested calibration subsets were evaluated with 100 overlapping subsamples and fixed final tests. No new inference or model training was performed.
- scripts/analyze_size_cost.py reproduces the new analysis. Existing size-group definitions and cohort limitations are retained.
- PH² is the replacement for MSD Pancreas because exact checkpoint training membership and an independent labelled pancreas cohort could not be verified. PH² falls outside the original PDF options. Professor approval is unknown and has not been assumed.
- The dashboard Research results page includes the cost graph, downloadable table and weighted-error explanation.

Viva clarification: increasing alpha relaxes the risk constraint and reduces mask area for a fixed calibration set. More calibration cases reduce the correction, but observed area need not decrease monotonically because new cases change empirical risk. If n_k < 1/alpha - 1, the corrected rule requires the full-mask fallback. Overlapping subsample ranges are descriptive and provide no independent-replicate confidence interval.

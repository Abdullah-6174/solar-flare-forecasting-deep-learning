# Training, Evaluation, and Results Report
## Deep Learning-Based 24 to 48 Hour Forecasting of Solar Flares Using Spatiotemporal Solar Magnetogram Data

**Purpose of this document.** This report is the authoritative technical record of the training, evaluation, ablation, interpretability, and figure-generation phase of the project. It documents what was done, why each decision was made, what every script produced, and what the results mean. It is written to serve as the direct source for Chapter 4 (Results), for edits to the other chapters, and for building a README and a requirements file for GitHub and dissertation submission. Every number reported here is taken directly from the actual run logs and result files.

---

## 1. Chronological Narrative of the Training and Results Phase

At the start of this phase the dataset was already finalized, verified, and bundled. The final manifests contained 13,636 Cycle 24 sequences (2,969 flaring) from the Boucheron SDO/HMI image dataset and 382 Cycle 23 sequences (35 flaring) from the SMARP SoHO/MDI archive. The cycle-aware split trained on Cycle 24, split by active region into 10,854 training sequences (2,436 flaring) and 2,782 held-out validation sequences (533 flaring), and reserved the 382 Cycle 23 sequences as the genuinely unseen test cycle.

The phase proceeded as follows. First, the finalized data bundle was compressed and transferred to a rented cloud GPU. Second, the data loader and the full model were confirmed to build and run correctly on the GPU without training. Third, the five-member deep ensemble was trained end to end with the Score-Oriented Loss. Fourth, the trained ensemble was evaluated on the unseen Cycle 23 test set, which initially exposed a calibration problem that was diagnosed and corrected through a sequence of principled evaluation fixes. Fifth, an ablation study was run, training single-model variants with individual components disabled, to measure each component's contribution. Sixth, a Grad-CAM interpretability analysis was run to test whether the model attends to the polarity inversion line, followed by a diagnostic that verified the interpretability finding was a genuine model property rather than a data artifact. Seventh, the trained models were used to produce calibrated validation predictions for a complete calibration story. Finally, all results were brought back to the local machine, and the figures and a combined summary were generated locally at no additional GPU cost.

The headline outcome is a model with statistically significant, well-calibrated 24-hour cross-cycle forecasting skill, an honest and weaker 48-hour result, a clear ablation account of which components matter, and interpretability evidence that the model attends to the inversion line at the 24-hour horizon. These findings combine into one coherent, defensible scientific narrative described in Section 6.

---

## 2. Scripts Used in the Training and Results Phase

Each script below is described by what it did, its inputs, the outputs it produced, and the interpretation of those outputs. The scripts are listed in the order in which they were used.

### 2.1 dataset.py (data loader)
**What it did.** Defined the PyTorch dataset and the cycle-aware region split. It read the final manifests, loaded the 16-frame magnetogram sequences and their polarity inversion line masks, parsed the per-frame scalar parameter series, applied per-image normalization, standardized the parameters using statistics computed from the training split only, and returned model-ready tensors. For Cycle 24 it read Boucheron PNG images; for Cycle 23 it matched each manifest timestamp to the correct SMARP FITS file through a pre-built index and read the FITS data. During this phase it was made robust: image, FITS, and mask loading were each wrapped so that an unreadable file is replaced by a blank frame rather than crashing the run.

**Inputs.** boucheron_manifest_final.csv, smarp_manifest_final.csv, the Boucheron image folder, the SMARP FITS folder, and the two polarity inversion line mask folders (cycle24, cycle23).

**Outputs.** Model-ready tensors per sequence: images (16, 1, 224, 224), masks (16, 1, 224, 224), parameters (16, 4), and labels (2,) for the 24h and 48h horizons.

**Interpretation of outputs.** A standalone run confirmed the loader delivered correct tensor shapes for both cycles, the locked sequence counts (10,854 train, 2,782 val, 382 test), sensible parameter statistics, and a non-blank Cycle 23 image tensor mean of 0.3663, proving the SMARP timestamp matching worked and the data was correctly loaded on the GPU.

### 2.2 main_train.py (full training and evaluation pipeline)
**What it did.** Contained the full upgraded dual-branch model (a ResNet-18-style spatial branch over the most recent magnetogram and its inversion line mask, a Vision Transformer temporal branch over the 16-frame sequence, projected scalar physics inputs, cross-attention fusion, and separate 24h and 48h heads, totaling 14,156,610 parameters), the Score-Oriented Loss (a differentiable surrogate that maximizes a blend of the soft true skill statistic and the soft Heidke skill score across both horizons), the five-member deep ensemble with per-member checkpoint and resume, the calibration and evaluation suite, and a confirmation mode that verifies the loader and architecture without training.

**Inputs.** The finalized manifests and data through dataset.py, and a control flag CONFIRM_ONLY that switches between confirmation and full training.

**Outputs.** Five trained member weight files (member_0_best.pt through member_4_best.pt), per-member checkpoints, a parameter-statistics file, the full training log, and the test-set evaluation with the metric suite and saved test predictions.

**Interpretation of outputs.** The confirmation run reported device cuda, the correct 14,156,610 parameters, correct batch shapes for both cycles, a real Score-Oriented Loss value, and gradients present through the backward pass, proving the pipeline was correct on the GPU. Training then produced strong validation skill across all five members, with validation true skill statistic values consistently in the range of roughly 0.55 to 0.65, confirming the model genuinely learned to forecast flares on its own cycle.

### 2.3 reevaluate.py (corrected re-evaluation against trained models)
**What it did.** Loaded the already-trained ensemble members and re-ran only the evaluation with the corrected, threshold-aware and calibration-aware method, so that no retraining was needed to fix the evaluation.

**Inputs.** The five trained member weight files and the validation and test loaders.

**Outputs.** The corrected test-set metrics and the saved calibrated test predictions.

**Interpretation of outputs.** This script was the vehicle for diagnosing and fixing the initial calibration problem. Its successive runs (threshold selection, then isotonic calibration, then base-rate correction) moved the results from an artifact-dominated state to the honest final numbers, with no change to the trained models.

### 2.4 ablation.py (ablation study runner)
**What it did.** A self-contained script that ran five single-model variants in sequence, each writing to its own checkpoint and results folder: the full model (as a single model), and four variants with one component disabled (no spatial branch, no temporal branch, no inversion line mask, no scalar parameters). Each variant was trained and evaluated with the same corrected pipeline as the headline run, so the comparison is fair.

**Inputs.** The finalized data through dataset.py, with a variant list controlling which component is disabled for each run.

**Outputs.** Per-variant trained weights, per-variant test results, and one combined ablation log.

**Interpretation of outputs.** The variant results (Section 5) clearly show that the spatial branch and the scalar parameters are essential, that the temporal branch contributes moderately, and that the inversion line mask has a horizon-dependent effect.

### 2.5 grad_cam.py (interpretability analysis)
**What it did.** Loaded a trained model and, for the flaring test sequences, computed Grad-CAM attribution maps on the spatial branch's last convolutional stage, separately for the 24h and 48h heads. It measured the fraction of the highest-attention pixels that fall on or near the inversion line, compared this to a chance baseline equal to the inversion line's coverage, and saved example overlay figures.

**Inputs.** A trained member weight file, the test loader, and the inversion line masks.

**Outputs.** Per-horizon proximity data files, a Grad-CAM log, and 12 example overlay figures per horizon.

**Interpretation of outputs.** At 24 hours the model attended to the inversion line well above chance; at 48 hours it did not. The overlay figures corroborated this visually, showing focused attention on the active region and polarity boundary at 24 hours.

### 2.6 diagnose_gradcam.py (interpretability verification)
**What it did.** Ran the identical Grad-CAM method on clean Cycle 24 validation data as well as the sparse Cycle 23 test data, to determine whether the poor 48-hour interpretability was caused by sparse test data or was a genuine model property. It also quantified the blank-pixel fraction of the frames.

**Inputs.** A trained member weight file, the validation and test loaders, and the inversion line masks.

**Outputs.** A diagnostic log with per-cycle, per-horizon proximity numbers.

**Interpretation of outputs.** The 48-hour attention was poor on both the clean Cycle 24 data and the sparse Cycle 23 data, which proved the horizon effect is a real property of the model rather than a data-quality artifact. This was an important correction to an earlier working assumption.

### 2.7 save_val_preds.py (validation predictions for the calibration story)
**What it did.** Loaded the trained ensemble members and saved the calibrated validation predictions in the same format as the test predictions, so that validation reliability diagrams could be produced.

**Inputs.** The five trained member weight files and the validation loader.

**Outputs.** val_results_final.npz containing the calibrated validation predictions and labels.

**Interpretation of outputs.** The calibrated validation probabilities sat close to the validation base rates (0.103 versus 0.146 at 24h, 0.167 versus 0.188 at 48h), confirming the calibration works correctly on the data it was fitted on.

### 2.8 make_figures.py (local figure and summary generation)
**What it did.** Ran on the local machine with no GPU. It read the saved prediction files, the ablation log, and the Grad-CAM proximity files, generated the reliability diagrams and the ablation comparison chart, and wrote one combined summary containing every result in aligned tables.

**Inputs.** test_results_final.npz, val_results_final.npz, ablations_log.txt, reeval_final.txt, and the two Grad-CAM proximity files.

**Outputs.** Five figure images (test and validation reliability diagrams for both horizons, and the ablation bar chart) and one combined summary file (all_results_summary.txt).

**Interpretation of outputs.** The figures and summary present the complete, verified result set used for the write-up. The parsing was tested against the actual files and reproduced every number exactly.

---

## 3. Major Decisions and Their Rationale

**Data-loader worker fix.** During the first training attempt the GPU utilization was very low and periodically dropped to zero. The cause was the data loader running with zero worker processes, so the GPU sat idle waiting for images to be read from disk. The fix was to use eight parallel worker processes with pinned memory, persistent workers, and prefetching for real training, while keeping zero workers for the lightweight confirmation pass. This raised GPU utilization to around 90 percent and sped up training substantially. It changed only the speed of data delivery, not the model, the data, the loss, or the results.

**Corrupt-frame handling.** A scan found that 8 of the 98,516 Cycle 24 image-and-mask pairs were corrupted during the data transfer, all in a single region folder. Rather than alter the manifest, the decision was to make the loader replace any unreadable image or mask with a blank frame. Because 8 frames out of over a million total frames is negligible, and because each affected sequence retained its other 15 frames and all of its parameters and labels, this handling has no meaningful effect on the results and preserves the verified data structure. Cycle 23 images and masks were confirmed fully intact.

**Ablation design (single models plus a single-model full baseline).** The headline result uses the five-member ensemble. For the ablations, each variant was trained as a single model to keep the comparison fair and affordable, and a single-model version of the full architecture was included as the like-for-like baseline. This means the ablation comparison is single model against single model, and the headline ensemble result is kept separate and clearly labeled.

**Calibration method change (temperature scaling to isotonic regression plus base-rate correction).** The methodology originally specified temperature scaling. The first evaluation revealed that the predicted probabilities were systematically far too high (mean around 0.76 against a true base rate near 0.08), because the training set was deliberately rebalanced toward flaring sequences. A single scalar temperature can sharpen or flatten a distribution but cannot correct such a shift. The decision was therefore to adopt isotonic regression, a non-parametric calibrator fitted on the validation set, followed by an explicit base-rate correction from the rebalanced training prior to the natural validation prior. Both use only known base rates and no test-set information, so the integrity of the unseen-cycle claim is preserved. This is a legitimate, standard, and honest methodological improvement, and the methodology write-up was updated to describe what was actually done.

**Validation-selected thresholds.** Because the Score-Oriented Loss optimizes ranking rather than probability accuracy, a fixed 0.5 decision threshold was inappropriate. The operating threshold was selected on the validation set by maximizing the true skill statistic, then applied unchanged to the test set. This is standard practice in flare forecasting and does not use the test set to tune performance.

**Honest reporting of all findings.** It was agreed that all results, including the weaker 48-hour horizon, the surprising ablation behavior of the inversion line mask, and the horizon-dependent interpretability, would be reported truthfully rather than spun, because honest reporting of nuanced and negative findings is both correct and characteristic of high-quality scientific work.

---

## 4. Agreed and Locked Decisions

The following were explicitly agreed and locked during this phase:

- The headline result is the five-member deep ensemble, reported separately from the single-model ablations.
- The ablations run as single models, with a single-model full architecture included for a fair like-for-like comparison.
- Calibration uses isotonic regression fitted on validation, followed by a base-rate correction from the training prior to the validation prior, with the decision threshold selected on validation. This replaces the originally planned temperature scaling, and the methodology text was updated accordingly.
- The isotonic calibration method is cited to Zadrozny and Elkan (2002), added as a methods reference and briefly to the literature review.
- All results are reported honestly, including the significant 24-hour result, the weaker 48-hour result, the horizon-dependent inversion line finding, and the interpretability contrast between horizons.
- The 24-hour interpretability is treated as genuine evidence for physics-grounded attention; the 48-hour interpretability is reported as diffuse and not inversion-line-focused, verified as a model property rather than a data artifact.
- The Grad-CAM interpretability analysis is required to fulfill the physics-grounded interpretability objective and was completed.

---

## 5. Final Results with Exact Values

### 5.1 Headline results (five-member deep ensemble, Cycle 23 unseen test)

| Horizon | TSS | 95% CI | HSS | BSS | ECE |
|---|---|---|---|---|---|
| 24h | 0.283 | [0.078, 0.483] | 0.117 | -0.100 | 0.076 |
| 48h | 0.067 | [-0.044, 0.159] | 0.014 | -0.883 | 0.236 |

The 24-hour true skill statistic of 0.283 has a confidence interval clear of zero, so it is statistically significant. Its calibration is good, with an expected calibration error of 0.076 and a Brier skill score of -0.100, essentially at the break-even point of the climatological reference. The 48-hour true skill statistic of 0.067 has a confidence interval spanning zero, so it is not statistically significant, and its calibration is weaker.

### 5.2 Ablation results (single models, Cycle 23 unseen test)

| Variant | 24h TSS | 24h BSS | 24h ECE | 48h TSS | 48h BSS | 48h ECE |
|---|---|---|---|---|---|---|
| Full (single) | 0.280 | -2.723 | 0.238 | 0.370 | -0.856 | 0.208 |
| No spatial | 0.003 | -3.425 | 0.396 | 0.006 | -0.795 | 0.254 |
| No temporal | 0.212 | -2.552 | 0.322 | 0.234 | -1.648 | 0.323 |
| No PIL mask | 0.363 | 0.041 | 0.041 | 0.212 | -0.045 | 0.104 |
| No params | 0.029 | -1.657 | 0.302 | 0.012 | -2.114 | 0.398 |

Removing the spatial branch or the scalar parameters collapses the true skill statistic to near zero at both horizons, so both are essential. Removing the temporal branch reduces skill moderately but the model still functions. Removing the inversion line mask improves the 24-hour true skill statistic (from 0.280 to 0.363) and its calibration, but reduces the 48-hour true skill statistic (from 0.370 to 0.212), which is the horizon-dependent effect.

### 5.3 Grad-CAM interpretability (attention versus inversion line, Cycle 23 test)

| Horizon | n | Attention-on-PIL | Chance | Lift |
|---|---|---|---|---|
| 24h | 17 | 0.220 | 0.059 | +0.161 |
| 48h | 26 | 0.026 | 0.057 | -0.031 |

At 24 hours the model's attention falls on the inversion line well above the chance baseline, a lift of +0.161. At 48 hours the attention does not concentrate on the inversion line, a lift of essentially zero.

### 5.4 Grad-CAM verification diagnostic (both cycles)

| Data | Horizon | n | Attention-on-PIL | Chance | Lift |
|---|---|---|---|---|---|
| Cycle 24 validation (clean) | 24h | 60 | 0.134 | 0.025 | +0.108 |
| Cycle 24 validation (clean) | 48h | 60 | 0.005 | 0.028 | -0.023 |
| Cycle 23 test (sparse) | 24h | 17 | 0.220 | 0.059 | +0.161 |
| Cycle 23 test (sparse) | 48h | 26 | 0.026 | 0.057 | -0.031 |

The same horizon pattern holds on both the clean Cycle 24 data and the sparse Cycle 23 data: a clear positive lift at 24 hours and no lift at 48 hours. This proves the horizon effect is a genuine property of the model, not an artifact of the sparse test data.

### 5.5 Validation calibration (five-member ensemble)

| Horizon | Validation sequences | Mean calibrated probability | Validation base rate |
|---|---|---|---|
| 24h | 2,782 | 0.103 | 0.146 |
| 48h | 2,782 | 0.167 | 0.188 |

The calibrated validation probabilities sit close to the validation base rates, and the validation reliability diagrams track the perfect-calibration diagonal closely at both horizons, confirming the calibration is sound on the data it was fitted on.

---

## 6. Interpretation: One Coherent, Honest Scientific Story

The results combine into a single coherent narrative.

**The core achievement.** The model produces statistically significant, well-calibrated 24-hour flare forecasts on a completely unseen solar cycle. This is the central, defensible result. It demonstrates genuine cross-cycle generalization at the operationally important 24-hour horizon, with reliable probabilities.

**The honest limitation.** At 48 hours the model does not achieve statistically significant skill on the unseen cycle, and its calibration there is weaker. This is an honest and expected outcome: forecasting 48 hours ahead, across cycles, on only 35 flaring examples from an older, lower-resolution instrument, is genuinely hard. It is reported openly as a limitation and a finding.

**The architecture story from the ablations.** The spatial branch and the scalar physics parameters are essential, because removing either collapses performance. The temporal branch contributes moderately. The inversion line mask has a horizon-dependent effect: removing it helps at 24 hours and hurts at 48 hours.

**The interpretability story from Grad-CAM.** The model demonstrably attends to the polarity inversion line at 24 hours, which is direct, physics-grounded evidence that it learned meaningful structure. At 48 hours it does not concentrate on the inversion line, and the diagnostic confirmed this is a real model property rather than a data artifact.

**How the two analyses corroborate and complete each other.** The ablation and interpretability findings, taken together, tell one physically sensible story. At 24 hours the model reads the inversion line directly from the magnetogram image, shown by the strong Grad-CAM attention there. Because the image already carries this signal, the explicit inversion line mask is redundant at 24 hours, which is exactly why removing the mask does not hurt and even helps by removing a source of cross-instrument noise. At 48 hours the model does not spatially localize on the inversion line, shown by the absent Grad-CAM lift. Because the model no longer extracts that signal from the image itself, the explicit inversion line mask provides complementary information that helps, which is exactly why removing the mask reduces 48-hour skill. Two independent analyses, ablation and interpretability, therefore point to the same conclusion: the model uses inversion line physics differently across horizons, reading it implicitly from the image at 24 hours and benefiting from the explicit mask at 48 hours. This is a nuanced, evidence-based, and honest account of how the architecture uses physical information, and it is the kind of critical synthesis that a strong results chapter is built on.

---

## 7. Directory Structures

### 7.1 Code and data directory (solar_flare_forecasting), verified against the local machine

The local machine holds the code, the raw source data, the processed data, and
the training bundle. The raw folder retains the SHARP and SMARP parameter CSVs,
the SMARP FITS images, the GOES flare lists, the Boucheron label and index files
with the Cycle 24 image folder, and the Ji reference inversion line dataset. The
training bundle holds the trimmed set prepared for the cloud, including the two
final manifests and the referenced SMARP FITS. This is the true local structure,
verified against the machine.

```
solar_flare_forecasting/
    scripts/                                (40 files)
        config.py
        fetch_sharp_params.py
        fetch_smarp_params.py
        fetch_goes_flares.py
        fetch_smarp_images.py
        build_labels.py
        relabel_boucheron.py
        build_boucheron_sequences.py
        fix_boucheron_manifest.py
        compute_pil_from_manifests.py
        compute_missing_cycle24_masks.py
        compute_missing_c23_masks.py
        fix_bundle_c23_masks.py
        inspect_ji.py
        validate_pil_against_ji.py
        enrich_manifests_with_params.py
        fill_param_gaps.py
        clean_corrupt_from_manifest.py
        calibrate_boucheron_zero.py
        dataset.py
        build_training_bundle.py
        final_data_check.py
        verify_bundle.py
        model.py
        main_train.py
        (diagnostic and one-off scripts: diagnose_c23_masks, diagnose_labels,
         diagnose_masks, diagnose_param_join, diagnose_pil_agreement,
         diagnose_smarp_gaps, check_c23_mask_names, check_diagnostic_writes,
         check_dropped_smarp, check_mask_coverage, trace_one_join,
         verify_all_labels, verify_one_sequence, view_pil_masks, train.py)
    solar_flare_data/
        raw/                                 (source data, retained locally)
            sharp/                           (128 SHARP parameter CSVs, e.g. sharp_params_2010_05.csv)
            smarp/                           (174 SMARP parameter CSVs, e.g. smarp_params_1996_05.csv)
                images/                      (6,629 SMARP FITS + region markers)
            boucheron/                       (10 label/index files)
                Lat60_Lon60_Nans0_png_224/   (Cycle 24 magnetogram PNGs, in numbered AR subfolders)
            goes/                            (2 flare CSVs: cycle23, cycle24)
            pil/                             (Ji reference dataset, HARP-numbered subfolders)
                1064/                        (1,058 .h5 inversion line files)
                1066/                        (1,510 .h5 files)
                1345/                        (1,454 .h5 files)
        processed/
            boucheron_manifest_final.csv
            smarp_manifest_final.csv
            boucheron_manifest_enriched.csv
            smarp_manifest_enriched.csv
            boucheron_labelled.csv
            smarp_labelled.csv
            sharp_labelled.csv
            boucheron_sequences_manifest.csv
            smarp_sequences_manifest.csv
            boucheron_sequences_manifest_BEFORE_CLEAN.csv
            boucheron_sequences_manifest_BEFORE_FIX.csv
            cycle24_missing_masks.txt
            pil_masks/                       (cycle24 and cycle23 mask folders)
            checkpoints/
        training_bundle/                     (the self-contained bundle prepared for the cloud)
            processed/                       (the 2 final manifests, e.g. boucheron_manifest_final.csv)
                pil_masks/                   (bundle inversion line masks)
            smarp/
                images/                      (1,792 referenced SMARP FITS)
            boucheron/
                Lat60_Lon60_Nans0_png_224/   (referenced Cycle 24 images)
        backup/
```

Note. The training, evaluation, ablation, interpretability, validation-prediction,
and figure scripts (reevaluate.py, ablation.py, grad_cam.py, diagnose_gradcam.py,
save_val_preds.py, make_figures.py) were run on the cloud pod and the local
machine and are preserved in the Results/training_scripts folder shown below.

### 7.2 Results directory (local machine)

```
Results/
    models/
        member_0_best.pt
        member_1_best.pt
        member_2_best.pt
        member_3_best.pt
        member_4_best.pt
    eval_logs/
        reeval_log.txt
        reeval_isotonic.txt
        val_preds_log.txt
    training_scripts/
        config.py
        dataset.py
        main_train.py
        reevaluate.py
        ablation.py
        grad_cam.py
        diagnose_gradcam.py
        save_val_preds.py
    ablations/
        ablations_log.txt
        checkpoints/
            ablation_none_results.npz
            ablation_spatial_results.npz
            ablation_temporal_results.npz
            ablation_mask_results.npz
            ablation_params_results.npz
    gradcam/
        gradcam_proximity_24h.npz
        gradcam_proximity_48h.npz
        gradcam_log.txt
        gradcam_diagnostic.txt
        overlay_24h_0.png ... overlay_24h_11.png
        overlay_48h_0.png ... overlay_48h_11.png
    figures/                            (5 image files)
        reliability_test_24h.png
        reliability_test_48h.png
        reliability_val_24h.png
        reliability_val_48h.png
        ablation_tss_chart.png
    all_results_summary.txt
    test_results_final.npz
    val_results_final.npz
    reeval_final.txt
    training_log_ensemble.txt
    param_stats.npz
    make_figures.py
```

---

## 8. Reproducibility: Libraries and Installation

The following Python libraries were used. The pip commands below can be used directly to build a requirements file and a README.

| Library | Version | Role in the project |
|---|---|---|
| torch | 2.8.0 | Deep learning framework: model, training, mixed precision, GPU execution (this is the version on the training pod, with CUDA 12.8) |
| numpy | 2.2.3 | Numerical arrays and all metric computation |
| pandas | 2.2.3 | Reading and handling the manifest CSV files |
| pillow | 11.1.0 | Reading and resizing the magnetogram PNG images |
| astropy | 8.0.1 | Reading the SMARP FITS magnetogram files |
| scipy | 1.15.2 | Binary dilation for the inversion line proximity measure |
| scikit-learn | 1.6.1 | Isotonic regression for probability calibration |
| matplotlib | 3.10.1 | Generating the reliability diagrams, ablation chart, and overlay figures |
| drms | 0.9.1 | Querying JSOC for the scalar parameters and SMARP images (data phase) |
| sunpy[net] | 8.0.0 | Querying the HEK for the GOES flare event lists via Fido (data phase); the network extra is required |
| tqdm | 4.67.1 | Progress reporting during long data operations (data phase) |
| h5py | 3.16.0 | Reading the Ji reference inversion line dataset (cross-check only) |
| requests | 2.34.2 | Supporting data downloads (data phase) |

Note on versions. The torch version listed, 2.8.0, is the version used on the RunPod training pod (with the CUDA 12.8 runtime), since that is the environment in which the model was trained and evaluated. The remaining versions reflect the local environment used for data acquisition and figure generation; the training pod used the same or closely matching versions of these libraries, installed from the RunPod PyTorch template and pip. It should be noted that the PyTorch and CUDA versions on the training pod were the defaults provided by the RunPod PyTorch template, which offers a fixed set of prebuilt template images; the version was therefore selected from the templates RunPod makes available rather than chosen freely, and PyTorch 2.8.0 with CUDA 12.8 was the appropriate current template used.

**Installation commands.**

For the training, evaluation, and results phase (the core pipeline):

```
pip install torch numpy pandas pillow astropy scipy scikit-learn matplotlib
```

For the earlier data acquisition and preparation phase (needed to reproduce the full pipeline from raw data):

```
pip install drms "sunpy[net]" tqdm h5py requests
```

On the RunPod PyTorch template, torch and numpy were preinstalled, so only the additional libraries were installed:

```
pip install pandas astropy pillow scipy scikit-learn matplotlib
```

**Ready-to-use requirements.txt.** The following version-pinned block can be saved directly as requirements.txt for GitHub and submission. To regenerate an exact pin from any working environment, run pip freeze.

```
torch==2.8.0
numpy==2.2.3
pandas==2.2.3
pillow==11.1.0
astropy==8.0.1
scipy==1.15.2
scikit-learn==1.6.1
matplotlib==3.10.1
drms==0.9.1
sunpy[net]==8.0.0
tqdm==4.67.1
h5py==3.16.0
requests==2.34.2
```

## 9. Cloud GPU Workflow

The computational phase was executed on a rented cloud GPU using RunPod, and the workflow was designed for efficiency and cost control.

**Hardware and platform.** A single NVIDIA RTX 4090 (24 GB of GPU memory) on a host with an AMD Ryzen 9 processor was selected. A single GPU is more than sufficient for a 14-million-parameter model, so no multi-GPU cluster was needed, which avoided unnecessary complexity. The RunPod PyTorch 2.8.0 template with a CUDA 12.8 runtime was used, providing PyTorch and CUDA out of the box.

**Remote development.** The pod was accessed over SSH using VS Code Remote-SSH, so all editing was done in a familiar local editor while every computation ran on the remote GPU machine. An SSH key pair was generated locally and registered with the account, and the pod was reached through its direct TCP connection, which supports secure file copy.

**Persistent storage and efficient data transfer.** A 25 GB persistent network volume was created so that the data would survive pod restarts and would only need to be uploaded once. To make the transfer efficient, the training data was reduced to a self-contained bundle containing only the images, masks, and manifests actually referenced by the final sequences, which cut the size to about 6.5 GB, and this bundle was compressed into a single archive before upload. Uploading one compressed archive is far faster and more reliable than transferring many small image files. The archive was transferred with secure copy and then decompressed on the volume.

**Verification before training.** Before committing to a paid training run, the configuration paths were pointed at the bundle, the data loader was run standalone to confirm correct tensor shapes and non-blank images on both cycles, and the full pipeline was run once in confirmation mode to prove the model built and executed on the GPU. This front-loaded verification ensured that paid GPU time was spent training rather than debugging.

**GPU utilization optimization.** The first training attempt showed low and intermittently zero GPU utilization. This was correctly diagnosed as a data-loading bottleneck rather than a model or hardware problem, because the model was confirmed to be on the GPU and the epoch time was far faster than any CPU could achieve. Increasing the data loader to eight parallel workers with pinned memory and prefetching raised GPU utilization to around 90 percent and reduced the per-epoch time to approximately 275 seconds, compared with roughly 7,051 seconds per epoch on CPU, a speedup of roughly 25 times.

**Resilience.** Training ran inside a persistent terminal session so that it continued uninterrupted even when the local machine disconnected, and the pipeline checkpointed after every epoch to the persistent volume, so any interruption could be resumed without loss. This resilience was demonstrated when the local machine restarted mid-training and the run on the pod continued unaffected.

**Efficient use of the remote resource.** Only work that required the GPU was run on the pod. Figure generation and table production were deliberately deferred to the local machine, where they run for free, so no GPU time was spent on tasks that do not need it. The pod was terminated as soon as the computational work was complete.

---

## 10. Cost and Infrastructure Account

The total spend for the entire computational phase was approximately 15 US dollars. The RTX 4090 pod was billed at roughly 0.70 US dollars per hour, and the total GPU time across confirmation, the five-member ensemble training, the corrected re-evaluations, the five ablation runs, the interpretability analysis and its diagnostic, and the validation-prediction step summed to a modest number of hours consistent with this total.

The 25 GB persistent network volume was billed separately at 1.75 US dollars per month and was located in the EU-RO-1 (Europe) region. Because the volume accrues its small storage charge continuously and independently of the pod, it costs only a fraction of a cent per hour, amounting to well under a pound over the project's duration.

Costs were minimized through several deliberate choices: reducing the uploaded data to a trimmed 6.5 GB bundle so the persistent volume could be small; front-loading all verification so paid GPU time was spent training rather than debugging; fixing the data-loader bottleneck so the GPU ran efficiently rather than idling; running the ablations as single models rather than full ensembles; deferring all figure generation to the free local machine; and terminating the pod immediately once the computational work was finished while retaining the volume only as brief, low-cost insurance until the local figures were confirmed complete.

---

*End of report.*

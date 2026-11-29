# Deep Learning for 24 to 48 Hour Solar Flare Forecasting from Spatiotemporal Magnetograms

A dual-branch spatiotemporal deep learning system that forecasts M-class and above solar flares at twenty-four and forty-eight hour horizons, trained on one solar cycle and evaluated on a genuinely unseen one. It fuses a residual convolutional network, a Vision Transformer, and explicit polarity inversion line physics through cross-attention, and delivers calibrated probabilistic forecasts with physics-grounded interpretability.

> MSc Artificial Intelligence dissertation, Brunel University London (CS5500).

## Highlights

- **Statistically significant cross-cycle skill:** a true skill statistic (TSS) of 0.283 at the 24 hour horizon on a completely unseen solar cycle, with strong calibration (expected calibration error 0.076).
- **Unified architecture:** a 14M-parameter dual-branch model fusing spatial structure, temporal evolution, and inversion line physics through cross-attention, trained with a custom Score-Oriented Loss that optimizes forecast skill directly under severe class imbalance.
- **Rigorous, leakage-free evaluation:** a cycle-aware train/test split, deep-ensemble calibration with isotonic regression and a base-rate correction, and bootstrap confidence intervals.
- **Explainable:** ablation studies and Grad-CAM interpretability that independently converge to show how the model uses the polarity inversion line differently across horizons.
- **Cloud GPU and MLOps:** end-to-end training on self-provisioned cloud GPU infrastructure (RunPod RTX 4090, SSH remote-development workflow, persistent network storage), with data-loader and throughput optimization lifting GPU utilization to ~90% for a ~25x per-epoch speedup over CPU, delivering the entire campaign for roughly 15 USD.

## Project overview

Solar flares are sudden releases of magnetic energy from active regions on the Sun that can disrupt satellites, aviation, navigation, and power infrastructure, so reliable advance warning carries real operational value. This project builds and evaluates a dual-branch spatiotemporal neural network that forecasts whether a given active region will produce an M-class or larger flare within the next twenty-four and forty-eight hours.

The work rests on two pipelines.

The **data acquisition pipeline** assembles a cross-cycle dataset from public archives. It downloads active-region scalar parameters and magnetogram images for Solar Cycle 24 (SDO/HMI, via the curated Boucheron dataset) and Solar Cycle 23 (SoHO/MDI, via the JSOC SMARP archive), retrieves the GOES flare event catalogue, assigns M-class labels by one consistent rule across both cycles, computes polarity inversion line masks directly from the magnetograms, builds sixteen-frame sequences, joins the physical parameters, and produces a self-contained training bundle.

The **training and evaluation pipeline** trains the model on Cycle 24, split by active region into training and held-out validation partitions, and tests it on the genuinely unseen Cycle 23. The model is a residual convolutional spatial branch over the most recent magnetogram, a Vision Transformer temporal branch over the sequence, and projected physical parameters, fused by cross-attention with separate heads for each horizon. It is trained with a Score-Oriented Loss that optimizes forecast skill directly, evaluated as a five-member deep ensemble with isotonic calibration and a base-rate correction, and interpreted with a Grad-CAM analysis of where the model attends.

## Repository structure

```
.
├── data_acquisition_scripts/   the 21 data-pipeline scripts (config.py through verify_bundle.py)
├── training_scripts/           the training, evaluation, ablation, and interpretability scripts
├── Results/                    trained-model outputs, logs, result files, and figures
├── requirements.txt            the version-pinned dependency list
├── README.md                   this file
└── RESULTS_REPORT.md           the full technical account of the training and results phase
```

The processed dataset (the `training_bundle`) and the raw archive data are **not** included in this repository, as the raw data is obtained from public archives through the acquisition scripts. The trained model weight files are likewise not stored here; both are explained in the sections below.

## Installing the dependencies

The project uses Python 3. All required libraries and their exact versions are listed in `requirements.txt`. The two pipelines use different subsets of these libraries, but installing everything in `requirements.txt` satisfies both.

```
pip install -r requirements.txt
```

Notes on the two pipelines. The **data acquisition** scripts additionally require `drms`, `sunpy[net]`, `tqdm`, `h5py`, and `requests` for archive access; the network extra on sunpy is required for the flare-catalogue queries. The **training** scripts require `torch`, `scikit-learn`, and `matplotlib`. Both pipelines share `numpy`, `pandas`, `pillow`, `astropy`, and `scipy`. On a GPU machine, a CUDA-enabled build of `torch` is needed; the reported results used PyTorch 2.8.0 with CUDA 12.8.

Any standard Python environment or IDE works for both pipelines. The project was developed in Visual Studio Code, whose Remote-SSH extension allows editing locally while running on a remote GPU machine, exactly as was done for the cloud training here. PyCharm, JupyterLab, or a plain terminal are equally suitable; the data acquisition pipeline runs comfortably on a local machine, while the training pipeline benefits from access to a GPU.

## Data

The raw source data is obtained from public archives through the acquisition scripts and is not stored in this repository:

- **Cycle 24 magnetogram images:** the curated, machine-learning-ready dataset of Boucheron et al. (2023), derived from SDO/HMI.
- **Cycle 23 magnetogram images:** the SMARP archive (SoHO/MDI), via the JSOC.
- **Active-region scalar parameters:** SHARP and SMARP products, via the JSOC.
- **Flare labels:** the GOES soft X-ray event catalogue, via the Heliophysics Event Knowledgebase (HEK).

Before running the acquisition pipeline, you must register your email address with the JSOC, because the JSOC only accepts data export requests from a pre-registered address. Registration is free and takes a moment: visit the JSOC email registration page at `http://jsoc.stanford.edu/ajax/register_email.html`, enter your email, and submit. Once your address is registered, open `data_acquisition_scripts/config.py` and set `JSOC_EMAIL` to that same address (the placeholder `your_email@example.com` is provided). If this step is skipped, the parameter and image download requests to the JSOC will be rejected.

## Reproducing the data acquisition pipeline

The scripts in `data_acquisition_scripts` run in a fixed order, since each stage consumes the output of the previous one. Configure the data paths and your JSOC email in `config.py` first. Then run, in order:

1. `fetch_sharp_params.py` and `fetch_smarp_params.py` download the scalar magnetic parameters for both cycles from the JSOC.
2. `fetch_goes_flares.py` retrieves the GOES flare event catalogue from the HEK.
3. `fetch_smarp_images.py` builds the Cycle 23 sequences and downloads the SMARP magnetogram images they require.
4. `build_labels.py` assigns M-class 24 and 48 hour labels to both cycles under one consistent rule.
5. `relabel_boucheron.py` and `build_boucheron_sequences.py` relabel the Boucheron Cycle 24 images and assemble their sequences.
6. `fix_boucheron_manifest.py` repairs the image paths in the manifest.
7. `compute_pil_from_manifests.py`, `compute_missing_cycle24_masks.py`, and `compute_missing_c23_masks.py` compute the polarity inversion line masks for both cycles by one identical method.
8. `inspect_ji.py` and `validate_pil_against_ji.py` cross-check the computed masks against the reference dataset of Ji et al. (2023).
9. `enrich_manifests_with_params.py` and `fill_param_gaps.py` join the scalar parameters onto each frame and produce the final manifests.
10. `clean_corrupt_from_manifest.py` removes any sequence referencing a corrupt file.
11. `build_training_bundle.py` copies only the referenced images, masks, and manifests into a self-contained `training_bundle` folder.
12. `final_data_check.py` and `verify_bundle.py` confirm the dataset and the bundle are complete and consistent.

The end product is the `training_bundle` folder, which is the only data the training pipeline needs.

## Computational strategy and cost

Training this model is computationally demanding. On CPU, a single epoch took approximately two hours, so the full five-member ensemble would have required roughly two weeks of continuous computation before any tuning.

An application was made for the Brunel department GPU cluster, but because cluster access is scheduled and could not be guaranteed within the timeline, the strategy was changed to renting cloud GPU capacity on demand. Training was performed on a single NVIDIA RTX 4090 (24 GB) with an AMD Ryzen 9 host on RunPod, accessed over SSH through a remote editor, with the data held on a persistent network volume. A trimmed, compressed data bundle was uploaded once, the data loader was tuned with parallel workers to keep the GPU near ninety percent utilization, and the per-epoch time fell from about two hours to under five minutes, a speedup of roughly twenty-five times. The entire campaign, including training, ablations, interpretability, and evaluation, cost approximately fifteen US dollars at about 0.70 dollars per hour.

Any single modern GPU with at least 12 GB of memory (for example an RTX 3090, 4090, or 5090, or a cloud instance from RunPod, Vast.ai, or a comparable provider), a university GPU cluster, or a Google Colab GPU session is sufficient. No multi-GPU cluster is required for a model of this size (about fourteen million parameters).

Beyond the headline cost, this phase demonstrated a complete cloud MLOps workflow: provisioning and configuring on-demand GPU infrastructure, a remote SSH development loop against a cloud host, management of persistent network storage and efficient one-time data transfer, GPU utilization profiling, and data-loader throughput optimization, all under explicit cost control. These are the practices that turn a model that is trainable in principle into one that is trained quickly, cheaply, and reproducibly.

## Reproducing the training pipeline

The scripts are in `training_scripts`. First, place the `training_bundle` produced by the acquisition pipeline on the machine, and in `training_scripts/config.py` set `DATA_ROOT` to the full path of that folder. This single path setting connects the training code to the data, so it must be correct before proceeding. Then:

1. Confirm the environment by running `main_train.py` with `CONFIRM_ONLY = True`. This builds the model and loads one batch from each cycle without training, verifying that the data loader and architecture are correctly wired.
2. Set `CONFIRM_ONLY = False` and run `main_train.py` to train the five-member ensemble and evaluate it on the unseen Cycle 23 test set, writing the member checkpoints, the training log, and the test predictions.
3. Run `reevaluate.py` to apply the corrected calibration and threshold-aware evaluation against the trained checkpoints, producing the final headline metrics.
4. Run `ablation.py` to train and evaluate the single-model ablation variants (full, and one each with the spatial branch, temporal branch, inversion line mask, or scalar parameters disabled).
5. Run `grad_cam.py` for the interpretability analysis and `diagnose_gradcam.py` for its cross-cycle verification.
6. Run `save_val_preds.py` to save the calibrated validation predictions.
7. Run `make_figures.py` on any machine (no GPU needed) to generate the reliability diagrams, the ablation chart, and a combined results summary from the saved outputs.

## The Results folder

```
Results/
├── models/                     trained ensemble weights (.pt, not stored in the repo; see the note below)
├── eval_logs/                  diagnostic logs from the evaluation refinement
├── gradcam/                    Grad-CAM proximity data, log, and overlay images
├── ablations/                  the ablation log and per-variant result files
├── figures/                    reliability diagrams and the ablation chart
├── test_results_final.npz      calibrated test predictions and labels
├── val_results_final.npz       calibrated validation predictions and labels
├── reeval_final.txt            the definitive headline metrics
├── training_log_ensemble.txt   the full per-epoch training history
├── param_stats.npz             the parameter standardization statistics
├── all_results_summary.txt     every result in one combined table
└── make_figures.py             the local figure and summary generation script
```

## Trained model weights

The five trained ensemble member weight files (`Results/models/*.pt`) are deliberately **not** stored in this repository. Each member is a full checkpoint of the fourteen-million-parameter model, so the five files together run to several hundred megabytes of binary data, which exceeds the twenty-five megabyte per-file limit of the GitHub web interface and would bloat the repository without adding anything a reader needs. Standard practice for a research repository of this kind is to version the code and the pipeline that produce the weights, not the large binary artifacts themselves, and that is what is done here.

The weights are fully recoverable, in two ways:

1. **Reproduce them from the code.** Running the training pipeline (`main_train.py`, as described above) regenerates the complete five-member ensemble and writes the checkpoints into `Results/models/`. Because the entire pipeline, the exact dependency versions, and the data sources are all provided, the model can be rebuilt end to end on any single modern GPU.
2. **Request them directly.** The trained checkpoints, the processed `training_bundle`, and any other large artifacts are available on request from the author (contact details below). They can be shared through a file-hosting link for anyone who wants the exact weights behind the reported results rather than reproducing them.

This keeps the repository lightweight and clean while leaving the trained model fully accessible to anyone who needs it.

## A note on the two config and data-loader files

`config.py` and `dataset.py` appear in both `data_acquisition_scripts` and `training_scripts`. The `data_acquisition_scripts` copies use relative data paths for the local archive; the `training_scripts` copies are the training-environment versions, in which `config.py` points at the `training_bundle` location and `dataset.py` includes guards that substitute a blank frame for any unreadable file, which allowed training to proceed past a small number of frames corrupted during data transfer. This is intentional and documented so the two versions are not mistaken for duplicates.

## Reproducibility notes

Training is reproducible in distribution rather than bit-for-bit, since deep learning results carry minor run-to-run variation from random seeds and GPU non-determinism, which is why the reported metrics include confidence intervals. Every pipeline stage writes a timestamped log recording its counts and outputs, providing an auditable trail from raw data to final result. For a complete account of the training and results phase, including every result value, the description and output of each script, the interpretation of the findings, and the full computational and cost record, see `RESULTS_REPORT.md`.

## Citation and acknowledgements

This work uses the curated active-region magnetogram dataset of Boucheron et al. (2023), the SHARP and SMARP data products (Bobra et al., 2014, 2021) served through the Joint Science Operations Center operated by Stanford University, the GOES flare catalogue via the Heliophysics Event Knowledgebase, and the inversion line reference dataset of Ji et al. (2023). The data originate from NASA's Solar Dynamics Observatory and the SoHO mission.

## Author

**Abdullah Bashir** — MSc Artificial Intelligence, Brunel University London
GitHub: [Abdullah-6174](https://github.com/Abdullah-6174)

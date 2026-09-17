# ECG-SDI

Code accompanying **ECG-SDI: Single-lead Electrocardiogram Enables Continuous Sleep Depth Index Profiling and Scalable Digital Biomarkers for Sleep Health**.

ECG-SDI reuses a pretrained single-lead ECG sleep-staging backbone to estimate continuous sleep depth and REM probability. This repository contains the public-cohort workflow: ECG preprocessing, backbone pretraining, SDI adaptation and evaluation, digital biomarkers, arousal analysis, sleep-phenotype clustering, survival analysis, and research figures.

**No participant data, pretrained weights, or BZ-CPAP-specific code are distributed.** Public-cohort analyses require separately obtained SHHS, MESA, MrOS, or CFS data. Synthetic examples can run without those data or any supplied weights. Model architecture, losses, and research calculations are preserved; see [implementation notes](docs/IMPLEMENTATION_NOTES.md) for the original behavior and differences from the manuscript.

## Repository structure

```text
ecg-sdi/
├── preprocessing/       # Original NSRR ECG preprocessing and 39-feature calculations
├── backbone/
│   ├── cnn/             # Original five-class CNN pretraining
│   └── transformer/     # Original temporal sleep-staging pretraining
├── sdi/                 # Original SDI models, ranking loss, training, extraction, evaluation
├── analysis/            # Biomarkers, arousal, GMM phenotypes, SHHS survival
├── figures/             # Whole-night curves, selected ECG epochs, stage distributions
├── tools/               # Portable CLI, participant splits, epoch alignment, synthetic checks
├── configs/             # Example SDI and Transformer configurations
├── docs/                # Data formats, reproduction details, source provenance
└── requirements.txt
```

Generated files belong in `data/`, `splits/`, `checkpoints/`, and `outputs/`; these directories are ignored by Git. Run the commands below **from the repository root**. Paths in the example configurations are relative to that working directory. Replace them with your own paths as needed.

## Installation

Use Python **3.10** and a separate environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg
```

The dependency versions are listed explicitly, including NumPy 1.26.4 for the original `np.trapz` calls and Seaborn 0.13.2 for the plotting interface. CPU execution supports the synthetic checks and SDI training/evaluation. The original full Transformer pretraining entry point requires a CUDA GPU and a `torchrun` launch; a compatible PyTorch/CUDA installation is needed for that workflow.

## Quick check without data or weights

```bash
python tools/smoke_test.py --output outputs/smoke
python tools/check_analysis.py --output outputs/analysis_check
python tools/check_interfaces.py --output outputs/interface_check
```

The first command creates synthetic ECG epochs, performs a CNN optimization step, extracts 1,152-dimensional embeddings, performs a staging Transformer optimization step, trains the SDI heads with a frozen backbone, reloads checkpoints, evaluates predictions, computes biomarkers, and draws a trajectory. Temporary checkpoints are deleted when the check finishes. Outputs include `report.json`, prediction CSVs, a metric summary, synthetic biomarkers, and a figure.

The second command generates synthetic clinical cohorts and checks GMM clustering, effect sizes, adjusted odds ratios, all four survival endpoints with three Cox models, XML arousal overlap, explicit epoch alignment, and binned arousal analysis. It uses 10 bootstrap repetitions and 80-DPI figures to keep the check small; research defaults remain 500 repetitions and 800 DPI. The third command checks participant grouping across visits, preservation of source arrays, and the remaining figure interfaces. These checks validate execution and interfaces, **not the manuscript's numerical results**.

## Train and evaluate with public-cohort data

### 1. Prepare ECG epochs

Obtain the required recordings and annotations separately from the [National Sleep Research Resource](https://sleepdata.org/). Dataset URLs and precise input schemas are in [DATA_FORMATS.md](docs/DATA_FORMATS.md).

Configure the example directories at the bottom of the corresponding original preprocessing script, then run it:

```bash
python preprocessing/shhs.py
python preprocessing/mesa.py
python preprocessing/mros.py
python preprocessing/cfs.py
```

These scripts resample to 100 Hz, filter and normalize ECG, align sleep-stage labels, and save 30-second epochs. Their cohort-specific trimming and assumptions are preserved. In particular, keep track of original XML epoch indices when epochs are removed; see the alignment notes before using the arousal analysis.

Add the original nine spectral and thirty wavelet features using a separate output directory:

```bash
python tools/run.py frequency-features \
  --input data/epochs/shhs --output data/epochs_with_features/shhs
```

Repeat for the other cohorts. The portable entry point only requires `x` and preserves all existing NPZ fields. The original `preprocessing/fre_feature.py` batch program additionally expects event-label fields and updates files in place; the command above is the supported staging-only interface.

### 2. Split participants once

Create a CSV manifest with **exactly** these columns:

```csv
cohort,participant_id,epoch_path,feature_path
shhs,example_participant,data/epochs_with_features/shhs/shhs1-example.npz,data/features/shhs/shhs1-example_features.npz
```

Provide one row per recording, a stable participant ID shared across visits, and the planned feature output path. The example row illustrates the schema; an internal cohort needs at least five participants for a three-way split.

```bash
python tools/split.py --manifest /path/to/recordings.csv --output splits --seed 42
```

SHHS, MESA, and MrOS are split independently by participant in a 60/20/20 ratio. CFS is placed entirely in `external_cfs_paths.txt`. The tool writes identical assignments for epoch and feature lists plus `assignments.csv`. It does not recreate the unavailable historical study split. Do not independently re-split extracted features. The original `sdi/split_data.py` is retained for provenance but splits **files**, so it is only appropriate when there is exactly one recording per participant.

### 3. Pretrain the CNN

```bash
python backbone/cnn/train_cnn.py \
  --train_dir splits/epochs/train_paths.txt \
  --val_dir splits/epochs/val_paths.txt \
  --model_save_dir checkpoints/backbone_cnn.pth \
  --final_model_save_dir checkpoints/backbone_cnn_final.pth \
  --batch_size 256 --num_epochs 50
```

Despite the argument names, `--train_dir` and `--val_dir` are **text files listing NPZ paths**, and the two save arguments are **checkpoint filenames**. For a small dataset, reduce `--batch_size`: the original loaders use `drop_last=True`. For multi-GPU CNN training, prefix the same script and arguments with `torchrun --standalone --nproc_per_node=N`.

### 4. Extract CNN embeddings

```bash
python tools/run.py extract \
  --input data/epochs_with_features/shhs \
  --output data/features/shhs \
  --checkpoint checkpoints/backbone_cnn.pth
```

Repeat for MESA, MrOS, and CFS. Output names append `_features.npz`. Extraction preserves labels and skips recordings longer than 1,680 epochs, as in the original code. Reconcile skipped files against **all paired epoch/feature lists** before proceeding; retain the same participant assignments.

### 5. Pretrain the staging Transformer

Edit `configs/train_transformer.json`, then launch with one or more CUDA GPUs:

```bash
torchrun --standalone --nproc_per_node=1 tools/run.py train-transformer \
  --config configs/train_transformer.json
```

The example uses one recording per batch for memory and padding considerations. The original backbone script's default of 64 is retained in its source. Its checkpoint contains the feature extractor plus a five-class classifier; SDI adaptation intentionally discards that classifier.

### 6. Train the SDI heads

Edit `configs/train_sdi.json` to point to the pretrained Transformer and the same feature split:

```bash
python tools/run.py train-sdi --config configs/train_sdi.json
```

The default SDI configuration uses a 15-epoch window, stride 1, hidden dimension 512, 8 attention heads, 3 Transformer layers, dropout 0.1, batch size 1, Adam at `1e-3`, up to 100 epochs, and patience 5. Only the two newly added heads are trainable. The objective is REM cross-entropy plus `0.5 ×` the original pair-margin ranking loss. The best checkpoint is saved as `checkpoints/sdi/best.pth`.

### 7. Evaluate and export continuous depth

```bash
python tools/run.py evaluate --config configs/evaluate.json
```

For CFS, copy the configuration and set `test_list` to `splits/features/external_cfs_paths.txt` and `out_dir` to `outputs/predictions/cfs`. Set `n_workers` to 0 if multiprocessing is unavailable. Evaluation falls back to CPU when CUDA is unavailable.

Each recording produces a CSV with REM probability, raw depth, normalized depth, smoothed depth, and reference stages. `summary.txt` reports REM metrics, non-REM/Wake depth ordering, and 200-resample bootstrap confidence intervals. Internal cohort grouping is inferred from filenames; CFS results are reported under `ALL` when evaluated separately. Check the success/failure counts and `error_log.txt` before using outputs.

**Evaluation requires reference stage labels.** The original normalization uses the 5th and 95th percentiles of raw depth among reference non-REM/Wake epochs. This release does not present that evaluation path as label-free deployment.

## Downstream analyses and figures

See [ANALYSES.md](docs/ANALYSES.md) for complete commands and required clinical inputs. The portable entry point lists all commands:

```bash
python tools/run.py --help
python tools/run.py biomarkers \
  --input outputs/predictions/shhs \
  --output outputs/biomarkers/shhs_sdi_features.csv
```

| Manuscript component | Implementation |
| --- | --- |
| Table 1: public-cohort SDI/REM evaluation | `sdi/test.py` |
| Figure 2: whole-night hypnogram and SDI | `figures/overnight.py` |
| Figure 3: within-stage ECG examples | `figures/intra_stage.py` |
| Figure 4: arousal-linked SDI decrease | `analysis/arousal_xml.py`, `tools/align_arousal.py`, `analysis/arousal.py` |
| Figure 5 and related phenotype comparisons | `analysis/biomarkers.py`, `analysis/clustering.py` |
| Figure 6: SHHS mortality analyses | `analysis/survival.py` |
| Appendix B / Figure 8: stage distributions | `figures/stage_distribution.py` |
| Appendix D–F: model, objective, biomarkers | `sdi/`, `backbone/`, `analysis/biomarkers.py` |

BZ-CPAP figures, tables, preprocessing, comparisons, and subject-level material are deliberately excluded. Unrelated device/PSQI experiments, abandoned variants, notebook outputs, and stored study results are also excluded. Retained notebook code is exported to plain Python without outputs.

## Reproducibility and provenance

[IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md) records preserved assumptions and manuscript/code differences. [SOURCE_MAP.md](docs/SOURCE_MAP.md) identifies the retained implementations and dependency sources. [VALIDATION.md](docs/VALIDATION.md) records the checks actually performed and their limits. The original source directory was not edited.

Research calculations have not been adjusted to force agreement with manuscript values. Exact numerical reproduction also needs the original participant split, data versions, trained parameters or equivalent retraining, and reconciliation of the documented method differences. These are distinct from successfully running the software.

## Citation and code availability

Please cite the accompanying ECG-SDI manuscript. Publication venue and DOI are not assigned in this repository. The sleep-staging backbone follows the authors' **Holter-to-Sleep** implementation; the Net1D source retains the original Shenda Hong attribution.

A manuscript-ready code-availability paragraph is provided in [CODE_AVAILABILITY.md](docs/CODE_AVAILABILITY.md). No LICENSE file has been added, at the repository owner's request. The repository has been prepared locally; publication to the remote repository is a separate step.

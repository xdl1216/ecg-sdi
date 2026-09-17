# Source map

Paths below are relative to the original SDI source directory. Only the listed code was retained; original data and outputs were not copied. Source SHA-256 values and normalized function/class structure checks are recorded in `source_manifest.json`. The comparison ignores textual constants, allowing path, documentation, and message translations; it preserves numerical constants and executable structure within all copied functions/classes.

| Release file | Original source |
| --- | --- |
| `sdi/net1d.py` | `code/net1d.py` |
| `sdi/model_transformer.py` | `code/model_transformer.py` |
| `sdi/dataset_sliding.py` | `code/dataset_sliding.py` |
| `sdi/loss.py` | `code/loss.py` |
| `sdi/train.py` | `code/train.py` |
| `sdi/test.py` | `code/test.py` |
| `sdi/feature_extraction.py` | `code/feature_extraction.py` |
| `sdi/split_data.py` | `code/split_data.py` |
| `analysis/biomarkers.py` | `cluster_survival/feature.py` |
| `analysis/clustering.py` | `ECG_SDI/cluster_survival/code/combine_v2.py` |
| `analysis/survival.py` | `ECG_SDI/cluster_survival/code/shhs_survival_analysis_sdi.py` |
| `analysis/arousal_xml.py` | `sdi_arousal/proc_xml.py` |
| `analysis/arousal.py` | `ECG_SDI/arousal_data_code/code/analysize.py` |
| `figures/overnight.py` | `code/huatu.ipynb#3` |
| `figures/stage_distribution.py` | `code/work.ipynb#5` |
| `figures/intra_stage.py` | `case/case.ipynb#0` |
| `preprocessing/shhs.py` | `../ss/nsrr_ss/shhs.py` |
| `preprocessing/mesa.py` | `../ss/nsrr_ss/mesa.py` |
| `preprocessing/mros.py` | `../ss/nsrr_ss/mros.py` |
| `preprocessing/cfs.py` | `../ss/nsrr_ss/cfs.py` |
| `preprocessing/fre_feature.py` | `../ss/nsrr_ss/fre_feature.py` |
| `backbone/cnn/train_cnn.py` | `../../Holter-to-Sleep/sleep_staging/cnn/train_cnn.py` |
| `backbone/cnn/data_utils.py` | `../../Holter-to-Sleep/sleep_staging/cnn/data_utils.py` |
| `backbone/cnn/net1d.py` | `../../Holter-to-Sleep/sleep_staging/cnn/net1d.py` |
| `backbone/transformer/train.py` | `../../Holter-to-Sleep/sleep_staging/transformer/train.py` |
| `backbone/transformer/dataset_sliding.py` | `../../Holter-to-Sleep/sleep_staging/transformer/dataset_sliding.py` |
| `backbone/transformer/model_transformer_window.py` | `../../Holter-to-Sleep/sleep_staging/transformer/model_transformer_window.py` |

`#N` denotes the zero-based notebook cell. Those cells were exported without outputs or notebook metadata.

## Selection rationale

- `sdi/` retains the active CNN feature extraction, Transformer, two-head adaptation, exact ranking loss, evaluation, and original file splitter.
- The combined eight-feature clustering script and newer eight-feature survival script were retained. Seven-feature alternatives, duplicate figure variants, and the exploratory feature-subset search were excluded. The manuscript/code differences are documented, rather than silently reconciled.
- The within-stage notebook cell was retained because it supports explicit three-epoch selection and the paper-style ECG grid. Earlier automatic quantile-based variants were excluded.
- The overnight notebook cell includes REM-colored depth, metadata, and the reported style of AUC annotations. The stage-distribution cell supplies the four-cohort appendix plot.
- Public NSRR preprocessing was recovered from the sibling sleep-staging project because it is an upstream dependency absent from SDI itself. The local curated Holter-to-Sleep staging implementation supplies compatible CNN/Transformer pretraining. Sleep-event models and web interfaces were not included.
- BZ-CPAP processing, treatment comparisons, all private clinical material, device/PSQI experiments outside this manuscript, historical splits, stored figures/tables, and weights were excluded.
- All Python scripts and notebook cell inventories in the original SDI directory were reviewed for scope, imports, paths, and duplicated implementations. The original PDF was read locally; it is not redistributed.

## Attribution

The Net1D source retains its original Shenda Hong attribution. The staging backbone originates from the authors' local Holter-to-Sleep implementation. No new LICENSE file was added, as requested by the repository owner.

## Added support code

`tools/run.py`, `tools/split.py`, and `tools/align_arousal.py` provide portable execution and explicit data interfaces. `tools/smoke_test.py`, `tools/check_analysis.py`, and `tools/check_interfaces.py` generate disposable synthetic inputs and validate execution. These are release support utilities, not alternative implementations of the research model or estimators.

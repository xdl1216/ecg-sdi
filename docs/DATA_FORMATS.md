# Data formats

No real or derived participant data are included. Obtain data separately from the NSRR project pages for [SHHS](https://sleepdata.org/datasets/shhs), [MESA](https://sleepdata.org/datasets/mesa), [MrOS](https://sleepdata.org/datasets/mros), and [CFS](https://sleepdata.org/datasets/cfs).

## Raw recordings and original preprocessing

Place EDF recordings and corresponding `*-nsrr.xml` annotation files in separate directories. Example defaults are `data/raw/<cohort>/edf` and `data/raw/<cohort>/annotations`. MrOS expects `visit1/` and `visit2/` subdirectories under both. Edit the bottom-of-file paths to match your downloaded layout. Original channel selection is:

| Cohort | ECG channels |
| --- | --- |
| SHHS | ECG |
| MESA | ECG2, ECG1, EKG |
| CFS | ECG2, ECG1 |
| MrOS | ECGR, ECG R, ECG |

The original extraction assumes stage annotations and waveforms share a time origin. Verify that the first stage starts at recording time zero, annotations cover the signal, stage labels are recognized, and the recording has sufficient complete epochs. The source removes the first and last 60 epochs (MrOS only when more than 120 epochs are available), and removes invalidly labelled epochs. Preserve the retained-to-original epoch mapping outside the NPZ if you need event alignment. Nonzero annotation origins, missing stage intervals, and fallback channel behavior need dataset-level review; this release does not silently change them.

## Epoch NPZ

One file per recording:

| Key | Shape | Meaning |
| --- | --- | --- |
| `x` | `(T, 1, 3000)` | Finite normalized ECG; 100 Hz, 30 seconds per epoch |
| `y` | `(T,)` | Integer stage: W=0, N1=1, N2=2, N3=3, REM=4 |
| `freq_features` | `(T, 1, 39)` | Nine spectral features followed by thirty wavelet features |

The frequency-feature command adds `freq_features`; `x` and `y` must already align. Never supply flat or invalid ECG without reviewing the resulting spectral ratios. Other original event fields may be present but are not used by the staging or SDI models.

The original full `fre_feature.py` batch entry point expects `arousal`, `respiratory`, `hypopnea`, and `osa` as well as `x` and `y`. The portable wrapper calls the unchanged feature functions and preserves existing fields, so those unused event fields are unnecessary.

## Feature NPZ

| Key | Shape | Meaning |
| --- | --- | --- |
| `features` | `(T, 1152)` | CNN time-domain embedding (1024) plus feature-branch embedding (128) |
| `labels` | `(T,)` | Unchanged reference stages |

The original extractor skips `T > 1680`. A 15-epoch window produces `L = T - 14` predictions. Use at least 19 input epochs for the provided evaluation pipeline so that its five-point moving average fits the output. The positional embedding supports at most 2048 output windows. Training uses one complete recording per item, not one window per item.

## Prediction CSV

`epoch` is zero-based **within the cropped prediction sequence**, not the original EDF. Other columns are `p_rem`, `rem_pred`, `depth_score`, `depth_score_norm`, `depth_score_norm_smooth`, `depth_label`, `stage`, and `nrem_label`. The last column is 1 for REM and 0 otherwise despite its historical name.

`depth_score_norm` is used for biomarkers and most analyses. With a 15-epoch window, prediction row 0 corresponds to retained NPZ epoch 7. If the original preprocessing trimmed 60 epochs and no other epoch was removed, this corresponds to original XML epoch 67. Do not assume that offset if gaps or other trimming occurred.

## Biomarker CSV

One row per recording: `filename, AP, CV, RB, RB03, SK, APPe, DETRf, MDR, PR`.

Clustering loaders infer participant IDs from `filename`, using names such as `shhs1-<numeric-id>_features.csv`, `cfs-visit5-<numeric-id>_features.csv`, and `mros-visit1-<two-letters-and-digits>_features.csv`. Keep NSRR recording naming consistent; the illustrative IDs are placeholders.

## Clinical CSV inputs

The selected clustering implementation reads the following files from `--clinical-dir`. Place the matching generated biomarker tables alongside them.

| File | Fields used |
| --- | --- |
| `shhs1-dataset-0.20.0.csv` | `nsrrid, age_s1, bmi_s1, gender, slpeffp, slplatp, htnderv_s1, parrptdiab, ahi_a0h4, ltdp10, rest10, diffa10` |
| `shhs-cvd-summary-dataset-0.19.0.csv` | `nsrrid, any_cvd`; survival additionally uses `vital, chd_death, cvd_death, censdate` |
| `cfs-visit5-dataset-0.7.0.csv` | `nsrrid, age, bmi, sex, slpeffp, slplatp, htn, diadiag, cvd, ahi_a0h4, slpqua, desslp, easlp, difbak` |
| `mros-visit1-dataset-0.6.0.csv` | `nsrrid, vsage1, hwbmi, poslpeff, posllatp, mhbp, mhdiab, poahi3, poxqual1, poxqual3, poxfall`; optional `gender` |
| `shhs_sdi_features.csv` | Biomarker table for SHHS |
| `cfs_sdi_features.csv` | Biomarker table for CFS |
| `mros_sdi_features.csv` | Biomarker table for MrOS |

Survival also uses `race`, a smoking-related column selected by the original name-matching heuristic, and available `timest1, timest2, timest34, timerem` fields for total sleep time. Review these variable definitions and units for your data version. Clustering can fall back to SHHS CVD version 0.20.0; the survival script explicitly reads version 0.19.0. Missing clinical fields must not be silently interpreted as verified negative outcomes.

## Plot metadata and arousal inputs

The overnight plot accepts metadata with `filename, ahi, osa_label, ap`. `filename` should match a prediction CSV stem; `osa_label` is 1 for OSA and 0 for the figure's healthy category. These are figure annotations, not GMM subtype labels. An example schema is `shhs1-example_features,8.0,1,0.5`; use CFS filenames for the original CFS figure title template.

The XML parser outputs `epoch_index, arousal`. The alignment tool requires a separate CSV containing `original_epoch`, with one row per **retained NPZ input epoch**, in the original order. The joined analysis files contain `depth_score_norm, arousal_p` and retain both prediction and original epoch indices.

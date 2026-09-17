# Preserved implementation and reproducibility limits

This release preserves the supplied research calculations. Comments/docstrings and user-facing messages were translated into English; machine-specific paths were replaced with example project paths. Obsolete commented-out implementations were omitted. Three relevant notebook cells were exported as Python scripts without outputs. No real participant data, result tables, figures, or checkpoints were copied.

## Packaging changes

- `tools/run.py` adds configuration loading, basic input validation, directory creation, and commands around the original functions. Statistical CSV exports are additional outputs, not modified estimators.
- `tools/split.py` is an added participant-level splitter. The original file-level splitter remains available, unchanged apart from text/path sanitization. Split assignments are shared between raw epoch and extracted-feature lists; CFS is never used for development.
- `tools/align_arousal.py` adds a join through an explicitly supplied original-epoch map. It makes the existing window offset and preprocessing removals explicit.
- The final example call in `analysis/arousal_xml.py` is guarded by `if __name__ == '__main__'` to avoid processing files when imported by the CLI. The XML calculation is unchanged.
- Hard-coded participant selection in the within-stage example was replaced by an illustrative ID and epoch numbers. Real case selections are not distributed.
- The example Transformer JSON uses batch size 1; the copied source keeps its original default of 64. Other model/training defaults are retained.

The added smoke checks train disposable synthetic models. They neither ship nor substitute pretrained research weights.

## Model and training behavior

The CNN generates a 1024-dimensional waveform representation and 128-dimensional handcrafted-feature representation. Their concatenation yields 1152 dimensions. The Transformer flattens each 15-by-1152 context window before projection, then attends over the sequence of windows. Its learned positional embedding has 2048 entries.

The SDI loss is cross-entropy for REM/non-REM plus 0.5 times `PairMarginRankLoss`. Ranking margins are 1.0 for W/N1, 1.5 for W/N2, 3.0 for W/N3, 0.5 for N1/N2, 2.0 for N1/N3, and 1.5 for N2/N3. REM pairs are masked. Equal-label pairs and masked pairs contribute zero but remain in the original mean's denominator. All pairs are constructed, so cost grows quadratically with the number of epochs.

Freezing uses `requires_grad=False`. The original training function calls `model.train()`, so Transformer dropout remains active during head training even though backbone weights are frozen. Padding labels are ignored in losses, but the original Transformer does not receive a padding attention mask. One recording per batch avoids cross-recording length padding. These details were not silently altered.

The original checkpoint loaders use `strict=False`. A staging Transformer checkpoint is expected to yield only `classifier.weight` and `classifier.bias` as unused keys when initializing the SDI backbone. An SDI checkpoint should load with no missing or unexpected keys. Inspect the printed results; an unrelated checkpoint is not valid just because loading continues.

The original SDI distributed loop does not aggregate validation losses across ranks before checkpoint selection. The staging Transformer loop likewise uses rank-local validation losses. Single-GPU runs avoid that issue. Distributed launches have not been validated in this release.

## Evaluation and alignment

Reference stage labels are required for the provided evaluation. Per-night normalization selects reference W/N1/N2/N3 epochs, uses the 5th/95th percentiles of their depth scores, scales and clips to [0,1]. It uses all epochs only when none are non-REM/Wake. Label-free device experiments are outside this manuscript release and were excluded.

The five-point moving average uses `np.convolve(..., mode='same')`, retaining its edge behavior. SDI–stage correlation uses raw scores on W/N1/N2/N3. Bootstrap intervals resample pooled epochs (200 repetitions), not participants. The concordance calculation retains its tie handling and pair sampling. CFS has no dedicated result key and is reported as ALL in a separate evaluation run.

Fifteen-epoch windows discard the first and last seven **retained input epochs**. Original EDF preprocessing additionally trims 60 epochs at each end and can remove invalid stage epochs. Thus a constant offset of seven is sufficient only between the prediction CSV and its immediate NPZ input. It is not generally sufficient between predictions and raw XML annotations. The explicit mapping join must account for all earlier removals.

## Biomarkers and manuscript wording

The actual retained `analysis/biomarkers.py` calculations are:

| Metric | Calculation in the supplied source |
| --- | --- |
| AP | Trapezoidal area of all retained normalized SDI values, divided by their count |
| RB / RB03 | Fraction of all retained values below 0.2 / 0.3 |
| CV | Population standard deviation divided by mean plus `1e-6` |
| SK | `scipy.stats.skew` with defaults |
| APPe | `antropy.app_entropy` with defaults |
| DETRf | `antropy.detrended_fluctuation` |
| MDR | Mean normalized SDI of reference REM epochs; zero if none are present |
| PR | Reference REM count divided by reference non-Wake count; zero if there is no sleep |

If staging is absent, MDR/PR are NaN. The manuscript describes AP normalized by total sleep time; the supplied source divides by all retained epochs, including Wake. The manuscript discusses REM-related model outputs, whereas the retained biomarker function uses reference `depth_label` to determine REM and sleep. These are documented differences, not resolved by changing the estimator.

## Clustering and clinical associations

Multiple source variants coexist. The release retains `ECG_SDI/cluster_survival/code/combine_v2.py`, which uses the eight biomarkers shown in the manuscript table and plots the three cohorts together. Older individual-cohort scripts use seven features without RB; the exploratory feature-combination search is excluded. The available files alone do not prove which exact variant generated each submitted table value.

The selected code standardizes available features and uses a two-component Gaussian mixture with seed 42. It orients subtype 1 using higher mean AHI, with the source's alternative score fallback if AHI is unavailable. This naming step uses AHI after clustering.

Logistic regressions in the retained source adjust for age, BMI, and sex when available (sex is omitted for MrOS and when it is the outcome). **Sleep efficiency and sleep latency are not covariates**, although the manuscript says they are included. The code uses scikit-learn's default regularized logistic regression and 500 bootstrap samples. It returns effect estimates and confidence intervals, not all manuscript table P values. No covariates, penalties, or sample filtering were changed to reconcile the manuscript.

The combined plot expects all three cohorts. Degenerate inputs, a missing clinical field, one-class outcomes, or a bootstrap percentile interval that excludes its point estimate can cause the unchanged analysis or error-bar plotting to fail. Inspect inputs and statistical outputs rather than interpreting a skipped result as a null association.

## Survival

The retained source uses eight features and the three adjustment levels in the newer survival implementation. Model 1 includes subtype, age, sex, and race if available. Model 2 adds BMI, hypertension, diabetes, and a smoking variable. Model 3 adds AHI and positive total sleep time. Constant covariates are removed and Cox fitting uses a penalty of `1e-4`.

All-cause death is `vital == 0`. CHD and CVD use `chd_death` and `cvd_death`. The additional endpoint named MACE is **the union of those two fatal endpoints**, not a general adjudicated composite including nonfatal events. The code infers whether censoring time is in days by whether its maximum exceeds 1000. Smoking is selected by the first column containing `smok`, `pack`, or `cigar`. Verify definitions, units, and missing-value handling against the downloaded dataset before scientific interpretation.

## Arousal and figures

For multiple events within an epoch, the original XML parser takes the **maximum individual overlap fraction**, not the total union duration. The arousal analysis clips previous-minus-current SDI to [0,1], so non-decreases join the first bin; bin intervals are equal-width. CIs are normal-approximation intervals, and the reported correlation is between bin means. These details can differ from a general description of total arousal duration.

The overnight plot recomputes TST and sleep efficiency on retained prediction rows, not the complete clinical recording. Its plotted AUC is unnormalized trapezoidal area. The within-stage ECG plot retains the original `ECG (mV)` label even though preprocessing amplitude-normalizes the signal; normalized values should not be interpreted as calibrated millivolts. Figure output names, styling, and original calculations are preserved.

## What successful execution establishes

The synthetic checks establish that the copied implementations and supplied interfaces execute together with the documented dependencies. They do not establish scientific validity, recreate historical train/test assignments, reproduce manuscript performance, validate CUDA/DDP behavior, or replace testing on properly accessed NSRR EDF/XML and clinical data.

# Analyses and figures

Run from the repository root after generating prediction CSVs. Commands use the unchanged research functions through a separate CLI. All inputs shown below are user-supplied or generated locally.

## Biomarkers and clustering

```bash
python tools/run.py biomarkers --input outputs/predictions/shhs --output data/clinical/shhs_sdi_features.csv
python tools/run.py biomarkers --input outputs/predictions/cfs --output data/clinical/cfs_sdi_features.csv
python tools/run.py biomarkers --input outputs/predictions/mros --output data/clinical/mros_sdi_features.csv
python tools/run.py clustering --clinical-dir data/clinical --output outputs/clustering
```

Put the NSRR clinical tables described in [DATA_FORMATS.md](DATA_FORMATS.md) in `data/clinical/`. The clustering command processes all three cohorts, standardizes eight SDI features (`AP, RB, CV, SK, APPe, DETRf, MDR, PR`), fits a two-component GMM, aligns the disturbed group using mean AHI, computes the original statistics, and saves cohort-level CSVs and a combined forest plot. All three cohorts are required by the combined plot.

The CSV exports added by the wrapper contain subtype assignments and the calculated statistics. They are generated artifacts, not bundled study results. For a small test use `--bootstraps 10`; the default is the source's 500 repetitions. The selected implementation returns effect sizes, odds ratios, and bootstrap intervals; it does not generate every summary and P-value column displayed in the manuscript's supplementary table.

## SHHS survival

```bash
python tools/run.py survival \
  --clinical-dir data/clinical \
  --features data/clinical/shhs_sdi_features.csv \
  --output outputs/survival
```

The command fits the original all-cause, fatal CHD, cardiovascular death, and combined fatal-endpoint models, saves individual Kaplan–Meier plots, and exports `cox_models.csv`. For the original four-panel layout, configure `BASE_PATH`, `SDI_FEATURES_PATH`, and `OUTPUT_DIR` in `analysis/survival.py`, then run that file directly. The combined endpoint retains the source's historical MACE name; its exact definition is in the implementation notes.

## Arousal analysis

```bash
python tools/run.py arousal-xml \
  --input data/raw/mesa/annotations --output outputs/arousal/mesa

python tools/align_arousal.py \
  --predictions outputs/predictions/mesa/mesa-sleep-example_features.csv \
  --arousal outputs/arousal/mesa/mesa-sleep-example-nsrr_arousal.csv \
  --epoch-map /path/to/mesa-sleep-example_epoch_map.csv \
  --output outputs/arousal_aligned/mesa/mesa-sleep-example.csv

python tools/run.py arousal --input outputs/arousal_aligned/mesa
```

Repeat the join per recording, using its actual annotation basename and original-epoch mapping. The epoch map has a single `original_epoch` column and one row per **retained input NPZ epoch**. It must account for all preprocessing removal, including first/last-60 trimming and invalid stage gaps. The tool adds the window-center offset and joins by explicit epoch index. It never assumes rows still match after preprocessing.

The original arousal plot is saved as `mros1_fixed_width_ci_plot.png` in the working directory, irrespective of cohort. Move or rename each generated figure before running another cohort, or run from separate working directories with absolute input and script paths. The original title and output naming are preserved.

## Whole-night curves

Prepare the metadata columns `filename, ahi, osa_label, ap`, where filenames match the CFS prediction stems. Clinical AHI and a defined OSA indicator must be supplied; AP comes from the generated biomarker table.

```bash
python tools/run.py overnight \
  --input outputs/predictions/cfs \
  --metadata data/clinical/cfs_plot_metadata.csv \
  --output outputs/figures/overnight --samples 5
```

The figure uses the original hypnogram, REM coloring, SDI, AUC, and summary annotations. Healthy/OSA figure annotations use `osa_label` and are separate from GMM phenotype labels. This produces the original figure style; the published case selection is not reconstructed from missing identifiers and data.

## Within-stage ECG examples

```bash
python tools/run.py intra-stage \
  --predictions outputs/predictions/cfs --epochs-dir data/epochs_with_features/cfs \
  --subject 000001 --stage 2 --epochs 10 20 30 \
  --output outputs/figures/intra_stage
```

Replace the example subject and epoch indices with valid selections from your data. Epoch indices refer to prediction CSV rows. The original plotting function adds seven to access the corresponding retained ECG epoch. It shows the actual stage of each selected row; verify that all selected stages match the intended comparison. Stage codes are W=0, N1=1, N2=2, N3=3, REM=4. Amplitudes in the input have already been normalized; see the note about the original axis label.

## Stage distributions

```bash
python tools/run.py stage-distribution \
  --input outputs/predictions/internal outputs/predictions/cfs \
  --output outputs/figures/stage_distribution.png
```

The original implementation identifies cohorts from filenames and displays REM as R. Inputs need `stage` and `depth_score_norm`. Missing cohorts appear as empty panels; inspect the reported row counts.

# Validation

Validated locally on 2026-09-17 with Python 3.10, PyTorch 2.5.1, NumPy 1.26.4, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, Matplotlib 3.10.7, and the additional versions in `requirements.txt`. Testing used CPU execution in an isolated virtual environment that inherited existing packages and installed missing dependencies. `pip check` reported no broken requirements. A clean installation on a second machine has not been tested.

## Checks performed

| Check | Result |
| --- | --- |
| Compile all release Python source files | Passed |
| CLI command discovery and help | Passed |
| ECG filtering/normalization and 39 handcrafted features on synthetic input | Passed |
| Original CNN optimization step, checkpoint save/reload, feature extraction | Passed |
| Original staging Transformer optimization step | Passed |
| SDI optimization and validation; backbone receives no gradients | Passed |
| SDI checkpoint reload, inference, output alignment, metrics and bootstrap CIs | Passed |
| Nine biomarkers, including approximate entropy and DFA | Passed |
| Three clinical cohort loaders and eight-feature GMM | Passed |
| Continuous effect sizes, adjusted ORs, bootstrap and forest plot | Passed |
| Four survival endpoints, three Cox models per endpoint, KM plots and log-rank tests | Passed |
| XML boundary-crossing arousal events and maximum-overlap behavior | Passed |
| Explicit original-epoch join with seven-epoch window offset | Passed |
| Arousal bins, CIs, regression and plotting | Passed |
| Participant split determinism, repeated-visit grouping, CFS exclusion from training | Passed |
| Frequency-feature CLI preserves input file bytes and signal arrays | Passed |
| Whole-night, within-stage, and four-cohort distribution figures | Passed |
| Function/class computational structure in all 27 copied source modules | Preserved after ignoring textual constants |
| Original source directory inventory, sizes, and modification times | Unchanged: 27,022 files |
| Original Python and notebook SHA-256 content checks | Matched: 51 files |
| Release scan for participant data, binary results, model weights and machine-specific paths | Passed |

The figure checks reduce image DPI, and the downstream statistical checks use ten bootstrap repetitions. They do not alter the original research defaults. Temporary model checkpoints are removed automatically. No historical or private study data were used in these checks.

## Re-run

From the repository root, after installation:

```bash
export MPLBACKEND=Agg
python tools/smoke_test.py --output outputs/smoke
python tools/check_analysis.py --output outputs/analysis_check
python tools/check_interfaces.py --output outputs/interface_check
```

The commands generate their own inputs and write JSON reports. A sanitized copy of the observed pass reports is in [validation_results.json](validation_results.json).

## Boundaries

Full-cohort retraining, exact manuscript metrics and case selection, original participant splits, CUDA/distributed execution, and ingestion of real NSRR EDF recordings were not validated. Synthetic signal preprocessing was exercised, but that does not verify every EDF channel/annotation convention or clinical variable definition. Original algorithms were not modified to resolve the manuscript/code differences listed in [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md).

The original source emits some library deprecation warnings, including Seaborn's palette-without-hue warning and PyTorch AMP/checkpoint-loading warnings. These did not prevent the documented tests from passing. The pinned dependency versions retain the interfaces used by the code.

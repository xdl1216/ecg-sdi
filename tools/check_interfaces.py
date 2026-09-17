"""Validate participant splits, feature CLI, and remaining figures on synthetic data."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
os.environ.setdefault('MPLBACKEND', 'Agg')
from run import ROOT, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/interface_check'))
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import pandas as pd
    import matplotlib.figure
    save = matplotlib.figure.Figure.savefig
    def small_save(self, *a, **kw):
        kw['dpi'] = 80
        return save(self, *a, **kw)
    matplotlib.figure.Figure.savefig = small_save
    rng = np.random.default_rng(42)
    checks = []
    with tempfile.TemporaryDirectory(prefix='ecg-sdi-interfaces-') as temp:
        tmp = Path(temp)
        rows = []
        for cohort in ['shhs', 'mesa', 'mros', 'cfs']:
            for subject in range(10):
                for visit in range(2):
                    raw = tmp / f'{cohort}-{subject}-{visit}.npz'
                    np.savez(raw, x=np.zeros((1, 1, 3000)), y=np.zeros(1, dtype=int))
                    rows.append(dict(cohort=cohort, participant_id=str(subject), epoch_path=str(raw),
                                     feature_path=str(tmp / f'{raw.stem}_features.npz')))
        manifest = tmp / 'manifest.csv'
        pd.DataFrame(rows).to_csv(manifest, index=False)
        command = [sys.executable, str(ROOT / 'tools/split.py'), '--manifest', str(manifest), '--output', str(tmp / 'splits')]
        subprocess.run(command, check=True)
        assignments = pd.read_csv(tmp / 'splits/assignments.csv')
        assert assignments.groupby(['cohort', 'participant_id']).split.nunique().max() == 1
        assert set(assignments.loc[assignments.cohort == 'cfs', 'split']) == {'external_cfs'}
        assert assignments.loc[assignments.cohort == 'shhs', 'split'].value_counts().to_dict() == {'train': 12, 'val': 4, 'test': 4}
        first = (tmp / 'splits/assignments.csv').read_bytes()
        subprocess.run(command, check=True)
        assert first == (tmp / 'splits/assignments.csv').read_bytes()
        checks.append('repeatable participant splits; paired visits together; CFS held out')
        epochs = tmp / 'epochs'
        epochs.mkdir()
        x = rng.normal(size=(50, 1, 3000))
        source = epochs / 'cfs-visit5-000001.npz'
        np.savez_compressed(source, x=x, y=np.arange(50) % 5)
        before = source.read_bytes()
        subprocess.run([sys.executable, str(ROOT / 'tools/run.py'), 'frequency-features', '--input', str(epochs),
                        '--output', str(tmp / 'frequency')], check=True)
        with np.load(tmp / 'frequency' / source.name) as data:
            assert data['freq_features'].shape == (50, 1, 39)
            assert np.array_equal(data['x'], x)
        assert before == source.read_bytes()
        checks.append('frequency CLI preserves source arrays and writes the required shape')
        predictions = tmp / 'predictions'
        predictions.mkdir()
        df = pd.DataFrame(dict(epoch=np.arange(36), depth_label=np.arange(36) % 5,
            depth_score_norm=rng.uniform(size=36), stage=np.array(['W', 'N1', 'N2', 'N3', 'REM'])[np.arange(36) % 5]))
        df.to_csv(predictions / 'cfs-visit5-000001_features.csv', index=False)
        plot = load('figures/intra_stage.py')
        plot.CSV_DIR, plot.NPZ_DIR, plot.OUT_DIR = str(predictions), str(epochs), str(output)
        loaded, signals = plot.load_data('000001')
        assert np.array_equal(plot.get_raw_signal(signals, 0), x[7, 0])
        plot.plot_custom_intra_stage(loaded, signals, '000001', 2, [2, 7, 12], ['Shallow', 'Medium', 'Deep'])
        for cohort in ['shhs1', 'mesa-sleep', 'mros-visit1']:
            df.to_csv(predictions / f'{cohort}-example_features.csv', index=False)
        distribution = load('figures/stage_distribution.py')
        distribution.INPUT_DIRS = [str(predictions)]
        distribution.OUTPUT_IMAGE_PATH = str(output / 'stage_distribution.png')
        cohorts = distribution.load_and_group_data()
        assert all(len(value) == 36 for value in cohorts.values())
        distribution.plot_boxplots(cohorts)
        checks.append('within-stage waveform alignment and figure; four-cohort stage distributions')
    report = dict(status='passed', data='synthetic only', checks=checks)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

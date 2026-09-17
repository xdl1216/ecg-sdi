"""Portable entry points around the original research implementations."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    path = ROOT / relative
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paths_list(filename):
    paths = [Path(line.strip()) for line in Path(filename).read_text().splitlines() if line.strip()]
    if not paths:
        raise ValueError(f'Empty recording list: {filename}')
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def check_features(filename, window):
    import numpy as np
    for path in paths_list(filename):
        with np.load(path, allow_pickle=False) as z:
            x, y = z['features'], z['labels']
            if x.ndim != 2 or x.shape[1] != 1152 or y.shape != (len(x),):
                raise ValueError(f'{path}: expected features (T,1152) and labels (T,)')
            if not window + 4 <= len(x) <= 2048 + window - 1:
                raise ValueError(f'{path}: need at least {window + 4} epochs and at most 2048 windows')
            if not np.isfinite(x).all() or not np.isin(y, [0, 1, 2, 3, 4]).all():
                raise ValueError(f'{path}: invalid features or stage labels')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['train-sdi', 'evaluate', 'train-transformer']:
        p = sub.add_parser(name)
        p.add_argument('--config', required=True, type=Path)
    p = sub.add_parser('extract')
    p.add_argument('--input', required=True, nargs='+')
    p.add_argument('--output', required=True)
    p.add_argument('--checkpoint', required=True)
    p = sub.add_parser('frequency-features')
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p = sub.add_parser('biomarkers')
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True, type=Path)
    p = sub.add_parser('arousal-xml')
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p = sub.add_parser('arousal')
    p.add_argument('--input', required=True)
    p = sub.add_parser('overnight')
    p.add_argument('--input', required=True)
    p.add_argument('--metadata', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--samples', default=5, type=int)
    p = sub.add_parser('stage-distribution')
    p.add_argument('--input', required=True, nargs='+')
    p.add_argument('--output', required=True, type=Path)
    p = sub.add_parser('intra-stage')
    p.add_argument('--predictions', required=True)
    p.add_argument('--epochs-dir', required=True)
    p.add_argument('--subject', required=True)
    p.add_argument('--stage', required=True, type=int, choices=range(5))
    p.add_argument('--epochs', required=True, nargs=3, type=int)
    p.add_argument('--output', required=True)
    p = sub.add_parser('clustering')
    p.add_argument('--clinical-dir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--bootstraps', default=500, type=int)
    p = sub.add_parser('survival')
    p.add_argument('--clinical-dir', required=True)
    p.add_argument('--features', required=True)
    p.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()

    if args.command in ['train-sdi', 'evaluate', 'train-transformer']:
        relative = {'train-sdi': 'sdi/train.py', 'evaluate': 'sdi/test.py',
                    'train-transformer': 'backbone/transformer/train.py'}[args.command]
        module = load(relative)
        config = json.loads(args.config.read_text())
        unknown = set(config) - set(module.CONFIG)
        if unknown:
            raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
        module.CONFIG.update(config)
        cfg = module.CONFIG
        window = cfg['window_size']
        if window <= 0 or window % 2 == 0:
            raise ValueError('window_size must be a positive odd integer')
        lists = ['test_list'] if args.command == 'evaluate' else ['train_list', 'val_list']
        for key in lists:
            check_features(cfg[key], window)
        if args.command != 'evaluate':
            if set(paths_list(cfg['train_list'])) & set(paths_list(cfg['val_list'])):
                raise ValueError('Training and validation recording lists overlap')
        for key in ['checkpoint', 'pretrained_model_path']:
            if key in cfg and not Path(cfg[key]).is_file():
                raise FileNotFoundError(cfg[key])
        if args.command == 'train-transformer':
            Path(cfg['save_path']).parent.mkdir(parents=True, exist_ok=True)
        module.main()
    elif args.command == 'extract':
        if not Path(args.checkpoint).is_file():
            raise FileNotFoundError(args.checkpoint)
        module = load('sdi/feature_extraction.py')
        module.process_npz_files(args.input, args.output, args.checkpoint)
    elif args.command == 'frequency-features':
        import numpy as np
        module = load('preprocessing/fre_feature.py')
        if args.input.resolve() == args.output.resolve():
            raise ValueError('Use separate input and output directories')
        files = sorted(args.input.glob('*.npz'))
        if not files:
            raise ValueError('No input NPZ files')
        args.output.mkdir(parents=True, exist_ok=True)
        for path in files:
            with np.load(path, allow_pickle=False) as z:
                data = dict(z)
            x = data['x']
            if x.ndim != 3 or x.shape[1:] != (1, 3000):
                raise ValueError(f'{path}: expected x (T,1,3000) at 100 Hz')
            f = [module.compute_freq_features(epoch[0]) + module.compute_wavelet_features(epoch[0]) for epoch in x]
            data['freq_features'] = np.asarray(f)[:, None, :]
            if not np.isfinite(data['freq_features']).all():
                raise ValueError(f'{path}: nonfinite frequency features; inspect flat/invalid ECG')
            np.savez_compressed(args.output / path.name, **data)
    elif args.command == 'biomarkers':
        module = load('analysis/biomarkers.py')
        module.INPUT_FOLDER, module.OUTPUT_FILE = args.input, str(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        module.main()
    elif args.command == 'arousal-xml':
        module = load('analysis/arousal_xml.py')
        module.process_arousal_batch_v2(args.input, args.output)
    elif args.command == 'arousal':
        module = load('analysis/arousal.py')
        module.INPUT_FOLDER = args.input
        module.analyze_fixed_width_with_ci()
    elif args.command == 'overnight':
        module = load('figures/overnight.py')
        module.INPUT_DIR, module.LABEL_FILE = args.input, args.metadata
        module.OUTPUT_DIR, module.NUM_SAMPLES = args.output, args.samples
        module.main()
    elif args.command == 'stage-distribution':
        module = load('figures/stage_distribution.py')
        module.INPUT_DIRS, module.OUTPUT_IMAGE_PATH = args.input, str(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        module.plot_boxplots(module.load_and_group_data())
    elif args.command == 'intra-stage':
        module = load('figures/intra_stage.py')
        module.CSV_DIR, module.NPZ_DIR, module.OUT_DIR = args.predictions, args.epochs_dir, args.output
        Path(args.output).mkdir(parents=True, exist_ok=True)
        df, signals = module.load_data(args.subject)
        module.plot_custom_intra_stage(df, signals, args.subject, args.stage, args.epochs,
                                     ['Shallow', 'Medium', 'Deep'])
    elif args.command == 'clustering':
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler
        module = load('analysis/clustering.py')
        module.BASE_DATA_DIR, module.OUTPUT_DIR = args.clinical_dir, args.output
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        results = {}
        for cohort, loader in [('SHHS', module.load_shhs_data), ('CFS', module.load_cfs_data), ('MROS', module.load_mros_data)]:
            df = loader().dropna(subset=module.sdi_cluster_features).copy()
            x = StandardScaler().fit_transform(df[module.sdi_cluster_features])
            df['subtype'] = GaussianMixture(n_components=2, random_state=42).fit_predict(x)
            results[cohort] = module.run_unified_stats(df, cohort, n_boot=args.bootstraps)
            results[cohort].to_csv(out / f'{cohort.lower()}_statistics.csv', index=False)
            df.to_csv(out / f'{cohort.lower()}_subtypes.csv', index=False)
        module.plot_combined_forest(results)
    elif args.command == 'survival':
        import pandas as pd
        module = load('analysis/survival.py')
        module.SDI_FEATURES_PATH = args.features
        df = module.perform_clustering(module.load_shhs_data(args.clinical_dir))
        args.output.mkdir(parents=True, exist_ok=True)
        results = []
        for endpoint, title in [('allcause', 'All-cause Mortality'), ('chd', 'Fatal Coronary Heart Disease'),
                                ('cvd', 'Cardiovascular Disease Death'), ('mace', 'Major Adverse Cardiovascular Events')]:
            result = module.perform_survival_analysis(df, endpoint, title)
            module.plot_km_curve_single(result, title, str(args.output / f'{endpoint}.png'))
            for i in [1, 2, 3]:
                results.append(dict(endpoint=endpoint, model=i, hr=result[f'hr{i}'],
                                    ci_low=result[f'ci{i}'][0], ci_high=result[f'ci{i}'][1], p=result[f'p{i}']))
        pd.DataFrame(results).to_csv(args.output / 'cox_models.csv', index=False)


if __name__ == '__main__':
    main()

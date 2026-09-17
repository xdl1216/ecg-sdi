"""Exercise the original model pipeline with synthetic data, without distributed data or weights."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault('MPLBACKEND', 'Agg')
from run import load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('outputs/smoke'))
    args = p.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    report = {'data': 'synthetic only', 'device': 'cpu', 'checks': []}
    with tempfile.TemporaryDirectory(prefix='ecg-sdi-smoke-') as temp:
        tmp = Path(temp)
        freq_module = load('preprocessing/fre_feature.py')
        signal_module = load('preprocessing/shhs.py')
        x = rng.normal(size=(20, 1, 3000))
        x[0, 0] = signal_module.preprocess_signal(x[0, 0], 100)
        f = np.array([freq_module.compute_freq_features(e[0]) + freq_module.compute_wavelet_features(e[0]) for e in x])[:, None, :]
        assert f.shape == (20, 1, 39) and np.isfinite(f).all()
        y = np.arange(20) % 5
        raw = tmp / 'shhs1-000001.npz'
        np.savez_compressed(raw, x=x, freq_features=f, y=y)
        report['checks'].append('signal preprocessing and 39 handcrafted features')

        cnn = load('backbone/cnn/train_cnn.py')
        options = argparse.Namespace(distributed=False, gpu=0)
        model = cnn.get_model(torch.device('cpu'), options)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        loader = DataLoader(cnn.get_dataloader.__globals__['NPZDataset']([str(raw)]), batch_size=2)
        batch = next(iter(loader))
        loss = cnn.train_one_epoch(model, [batch], torch.nn.CrossEntropyLoss(), optimizer, scaler,
                                   torch.device('cpu'), 0, False)
        assert np.isfinite(loss)
        ckpt = tmp / 'cnn.pth'
        cnn.save_model(model, str(ckpt))
        report['checks'].append('CNN optimizer step and checkpoint save')
        del optimizer, model, cnn, loader
        gc.collect()

        extractor = load('sdi/feature_extraction.py')
        extractor.process_npz_files([str(tmp)], str(tmp / 'features'), str(ckpt))
        feat_path = tmp / 'features/shhs1-000001_features.npz'
        with np.load(feat_path) as z:
            assert z['features'].shape == (20, 1152)
            assert np.array_equal(z['labels'], y)
        report['checks'].append('CNN checkpoint reload and 1152-dimensional feature extraction')

        sys.modules.pop('dataset_sliding', None)
        pretrain = load('backbone/transformer/train.py')
        ds = pretrain.SleepWindowDataset([str(feat_path)])
        loader = DataLoader(ds, batch_size=1, collate_fn=pretrain.collate_fn_window)
        model = pretrain.TransformerSleepModel(input_dim=15 * 1152)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss = pretrain.train_one_epoch(model, loader, opt, torch.nn.CrossEntropyLoss(ignore_index=-100), torch.device('cpu'))
        assert np.isfinite(loss)
        backbone_path = tmp / 'transformer.pth'
        torch.save(model.state_dict(), backbone_path)
        del opt, model, loader, pretrain
        gc.collect()
        report['checks'].append('staging Transformer optimizer step and checkpoint save')

        sys.modules.pop('dataset_sliding', None)
        train = load('sdi/train.py')
        model, parameters = train.build_two_head_model(str(backbone_path), torch.device('cpu'), 0, False)
        ds = train.SleepWindowDataset([str(feat_path)])
        loader = DataLoader(ds, batch_size=1, collate_fn=train.collate_fn_window)
        opt = torch.optim.Adam(parameters, lr=1e-3)
        rank = train.PairMarginRankLoss()
        ce = torch.nn.CrossEntropyLoss(ignore_index=-100)
        before = model.depth_head[1].weight.detach().clone()
        loss = train.train_one_epoch(model, loader, opt, ce, rank, torch.device('cpu'), is_main=False)
        val = train.validate(model, loader, ce, rank, torch.device('cpu'), is_main=False)
        assert np.isfinite(loss) and np.isfinite(val)
        assert not torch.equal(before, model.depth_head[1].weight)
        assert all(p.grad is None for p in model.feature_extractor.parameters())
        checkpoint = tmp / 'sdi.pth'
        torch.save(model.state_dict(), checkpoint)
        del opt, model, parameters, train, loader
        gc.collect()
        report['checks'].append('SDI head training and validation with frozen backbone')

        evaluate = load('sdi/test.py')
        test_list = tmp / 'test_paths.txt'
        test_list.write_text(str(feat_path) + '\n')
        evaluate.CONFIG.update(checkpoint=str(checkpoint), test_list=str(test_list), device='cpu',
                               n_workers=0, out_dir=str(output / 'predictions'))
        evaluate.main()
        result = output / 'predictions/shhs1-000001_features.csv'
        df = pd.read_csv(result)
        assert len(df) == 6 and df['depth_score_norm'].between(0, 1).all()
        assert df['p_rem'].between(0, 1).all()
        assert 'Success: 1' in (output / 'predictions/summary.txt').read_text()
        report['checks'].append('SDI checkpoint reload, inference, metrics, and six aligned epochs')

        bio = load('analysis/biomarkers.py')
        features = bio.calculate_single_file_features(str(result))
        assert features is not None and features['filename'] == result.name
        # A longer synthetic trajectory also exercises entropy and DFA reliably.
        long_result = tmp / 'synthetic_night.csv'
        pd.DataFrame({'depth_score_norm': rng.uniform(size=300), 'depth_label': np.arange(300) % 5}).to_csv(long_result, index=False)
        features = bio.calculate_single_file_features(str(long_result))
        assert features is not None and all(np.isfinite(v) for k, v in features.items() if k != 'filename')
        pd.DataFrame([features]).to_csv(output / 'synthetic_biomarkers.csv', index=False)
        report['checks'].append('nine SDI biomarkers including entropy and DFA')

        plot = load('figures/overnight.py')
        plot.DPI = 100
        metadata = pd.DataFrame({'ahi': [0], 'osa_label': [0], 'ap': [features['AP']]}, index=[result.stem])
        plot.plot_one(str(result), str(output / 'synthetic_overnight.png'), metadata, result.stem)
        report['checks'].append('whole-night trajectory figure')
    report['status'] = 'passed'
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print('Synthetic pipeline only; this does not reproduce paper performance.')


if __name__ == '__main__':
    main()

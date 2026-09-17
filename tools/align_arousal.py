"""Join SDI predictions to XML arousal epochs using an explicit original-epoch map."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', required=True, type=Path)
    p.add_argument('--arousal', required=True, type=Path)
    p.add_argument('--epoch-map', required=True, type=Path,
                   help='CSV column original_epoch: one XML epoch index per retained input NPZ epoch')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--window-size', type=int, default=15)
    args = p.parse_args()
    if args.window_size < 1 or args.window_size % 2 == 0:
        raise ValueError('Use a positive odd window size')
    df = pd.read_csv(args.predictions)
    arousal = pd.read_csv(args.arousal).set_index('epoch_index')
    mapping = pd.read_csv(args.epoch_map)['original_epoch'].to_numpy()
    half = args.window_size // 2
    if len(mapping) != len(df) + 2 * half:
        raise ValueError('Epoch map length must equal prediction length plus both window margins')
    if not np.array_equal(df['epoch'], np.arange(len(df))):
        raise ValueError('Predictions must contain consecutive zero-based epoch indices')
    if not np.isfinite(mapping).all() or not np.equal(mapping, mapping.astype(int)).all() or np.any(np.diff(mapping) <= 0):
        raise ValueError('Original epoch indices must be finite, increasing integers')
    indices = mapping[half:len(mapping) - half if half else None].astype(int)
    df['original_epoch'] = indices
    df['arousal_p'] = arousal.loc[indices, 'arousal'].to_numpy()
    if df['arousal_p'].isna().any():
        raise ValueError('Arousal values are missing for mapped epochs')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)


if __name__ == '__main__':
    main()

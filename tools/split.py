"""Split a user-supplied recording manifest by participant and preserve assignments."""
import argparse
import csv
from pathlib import Path
from sklearn.model_selection import train_test_split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True,
                   help='CSV columns: cohort,participant_id,epoch_path,feature_path')
    p.add_argument('--output', type=Path, default=Path('splits'))
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    with args.manifest.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or set(rows[0]) != {'cohort', 'participant_id', 'epoch_path', 'feature_path'}:
        raise ValueError('Manifest must have cohort,participant_id,epoch_path,feature_path columns')
    seen = set()
    for row in rows:
        row['cohort'] = row['cohort'].lower()
        if row['cohort'] not in {'shhs', 'mesa', 'mros', 'cfs'} or not row['participant_id']:
            raise ValueError('Use a supported cohort and nonempty participant ID')
        for key in ['epoch_path', 'feature_path']:
            path = Path(row[key]).resolve()
            row[key] = str(path)
            if key == 'epoch_path' and not path.is_file():
                raise FileNotFoundError(path)
            if str(path) in seen:
                raise ValueError(f'Duplicate path: {path}')
            seen.add(str(path))
    result = {name: [] for name in ['train', 'val', 'test', 'external_cfs']}
    for cohort in ['shhs', 'mesa', 'mros', 'cfs']:
        subset = [r for r in rows if r['cohort'] == cohort]
        if not subset:
            continue
        if cohort == 'cfs':
            result['external_cfs'].extend(subset)
            continue
        participants = sorted({r['participant_id'] for r in subset})
        if len(participants) < 5:
            raise ValueError(f'{cohort}: at least five participants needed for 60/20/20 splitting')
        train, holdout = train_test_split(participants, test_size=0.4, random_state=args.seed)
        val, test = train_test_split(holdout, test_size=0.5, random_state=args.seed)
        for name, ids in [('train', set(train)), ('val', set(val)), ('test', set(test))]:
            result[name].extend(r for r in subset if r['participant_id'] in ids)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'assignments.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=['split'] + list(rows[0]))
        w.writeheader()
        for name, records in result.items():
            w.writerows(dict(split=name, **r) for r in records)
            for directory, column in [('epochs', 'epoch_path'), ('features', 'feature_path')]:
                out = args.output / directory
                out.mkdir(exist_ok=True)
                (out / f'{name}_paths.txt').write_text(''.join(r[column] + '\n' for r in records))
            print(f'{name}: {len(records)} recordings')


if __name__ == '__main__':
    main()

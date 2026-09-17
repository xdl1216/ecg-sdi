"""Check downstream analyses with generated cohorts; no participant data are used."""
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('outputs/analysis_check'))
    args = p.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import pandas as pd
    import matplotlib.figure
    from sklearn.preprocessing import StandardScaler
    from sklearn.mixture import GaussianMixture
    rng = np.random.default_rng(42)
    # Test plotting at lower DPI to bound memory; research defaults are unchanged.
    original_savefig = matplotlib.figure.Figure.savefig
    def savefig(self, *a, **kw):
        kw['dpi'] = 80
        return original_savefig(self, *a, **kw)
    matplotlib.figure.Figure.savefig = savefig
    checks = []
    with tempfile.TemporaryDirectory(prefix='ecg-sdi-analysis-') as temp:
        tmp = Path(temp)
        clustering = load('analysis/clustering.py')
        clustering.BASE_DATA_DIR = str(tmp)
        clustering.OUTPUT_DIR = str(output)
        n = 240
        ids = np.arange(1, n + 1)
        group = rng.integers(0, 2, n)
        age = rng.normal(60, 8, n)
        bmi = rng.normal(28, 4, n)
        sex = rng.integers(1, 3, n)
        ahi = np.maximum(0, rng.normal(8 + 15 * group, 5))
        binary = lambda: rng.integers(0, 2, n)
        baseline = pd.DataFrame(dict(nsrrid=ids, age_s1=age, bmi_s1=bmi, gender=sex,
            slpeffp=rng.uniform(60, 95, n), slplatp=rng.uniform(0, 60, n),
            htnderv_s1=binary(), parrptdiab=binary(), ahi_a0h4=ahi,
            ltdp10=rng.integers(1, 6, n), rest10=rng.integers(1, 6, n), diffa10=binary(),
            race=rng.integers(1, 4, n), smoking=binary(), timest1=rng.uniform(20, 40, n),
            timest2=rng.uniform(100, 200, n), timest34=rng.uniform(30, 90, n), timerem=rng.uniform(20, 80, n)))
        baseline.to_csv(tmp / 'shhs1-dataset-0.20.0.csv', index=False)
        pd.DataFrame(dict(nsrrid=ids, any_cvd=binary(), vital=binary(), chd_death=binary(),
                          cvd_death=binary(), censdate=rng.uniform(365, 6000, n))).to_csv(tmp / 'shhs-cvd-summary-dataset-0.19.0.csv', index=False)
        pd.DataFrame(dict(nsrrid=ids, age=age, bmi=bmi, sex=sex, slpeffp=baseline.slpeffp,
            slplatp=baseline.slplatp, htn=binary(), diadiag=binary(), cvd=binary(), ahi_a0h4=ahi,
            slpqua=rng.integers(1, 7, n), desslp=rng.integers(1, 6, n),
            easlp=rng.integers(1, 7, n), difbak=binary())).to_csv(tmp / 'cfs-visit5-dataset-0.7.0.csv', index=False)
        pd.DataFrame(dict(nsrrid=[f'aa{i:04d}' for i in ids], vsage1=age, hwbmi=bmi,
            poslpeff=baseline.slpeffp, posllatp=baseline.slplatp, mhbp=binary(), mhdiab=binary(),
            poahi3=ahi, poxqual1=rng.integers(1, 6, n), poxqual3=rng.integers(1, 6, n),
            poxfall=rng.uniform(0, 90, n))).to_csv(tmp / 'mros-visit1-dataset-0.6.0.csv', index=False)
        for cohort, names in [('shhs', [f'shhs1-{i:06d}_features.csv' for i in ids]),
                              ('cfs', [f'cfs-visit5-{i:06d}_features.csv' for i in ids]),
                              ('mros', [f'mros-visit1-aa{i:04d}_features.csv' for i in ids])]:
            # NSRR loaders parse numeric IDs; avoid leading zeros in numeric identifiers.
            if cohort != 'mros':
                names = [f'{"shhs1" if cohort == "shhs" else "cfs-visit5"}-{i}_features.csv' for i in ids]
            features = {key: rng.normal(0.5 + 0.12 * group, 0.08, n) for key in clustering.sdi_cluster_features}
            pd.DataFrame(dict(filename=names, **features)).to_csv(tmp / f'{cohort}_sdi_features.csv', index=False)
        results = {}
        for cohort, loader in [('SHHS', clustering.load_shhs_data), ('CFS', clustering.load_cfs_data), ('MROS', clustering.load_mros_data)]:
            df = loader()
            assert len(df) == n
            x = StandardScaler().fit_transform(df[clustering.sdi_cluster_features])
            df['subtype'] = GaussianMixture(n_components=2, random_state=42).fit_predict(x)
            result = clustering.run_unified_stats(df, cohort, n_boot=10)
            assert {'d', 'OR'} <= set(result['Type'])
            assert np.isfinite(result[['Val', 'Low', 'High']]).all().all()
            result.to_csv(output / f'synthetic_{cohort.lower()}_stats.csv', index=False)
            results[cohort] = result
        clustering.plot_combined_forest(results)
        checks.append('three cohort loaders, GMM, effect sizes, adjusted ORs, bootstrap, forest plot')

        survival = load('analysis/survival.py')
        survival.SDI_FEATURES_PATH = str(tmp / 'shhs_sdi_features.csv')
        df = survival.perform_clustering(survival.load_shhs_data(str(tmp)))
        for endpoint in ['allcause', 'chd', 'cvd', 'mace']:
            result = survival.perform_survival_analysis(df, endpoint)
            assert all(np.isfinite(result[f'hr{i}']) for i in [1, 2, 3])
            survival.plot_km_curve_single(result, endpoint, str(output / f'synthetic_{endpoint}.png'))
        checks.append('four survival endpoints, three Cox models each, KM curves and log-rank tests')

        xml_dir = tmp / 'xml'
        xml_dir.mkdir()
        (xml_dir / 'synthetic.xml').write_text('''<PSGAnnotation><ScoredEvents>
<ScoredEvent><EventConcept>Recording</EventConcept><Start>0</Start><Duration>3000</Duration></ScoredEvent>
<ScoredEvent><EventConcept>ASDA arousal|Arousal (ASDA)</EventConcept><Start>29</Start><Duration>2</Duration></ScoredEvent>
<ScoredEvent><EventConcept>ASDA arousal|Arousal (ASDA)</EventConcept><Start>30</Start><Duration>3</Duration></ScoredEvent>
</ScoredEvents></PSGAnnotation>''')
        xml = load('analysis/arousal_xml.py')
        xml.process_arousal_batch_v2(str(xml_dir), str(tmp / 'arousal'))
        arousal_file = tmp / 'arousal/synthetic_arousal.csv'
        arousal_df = pd.read_csv(arousal_file)
        assert np.isclose(arousal_df.arousal.iloc[0], 1 / 30)
        assert np.isclose(arousal_df.arousal.iloc[1], 3 / 30)
        pred = tmp / 'prediction.csv'
        pd.DataFrame(dict(epoch=np.arange(36), depth_score_norm=rng.uniform(size=36))).to_csv(pred, index=False)
        mapping = tmp / 'map.csv'
        pd.DataFrame(dict(original_epoch=np.arange(50))).to_csv(mapping, index=False)
        joined = tmp / 'aligned/result.csv'
        subprocess.run([sys.executable, str(ROOT / 'tools/align_arousal.py'), '--predictions', str(pred),
            '--arousal', str(arousal_file), '--epoch-map', str(mapping), '--output', str(joined)], check=True)
        aligned = pd.read_csv(joined)
        assert aligned.original_epoch.iloc[0] == 7 and aligned.original_epoch.iloc[-1] == 42
        checks.append('XML boundary overlaps, original max-overlap behavior, explicit seven-epoch alignment')

        arousal = load('analysis/arousal.py')
        aligned.depth_score_norm = np.tile([1., .95, 1., .85, 1., .75, 1., .65, 1., .55, 1., .45,
                                           1., .35, 1., .25, 1., .15], 2)
        aligned.arousal_p = np.clip(aligned.depth_score_norm.shift(1) - aligned.depth_score_norm, 0, 1).fillna(0) * .5
        aligned.to_csv(joined, index=False)
        arousal.INPUT_FOLDER = str(joined.parent)
        previous = Path.cwd()
        os.chdir(output)
        try:
            arousal.analyze_fixed_width_with_ci()
        finally:
            os.chdir(previous)
        checks.append('equal-width arousal bins, confidence intervals, regression and plot')
    report = dict(status='passed', data='synthetic only', bootstrap_repetitions=10, figure_dpi=80, checks=checks)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

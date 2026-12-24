
"""ReefVision: longitudinal thermal-stress mixed-effects model.
Run from repository root after audit_temporal.py.
Uses survey events, not overlapping survey pairs.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / 'outputs/environmental/temporal_audit/survey_events.csv'
DEFAULT_OUT = ROOT / 'outputs/environmental/mixed_effects'
DEFAULT_OUT = Path('outputs/environmental/mixed_effects')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--feature', default='TSA_DHW')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, low_memory=False)

    required = ['_site_key', '_date', '_bleaching', args.feature]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise SystemExit(f'Missing columns: {missing}. Found: {list(df.columns)}')

    df['_date'] = pd.to_datetime(df['_date'], errors='coerce')

    for col in ['_bleaching', args.feature]:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=required).copy()
    df = df[df['_bleaching'].between(0, 100)].copy()
    df = df[df.groupby('_site_key')['_date'].transform('nunique') >= 2].copy()

    if len(df) < 100 or df['_site_key'].nunique() < 20:
        raise SystemExit('Too few repeated-site observations with valid bleaching and DHW.')

    df['year'] = df['_date'].dt.year.astype(int)
    df['month'] = df['_date'].dt.month.astype(int)
    df['site_dhw_mean'] = df.groupby('_site_key')[args.feature].transform('mean')
    df['dhw_within'] = df[args.feature] - df['site_dhw_mean']
    df['dhw_between'] = df['site_dhw_mean'] - df['site_dhw_mean'].mean()
    df['bleaching_pct'] = df['_bleaching']
    df.to_csv(args.out / 'model_data.csv', index=False)

    # Mundlak / within-between random-intercept model.
    # Year/month terms help account for common time and seasonal differences.
    formula = 'bleaching_pct ~ dhw_within + dhw_between + C(year) + C(month)'

    print(f'Observations: {len(df):,} | Sites: {df._site_key.nunique():,} | Year range: {df.year.min()}–{df.year.max()}')
    print('Fitting within/between random-intercept model...')

    model = smf.mixedlm(formula, data=df, groups=df['_site_key'], re_formula='1')

    try:
        result = model.fit(reml=False, method='lbfgs', maxiter=500, disp=False)
    except Exception as exc:
        (args.out / 'model_error.txt').write_text(str(exc))
        raise SystemExit(f'Mixed model failed: {exc}')

    (args.out / 'mixed_effects_summary.txt').write_text(result.summary().as_text())

    coefficients = pd.DataFrame({'term': result.params.index, 'coefficient': result.params.values,
        'standard_error': result.bse.reindex(result.params.index).values,
        'p_value': result.pvalues.reindex(result.params.index).values})
    conf = result.conf_int().reindex(result.params.index)
    coefficients['ci95_lower'] = conf.iloc[:, 0].values
    coefficients['ci95_upper'] = conf.iloc[:, 1].values
    coefficients.to_csv(args.out / 'coefficients.csv', index=False)

    report = {'n_observations': len(df), 'n_sites': int(df['_site_key'].nunique()),
        'converged': bool(result.converged), 'feature': args.feature,
        'within_coefficient': float(result.params['dhw_within']),
        'within_p_value_model_based': float(result.pvalues['dhw_within']),
        'between_coefficient': float(result.params['dhw_between']),
        'between_p_value_model_based': float(result.pvalues['dhw_between']),
        'note': 'Observational associations, not causation. Model-based SEs; future-data leakage and source feature windows remain unverified.'}
    (args.out / 'results.json').write_text(json.dumps(report, indent=2))

    print('\n', result.summary())
    print('\nKey results:', json.dumps(report, indent=2))
    print(f'\nSaved to: {args.out.resolve()}')


if __name__ == '__main__':
    main()

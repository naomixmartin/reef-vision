"""ReefVision temporal-methodology audit. Run from the repository root.

Requires: pandas, numpy, scipy
Does not modify the source CSV.
"""
from pathlib import Path
import argparse
import json
import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEFAULT_INPUT = Path('data/raw/global_bleaching/global_bleaching_environmental.csv')
DEFAULT_OUTPUT = Path('outputs/environmental/temporal_audit')
MISSING = ['', 'nd', 'n/a', 'na', 'nan', 'null', 'none', '-999', '-9999']


def safe_number(series):
    return pd.to_numeric(series.replace(MISSING, np.nan), errors='coerce')


def stats_rho(data, x, y='change_bleaching'):
    good = data[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(good) < 3 or good[x].nunique() < 2 or good[y].nunique() < 2:
        return {'n': len(good), 'rho': None, 'p_value_naive': None}
    result = spearmanr(good[x], good[y])
    return {'n': len(good), 'rho': float(result.statistic), 'p_value_naive': float(result.pvalue)}


def choose_column(df, names):
    lookup = {c.lower(): c for c in df.columns}
    return next((lookup[n.lower()] for n in names if n.lower() in lookup), None)


def build_dates(df):
    year_col = choose_column(df, ['Date_Year'])
    month_col = choose_column(df, ['Date_Month'])
    day_col = choose_column(df, ['Date_Day'])
    raw_col = choose_column(df, ['Date'])
    year = safe_number(df[year_col]) if year_col else pd.Series(np.nan, index=df.index)
    month = safe_number(df[month_col]) if month_col else pd.Series(np.nan, index=df.index)
    day = safe_number(df[day_col]) if day_col else pd.Series(np.nan, index=df.index)
    # Do not silently replace unknown day/month with Jan 1.
    component_dates = pd.to_datetime({'year': year, 'month': month, 'day': day}, errors='coerce')
    raw_dates = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns]')
    if raw_col:
        raw = df[raw_col].astype('string').str.strip()
        raw = raw.mask(raw.str.lower().isin(MISSING))
        raw = raw.mask(raw.str.fullmatch(r'\d{4}([-/]\d{1,2})?', na=False))
        raw_dates = pd.to_datetime(raw, errors='coerce', format='mixed')
    conflicts = raw_dates.notna() & component_dates.notna() & raw_dates.ne(component_dates)
    date = component_dates.combine_first(raw_dates)
    has_year = year.between(1800, 2100)
    has_month = month.between(1, 12)
    has_day = day.between(1, 31)
    precision = pd.Series('unknown', index=df.index)
    precision.loc[has_year] = 'year_only'
    precision.loc[has_year & has_month] = 'month_only'
    precision.loc[date.notna()] = 'day'
    precision.loc[has_year & has_month & ~has_day & date.isna()] = 'month_only'
    return date, precision, conflicts, raw_dates.notna().sum(), component_dates.notna().sum()


def feature_columns(df):
    # Environmental columns only: don't mistake identifiers, geocoordinates, or response columns for predictors.
    prefixes = ('SSTA', 'TSA', 'DHW', 'HotSpot', 'Windspeed', 'Turbidity', 'Cyclone', 'PAR', 'Chlorophyll', 'Wave', 'SST')
    return [c for c in df.columns if c.lower().startswith(tuple(p.lower() for p in prefixes))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--min-gap', type=int, default=30, help='Minimum days between consecutive surveys for sensitivity analysis')
    parser.add_argument('--max-gap', type=int, default=730, help='Maximum days between consecutive surveys for sensitivity analysis')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.input.exists():
        raise SystemExit(f'Missing input: {args.input}. Run from your reef-vision repository root.')
    df = pd.read_csv(args.input, low_memory=False, na_values=MISSING)
    site_col = choose_column(df, ['Site_ID'])
    source_col = choose_column(df, ['Data_Source'])
    bleach_col = choose_column(df, ['Percent_Bleaching'])
    if not site_col or not bleach_col:
        raise SystemExit(f'Required columns missing: Site_ID or Percent_Bleaching. Available: {list(df.columns)}')
    df['_date'], df['_precision'], conflicts, n_raw, n_components = build_dates(df)
    df['_bleaching'] = safe_number(df[bleach_col])
    df['_site'] = df[site_col].astype('string').str.strip()
    df['_source'] = df[source_col].astype('string').fillna('unknown') if source_col else 'unknown'
    df['_site_key'] = df['_source'] + '::' + df['_site']
    df.loc[df['_site'].isna() | df['_site'].eq(''), '_site_key'] = pd.NA
    features = feature_columns(df)
    for col in features:
        df[col] = safe_number(df[col])
    dhw_col = choose_column(df, ['TSA_DHW'])
    if not dhw_col:
        print('WARNING: TSA_DHW column not found. Available DHW-like columns:', [c for c in features if 'dhw' in c.lower()])
    lat_col = choose_column(df, ['Latitude', 'Lat'])
    lon_col = choose_column(df, ['Longitude', 'Lon', 'Long'])
    print(f'Loaded {len(df):,} rows, {len(df.columns) - 6} original columns, {len(features)} candidate environmental features')

    # Audit data quality at the raw-record level.
    quality = pd.DataFrame({'metric': [
        'raw_rows', 'missing_site_id', 'missing_or_invalid_exact_date', 'year_only_date', 'month_only_date',
        'date_components_disagree_with_Date', 'parseable_Date_field', 'parseable_component_dates',
        'missing_bleaching', 'bleaching_below_0', 'bleaching_above_100', 'exact_duplicate_records',
        'unique_site_source_keys', 'sites_with_multiple_dates'], 'count': [
        len(df), df['_site_key'].isna().sum(), df['_date'].isna().sum(), df['_precision'].eq('year_only').sum(),
        df['_precision'].eq('month_only').sum(), conflicts.sum(), n_raw, n_components,
        df['_bleaching'].isna().sum(), df['_bleaching'].lt(0).sum(), df['_bleaching'].gt(100).sum(),
        df.duplicated().sum(), df['_site_key'].nunique(),
        df.dropna(subset=['_date', '_site_key']).groupby('_site_key')['_date'].nunique().gt(1).sum()]})
    quality.to_csv(args.out / 'data_quality.csv', index=False)

    feature_audit = pd.DataFrame([{'feature': c, 'nonmissing': int(df[c].notna().sum()),
        'missing_pct': round(100 * df[c].isna().mean(), 2), 'min': df[c].min(), 'max': df[c].max(),
        'constant': bool(df[c].nunique(dropna=True) <= 1),
        'window_definition_verified': False, 'post_survey_leakage_excluded': False} for c in features])
    feature_audit.to_csv(args.out / 'feature_audit.csv', index=False)

    usable = df.dropna(subset=['_site_key', '_date', '_bleaching']).copy()
    usable = usable[usable['_bleaching'].between(0, 100)].copy()
    # Multiple sampling points on the same site-date become one survey event.
    group_cols = ['_site_key', '_date']
    aggregates = {'_bleaching': 'mean', '_source': 'first'}
    aggregates.update({c: 'median' for c in features})
    if lat_col:
        usable[lat_col] = safe_number(usable[lat_col])
        aggregates[lat_col] = 'median'
    if lon_col:
        usable[lon_col] = safe_number(usable[lon_col])
        aggregates[lon_col] = 'median'
    events = usable.groupby(group_cols, dropna=False).agg(aggregates).reset_index()
    event_counts = usable.groupby(group_cols).size().rename('sample_count').reset_index()
    events = events.merge(event_counts, on=group_cols, validate='one_to_one')
    events = events.sort_values(['_site_key', '_date']).reset_index(drop=True)
    events['prior_date'] = events.groupby('_site_key')['_date'].shift()
    events['prior_bleaching'] = events.groupby('_site_key')['_bleaching'].shift()
    events['gap_days'] = (events['_date'] - events['prior_date']).dt.days
    events['change_bleaching'] = events['_bleaching'] - events['prior_bleaching']
    if dhw_col:
        events['prior_DHW'] = events.groupby('_site_key')[dhw_col].shift()
        events['change_DHW'] = events[dhw_col] - events['prior_DHW']
    pairs = events.loc[events['prior_date'].notna()].copy()
    pairs['pair_interval_valid'] = pairs['gap_days'].between(args.min_gap, args.max_gap)
    pairs['same_calendar_month'] = pairs['_date'].dt.month.eq(pairs['prior_date'].dt.month)
    pairs['same_calendar_year'] = pairs['_date'].dt.year.eq(pairs['prior_date'].dt.year)
    pairs['pair_overlaps_another'] = pairs.duplicated('_site_key', keep=False)
    if lat_col and lon_col:
        pos = events.dropna(subset=[lat_col, lon_col]).groupby('_site_key')[[lat_col, lon_col]].agg(['min', 'max'])
        flagged = pos[(pos[(lat_col, 'max')] - pos[(lat_col, 'min')] > 0.01) |
                      (pos[(lon_col, 'max')] - pos[(lon_col, 'min')] > 0.01)].index
        pairs['site_coordinate_variation_flag'] = pairs['_site_key'].isin(flagged)
    else:
        pairs['site_coordinate_variation_flag'] = False
    events.to_csv(args.out / 'survey_events.csv', index=False)
    pairs.to_csv(args.out / 'survey_pairs.csv', index=False)

    results = []
    if dhw_col:
        subsets = {
            'all_valid_dated_pairs': pairs,
            'gap_restricted': pairs[pairs['pair_interval_valid']],
            'same_month_gap_restricted': pairs[pairs['pair_interval_valid'] & pairs['same_calendar_month']],
            'no_coordinate_flags_gap_restricted': pairs[pairs['pair_interval_valid'] & ~pairs['site_coordinate_variation_flag']],
            'one_pair_per_site_first': pairs.drop_duplicates('_site_key', keep='first'),
        }
        for name, sub in subsets.items():
            res = stats_rho(sub, 'change_DHW')
            results.append({'analysis': name, 'pairs_total': len(sub), 'unique_sites': sub['_site_key'].nunique(), **res})
    pd.DataFrame(results, columns=['analysis', 'pairs_total', 'unique_sites', 'n', 'rho', 'p_value_naive']).to_csv(args.out / 'dhw_sensitivity.csv', index=False)

    gap = pairs['gap_days'].describe(percentiles=[.05, .25, .5, .75, .95]).to_dict() if len(pairs) else {}
    summary = {'source_file': str(args.input), 'raw_rows': len(df), 'usable_survey_events': len(events),
        'consecutive_survey_pairs': len(pairs), 'sites_with_pairs': int(pairs['_site_key'].nunique()),
        'candidate_environmental_features': len(features), 'tsa_dhw_column': dhw_col,
        'gap_days_distribution': gap, 'pairs_with_reused_site': int(pairs['pair_overlaps_another'].sum()),
        'pairs_with_coordinate_variation_flag': int(pairs['site_coordinate_variation_flag'].sum()),
        'pairs_outside_gap_range': int((~pairs['pair_interval_valid']).sum()),
        'temporal_feature_window_verification': 'UNVERIFIED: requires original feature definitions or source time-series',
        'spatial_noaa_grid_verification': 'UNVERIFIED: source grid IDs/distances required',
        'interpretation': 'Exploratory associations only; naive p-values assume independent pairs.'}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
    print('\nDATA QUALITY\n', quality.to_string(index=False))
    print('\nPAIR GAP DAYS\n', pd.Series(gap).to_string())
    print('\nDHW SENSITIVITY\n', pd.DataFrame(results).to_string(index=False))
    print('\nUNVERIFIED: feature lookback windows, future-data leakage, and NOAA grid provenance.')
    print(f'\nReports saved to: {args.out.resolve()}')


if __name__ == '__main__':
    main()

"""Collect only final per-reef products; leave experiments in outputs/."""
import argparse
import csv
import json
import shutil
from pathlib import Path

from reefvision.geometry.dataset import REEFS

ROOT = Path(__file__).resolve().parents[2]
FINAL_REEFS = tuple(reef for reef in ('C1', 'C2', 'C3', 'C4', 'C5') if reef in REEFS)
PAIRS = ((2019, 2020), (2020, 2022), (2019, 2022))
# retained for scripts that import the legacy constant
SOURCES = {'registration': 'outputs/experiments/final_registration', 'quantification': 'outputs/quantification', 'complexity': 'outputs/experiments/complexity'}


def copy_file(source, destination):
    """Copy a required final artifact."""
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def collect_reef(reef, stage):
    """Publish one successfully completed stage for a reef."""
    destination = ROOT / 'results' / stage / reef
    extra = []
    if stage == 'registration':
        source = ROOT / SOURCES[stage] / reef
        names = ['surface_metrics.csv', 'config.json', *[f'figures/{year}_to_2019_residuals.png' for year in (2020, 2022)]]
        for year in (2020, 2022):
            name = f'{reef}_{year}_to_2019_registration.json'
            extra.append((ROOT / 'data/processed' / reef / 'registered/reference_2019' / name, destination / name))
    elif stage == 'quantification':
        source = ROOT / SOURCES[stage] / reef
        names = [f'{reef}_{a}_{b}_metrics.json' for a, b in PAIRS]
        names += [f'figures/{a}_{b}_change_oblique.png' for a, b in PAIRS]
        names += [f'plots/{name}' for name in ('temporal_summary.csv', 'all_comparisons.csv', 'yearly_summary.csv', 'surface_area.png', 'baseline_change.png', 'net_surface_change.png', 'unmatched_surface_area.png', 'unmatched_surface_percentage.png', 'surface_distances.png', 'surface_area_recovery.png', 'runtime.png')]
    elif stage == 'complexity':
        source = ROOT / SOURCES[stage] / reef
        names = ['complexity_summary.csv', 'multiscale_complexity.csv', 'grid_bounds.csv', 'temporal_complexity.png', 'normalized_complexity.png', 'multiscale_complexity.png']
    else:
        raise ValueError(f'Unknown final stage: {stage}')
    files = [(source / name, destination / name) for name in names] + extra
    for path, _ in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    for path, target in files:
        copy_file(path, target)
    print(f'Published {stage}/{reef}', flush=True)


def aggregate_results():
    """Create cross-reef tables from published final per-reef CSVs."""
    import pandas as pd
    diagnostics = []
    for reef in FINAL_REEFS:
        for year in (2020, 2022):
            path = ROOT / 'results/geometry/registration' / reef / f'{reef}_{year}_to_2019_registration.json'
            if path.is_file():
                diagnostics.append({k: v for k, v in json.loads(path.read_text()).items() if k not in ('T_ransac', 'T_final')})
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(ROOT / 'results/geometry/registration/registration_summary.csv', index=False)
    for stage, relative, filename in [('registration', 'surface_metrics.csv', 'surface_metrics_all.csv'), ('quantification', 'plots/all_comparisons.csv', 'all_comparisons.csv'), ('quantification', 'plots/yearly_summary.csv', 'yearly_summary.csv'), ('complexity', 'complexity_summary.csv', 'complexity_summary_all.csv'), ('complexity', 'multiscale_complexity.csv', 'multiscale_complexity_all.csv')]:
        frames = []
        for reef in FINAL_REEFS:
            path = ROOT / 'results' / stage / reef / relative
            if path.is_file():
                frame = pd.read_csv(path)
                frame['reef'] = reef
                frames.append(frame)
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(ROOT / 'results' / stage / filename, index=False)


def collect_results(strict=False, reefs=None):
    """Publish final artifacts from completed runs, excluding old experiments."""
    for reef in reefs or FINAL_REEFS:
        for stage in SOURCES:
            try:
                collect_reef(reef, stage)
            except FileNotFoundError as error:
                if strict:
                    raise
                print(f'Skipping incomplete {stage}/{reef}: {error}')
    aggregate_results()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reef', choices=(*FINAL_REEFS, 'all'), default='all')
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    collect_results(args.strict, FINAL_REEFS if args.reef == 'all' else (args.reef,))


if __name__ == '__main__':
    main()

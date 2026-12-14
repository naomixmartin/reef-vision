import argparse
import json
import csv
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import shutil

from scripts.collect_results import ROOT, SOURCES, collect_results
from reefvision.dataset import REEFS, mesh_paths


COMMANDS = [
    ['scripts.register_reef'],
    ['experiments.evaluate_registration', '--experiment', 'ablation', '--no-show'],
    ['experiments.evaluate_registration', '--experiment', 'all', '--no-show'],
    ['experiments.evaluate_structure_removal', '--n-regions', '1', '--fractions', '0', '0.3', '0.5', '--seeds', '42'],
    ['experiments.evaluate_structure_removal', '--n-regions', '3', '--fractions', '0', '0.3', '0.5', '--seeds', '42'],
    ['experiments.evaluate_icp', '--experiment', 'all'],
    ['scripts.quantify_change'],
    ['experiments.evaluate_quantification'],
    ['tests.test_complexity'],
    ['experiments.evaluate_complexity'],
    ['experiments.evaluate_complexity_sensitivity'],
]


def main():
    """Reproduce the current C5 production pipeline and final evaluations."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--reef', choices=(*REEFS, 'all'))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--archive-existing', action='store_true')
    parser.add_argument('--skip-registration-pipeline', action='store_true')
    args = parser.parse_args()

    commands = COMMANDS[1:] if args.skip_registration_pipeline else COMMANDS
    if args.reef:
        reefs = REEFS if args.reef == 'all' else (args.reef,)
        commands = []
        for reef in reefs:
            if not args.skip_registration_pipeline:
                commands.append(['scripts.register_reef', '--reef', reef])
            commands.extend([['scripts.quantify_change', '--reef', reef], ['experiments.evaluate_complexity', '--reef', reef]])
    if args.dry_run:
        for command in commands:
            print('python -u -m ' + ' '.join(command))
        print('python -m scripts.collect_results')
        return

    if args.reef:
        paths = [ROOT / 'outputs/quantification' / reef for reef in reefs]
        paths.extend(ROOT / 'outputs/experiments/complexity' / reef for reef in reefs if reef != 'C5')
        if 'C5' in reefs:
            # C5 retains its historical flat output layout; preserve other reef subdirectories.
            paths.extend(p for p in (ROOT / 'outputs/experiments/complexity').glob('*') if p.is_file())
    else:
        paths = [ROOT / path for path in SOURCES.values()]
    existing = [path for path in paths if path.exists()]
    if existing and not args.archive_existing:
        parser.error('Existing experiment outputs found. Use --archive-existing to preserve them before rerunning.')

    archive = ROOT / 'outputs/archive' / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    for path in existing:
        destination = archive / path.relative_to(ROOT / 'outputs')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))

    env = dict(os.environ, MPLBACKEND='Agg')
    if not args.reef:
        for command in commands:
            subprocess.run([sys.executable, '-u', '-m', *command], cwd=ROOT, env=env, check=True)
        collect_results()
        return

    report_dir = ROOT / 'results/pipeline_status'
    report_dir.mkdir(parents=True, exist_ok=True)
    for reef in reefs:
        stages = []
        warnings = []
        blocked = False
        for command in [c for c in commands if c[-1] == reef]:
            if blocked:
                stages.append(dict(stage=command[0], status='SKIPPED'))
                continue
            print('Running: python -u -m ' + ' '.join(command), flush=True)
            result = subprocess.run([sys.executable, '-u', '-m', *command], cwd=ROOT, env=env, check=False)
            stages.append(dict(stage=command[0], status='FAILED' if result.returncode else 'SUCCESS', returncode=result.returncode))
            if command[0] == 'scripts.register_reef' and result.returncode:
                blocked = True
        if not blocked:
            base = ROOT / 'data/processed' / reef
            for year in (2019, 2020, 2022):
                prefix = f'{reef}_{year}_to_2019'
                path = base / 'registered/reference_2019' / f'{prefix}_registration.json'
                if year != 2019 and path.exists():
                    m = json.loads(path.read_text())
                    for condition, reason in [(not m.get('ransac_success', True), 'RANSAC fallback'), (not m['icp_converged'], 'ICP nonconvergence'), (m['icp_fitness'] < .5, 'ICP fitness below 50%'), (m['ransac_inlier_ratio'] < .15, 'RANSAC inlier ratio below 15%')]:
                        if condition:
                            warnings.append(dict(year=year, reason=reason, metrics=m))
                path = base / 'isolated/reference_2019' / f'{prefix}_isolation.json'
                if path.exists():
                    m = json.loads(path.read_text())
                    if not m.get('segmentation_success', True):
                        warnings.append(dict(year=year, reason=m['fallback_reason']))
        status = 'FAILED' if any(s['status'] == 'FAILED' for s in stages) else 'REVIEW_REQUIRED' if warnings else 'SUCCESS'
        (report_dir / f'{reef}.json').write_text(json.dumps(dict(reef=reef, status=status, stages=stages, warnings=warnings), indent=4))
        print(f'{reef}: {status}', flush=True)
    with (report_dir / 'summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['reef', 'status', 'warning_count', 'warnings'])
        writer.writeheader()
        for path in sorted(report_dir.glob('*.json')):
            m = json.loads(path.read_text())
            writer.writerow(dict(reef=m['reef'], status=m['status'], warning_count=len(m['warnings']), warnings='; '.join(f"{w['year']}: {w['reason']}" for w in m['warnings'])))
    collect_results()


if __name__ == '__main__':
    main()

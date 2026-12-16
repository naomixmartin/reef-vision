"""Run the final ReefVision production pipeline sequentially."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime

from scripts.geometry.collect_results import ROOT, FINAL_REEFS, PAIRS, collect_reef, aggregate_results


def commands_for(reef, args):
    """Build the final pipeline stages for one reef."""
    flags = [flag for enabled, flag in [(args.segment_seabed, '--segment-seabed'), (args.isolate_reef, '--isolate-reef')] if enabled]
    stages = []
    if not args.skip_registration_pipeline:
        stages.append(('register', [['scripts.geometry.register_reef', '--reef', reef]]))
    stages.extend([('registration', [['experiments.geometry.export_registration_residuals', '--reef', reef]]), ('quantification', [['scripts.geometry.quantify_change', '--reef', reef, *flags], *[['scripts.geometry.visualize_change', '--reef', reef, str(a), str(b), '--save', '--view', 'oblique', '--output', str(ROOT / 'outputs/quantification' / reef / 'figures' / f'{a}_{b}_change_oblique.png')] for a, b in PAIRS]]), ('complexity', [['experiments.geometry.evaluate_complexity', '--reef', reef, *flags]])])
    return stages


def archive_existing(reefs, args):
    """Preserve old published and intermediate results before regenerating."""
    if args.reef == 'all':
        paths = [ROOT / 'results/geometry', ROOT / 'outputs/quantification', ROOT / 'outputs/experiments/complexity', ROOT / 'outputs/experiments/final_registration']
    else:
        paths = [ROOT / 'results/geometry' / stage / reef for reef in reefs for stage in ('registration', 'quantification', 'complexity')]
        paths += [ROOT / 'results/geometry/pipeline_status' / f'{reef}.json' for reef in reefs]
        paths += [ROOT / parent / reef for reef in reefs for parent in ('outputs/quantification', 'outputs/experiments/complexity', 'outputs/experiments/final_registration')]
    existing = [path for path in paths if path.exists()]
    if existing and not args.archive_existing:
        raise RuntimeError('Existing results found. Add --archive-existing to preserve them before rerunning.')
    archive = ROOT / 'outputs/archive' / datetime.now().strftime('final_%Y%m%d_%H%M%S_%f')
    for path in existing:
        destination = archive / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))
    if existing:
        print(f'Archived previous results: {archive}', flush=True)


def registration_warnings(reef):
    """Retain quality flags even for visually accepted registrations."""
    warnings = []
    for year in (2020, 2022):
        path = ROOT / 'data/processed' / reef / 'registered/reference_2019' / f'{reef}_{year}_to_2019_registration.json'
        if not path.is_file():
            warnings.append(dict(year=year, reason='Missing registration summary'))
            continue
        m = json.loads(path.read_text())
        for condition, reason in [(not m.get('ransac_success', True), 'RANSAC fallback'), (not m['icp_converged'], 'ICP nonconvergence'), (m['icp_fitness'] < .5, 'ICP fitness below 50%'), (m['ransac_inlier_ratio'] < .15, 'RANSAC inlier ratio below 15%')]:
            if condition:
                warnings.append(dict(year=year, reason=reason))
    return warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reef', choices=(*FINAL_REEFS, 'all'), default='all')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--archive-existing', action='store_true')
    parser.add_argument('--skip-registration-pipeline', '--reuse-registration', action='store_true')
    parser.add_argument('--segment-seabed', action='store_true')
    parser.add_argument('--isolate-reef', action='store_true')
    args = parser.parse_args()
    reefs = FINAL_REEFS if args.reef == 'all' else (args.reef,)
    if args.dry_run:
        for reef in reefs:
            for stage, commands in commands_for(reef, args):
                for command in commands:
                    print('python -u -m ' + ' '.join(command))
        return
    if args.skip_registration_pipeline:
        for reef in reefs:
            folder = ROOT / 'data/processed' / reef / 'registered/reference_2019'
            for year in (2019, 2020, 2022):
                for suffix in (('.ply', '_registration.json') if year != 2019 else ('.ply',)):
                    path = folder / f'{reef}_{year}_to_2019{suffix}'
                    if not path.is_file():
                        parser.error(f'Missing existing registration: {path}')
    try:
        archive_existing(reefs, args)
    except RuntimeError as error:
        parser.error(str(error))
    env = dict(os.environ, MPLBACKEND='Agg')
    report_dir = ROOT / 'results/geometry/pipeline_status'
    report_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for reef in reefs:
        stages = []
        blocked = False
        for stage, commands in commands_for(reef, args):
            if blocked:
                stages.append(dict(stage=stage, status='SKIPPED'))
                continue
            try:
                for command in commands:
                    print('Running: python -u -m ' + ' '.join(command), flush=True)
                    subprocess.run([sys.executable, '-u', '-m', *command], cwd=ROOT, env=env, check=True)
                if stage != 'register':
                    collect_reef(reef, stage)
                stages.append(dict(stage=stage, status='SUCCESS'))
            except (subprocess.CalledProcessError, OSError, ValueError) as error:
                stages.append(dict(stage=stage, status='FAILED', error=str(error)))
                print(f'{reef} {stage}: {error}', flush=True)
                blocked = stage == 'register'
        warnings = registration_warnings(reef)
        status = 'FAILED' if any(s['status'] == 'FAILED' for s in stages) else 'REVIEW_REQUIRED' if warnings else 'SUCCESS'
        failed |= status == 'FAILED'
        report = dict(reef=reef, status=status, stages=stages, warnings=warnings, segment_seabed=args.segment_seabed, isolate_reef=args.isolate_reef, reused_registration=args.skip_registration_pipeline)
        (report_dir / f'{reef}.json').write_text(json.dumps(report, indent=2))
        print(f'{reef}: {status}', flush=True)
        with (report_dir / 'summary.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=['reef', 'status', 'warning_count', 'warnings'])
            writer.writeheader()
            for path in sorted(report_dir.glob('*.json')):
                m = json.loads(path.read_text())
                writer.writerow(dict(reef=m['reef'], status=m['status'], warning_count=len(m['warnings']), warnings='; '.join(f"{w['year']}: {w['reason']}" for w in m['warnings'])))
        aggregate_results()
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import shutil

from scripts.collect_results import ROOT, SOURCES, collect_results


COMMANDS = [
    ['scripts.register_reef'],
    ['experiments.evaluate_registration', '--experiment', 'ablation', '--no-show'],
    ['experiments.evaluate_registration', '--experiment', 'all', '--no-show'],
    ['experiments.evaluate_structure_removal', '--n-regions', '1', '--fractions', '0', '0.3', '0.5', '--seeds', '42'],
    ['experiments.evaluate_structure_removal', '--n-regions', '3', '--fractions', '0', '0.3', '0.5', '--seeds', '42'],
    ['experiments.evaluate_icp', '--experiment', 'all'],
    ['scripts.quantify_change'],
    ['experiments.evaluate_quantification'],
]


def main():
    """Reproduce the current C5 production pipeline and final evaluations."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--archive-existing', action='store_true')
    parser.add_argument('--skip-registration-pipeline', action='store_true')
    args = parser.parse_args()

    commands = COMMANDS[1:] if args.skip_registration_pipeline else COMMANDS
    if args.dry_run:
        for command in commands:
            print('python -u -m ' + ' '.join(command))
        print('python -m scripts.collect_results')
        return

    existing = [ROOT / path for path in SOURCES.values() if (ROOT / path).exists()]
    if existing and not args.archive_existing:
        parser.error('Existing experiment outputs found. Use --archive-existing to preserve them before rerunning.')

    archive = ROOT / 'outputs/archive' / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    for path in existing:
        destination = archive / path.relative_to(ROOT / 'outputs')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))

    env = dict(os.environ, MPLBACKEND='Agg')
    for command in commands:
        print('\nRunning: python -u -m ' + ' '.join(command), flush=True)
        subprocess.run([sys.executable, '-u', '-m', *command], cwd=ROOT, env=env, check=True)

    collect_results()


if __name__ == '__main__':
    main()

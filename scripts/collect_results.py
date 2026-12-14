import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'registration': 'outputs/experiments/registration',
    'structure_removal': 'outputs/experiments/structure_removal',
    'icp': 'outputs/experiments/icp',
    'segmentation_ablation': 'outputs/experiments/segmentation_registration',
    'quantification': 'outputs/quantification/C5',
    'quantification_validation': 'outputs/experiments/quantification_validation',
}


def collect_results():
    """Copy final numerical results and figures without copying geometry caches."""
    for name, relative in SOURCES.items():
        source = ROOT / relative
        if not source.is_dir():
            raise FileNotFoundError(source)

        files = sorted(path for path in source.rglob('*') if path.is_file() and (path.suffix.lower() in {'.csv', '.png', '.svg', '.pdf'} or path.name.endswith('_metrics.json')))
        if not any(path.suffix == '.csv' for path in files):
            raise RuntimeError(f'No CSV results in {source}')

        for path in files:
            destination = ROOT / 'results' / name / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)

        print(f'{name}: copied {len(files)} files')


if __name__ == '__main__':
    collect_results()

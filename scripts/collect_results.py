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
    'complexity_sensitivity': 'outputs/experiments/complexity_sensitivity',
    'complexity': 'outputs/experiments/complexity',
}


def collect_results(strict=False):
    """Copy final numerical results and figures without copying geometry caches."""
    sources = dict(SOURCES)
    for directory in (ROOT / "outputs/quantification").glob("*"):
        if directory.is_dir() and directory.name != "C5":
            sources[f"quantification/{directory.name}"] = directory.relative_to(ROOT)
    for name, relative in sources.items():
        source = ROOT / relative
        if not source.is_dir():
            if strict:
                raise FileNotFoundError(source)
            print(f"Skipping missing {source}")
            continue

        files = sorted(path for path in source.rglob('*') if path.is_file() and (path.suffix.lower() in {'.csv', '.png', '.svg', '.pdf'} or path.name.endswith('_metrics.json')))
        if not any(path.suffix == '.csv' for path in files):
            if strict:
                raise RuntimeError(f'No CSV results in {source}')
            print(f'Warning: no CSV results in {source}')

        for path in files:
            destination = ROOT / 'results' / name / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)

        print(f'{name}: copied {len(files)} files')


if __name__ == '__main__':
    collect_results()

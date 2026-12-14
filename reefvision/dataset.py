from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REEFS = ('C1', 'C2', 'C3', 'C4', 'C5', 'Kza', 'NR1')
YEARS = (2019, 2020, 2022)


def mesh_paths(reef):
    """Discover exactly one raw PLY mesh per survey year."""
    paths = list((ROOT / 'data/raw' / reef).rglob('*'))
    result = {}
    for year in YEARS:
        matches = [p for p in paths if p.is_file() and p.suffix.lower() == '.ply' and re.search(str(year) + r'(?!\d)', p.stem)]
        if len(matches) != 1:
            raise ValueError(f'{reef} {year}: expected one mesh, found {matches}')
        result[year] = matches[0]
    return result

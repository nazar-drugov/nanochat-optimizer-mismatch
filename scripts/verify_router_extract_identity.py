"""Check independently extracted manifests, allowing only node-local st_dev.

The same shared filesystem may have different mount device numbers on
separate compute nodes. Preserve every other field, including inode, path,
state ID, predecessor, source identity, and scientific measurement.
"""
import argparse
import csv
from itertools import zip_longest
from pathlib import Path


def verify(meta: Path, docs: Path) -> int:
    with meta.open(newline='') as a, docs.open(newline='') as b:
        left, right = csv.DictReader(a), csv.DictReader(b)
        fields = left.fieldnames
        required = {'checkpoint_device', 'checkpoint_inode', 'state_id', 'checkpoint_path'}
        if (not fields or len(fields) != len(set(fields)) or not required.issubset(fields)
                or fields != right.fieldnames):
            raise ValueError('manifest schema differs or missing identity fields')
        n = 0
        for n, (x, y) in enumerate(zip_longest(left, right), 1):
            if x is None or y is None or None in x or None in y or any(v is None for v in (*x.values(), *y.values())):
                raise ValueError(f'malformed or missing row {n}')
            if any(not r['checkpoint_device'].isdecimal() for r in (x, y)):
                raise ValueError(f'invalid device number at row {n}')
            differences = [k for k in fields if k != 'checkpoint_device' and x[k] != y[k]]
            if differences:
                raise ValueError(f'manifest row {n} differs: {differences}')
        if n == 0:
            raise ValueError('empty manifests')
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('meta', type=Path)
    p.add_argument('docs', type=Path)
    a = p.parse_args()
    print(f'Verified {verify(a.meta, a.docs):,} references; only node-local checkpoint_device may differ')


if __name__ == '__main__':
    main()

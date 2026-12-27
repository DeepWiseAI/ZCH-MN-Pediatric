#!/usr/bin/env python3
"""Reduce the per-model metrics CSVs to the eight quantities of Table 6.

The files in ``lesioncls/results_new_splits_open_ZCH_test/`` accumulated rows from
two versions of ``test.py``: the original 22-column layout (``acc``,
``lesion_f1_0``, ``auc``, ...) and the 9-column layout written afterwards
(``fold`` plus the eight quantities of Table 6).  This script keeps one fold-0
record per model and rewrites the file with the eight quantities alone, so the
shipped CSVs contain nothing that Table 6 does not report.

Nothing is recomputed.  When a 22-column record and a 9-column record come from
the same run (identical lesion-level accuracy), the 22-column record is used
because it carries the patient-level accuracy of the patient confusion matrix; the
9-column rows written by the earlier code repeated the lesion-level accuracy in
that column.  When the two come from different runs, the 9-column record is the
current one and is kept as is.

Run
---
    python datastatic/consolidate_test_metrics.py           # rewrite in place
    python datastatic/consolidate_test_metrics.py --check    # report only
"""

import argparse
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REPO = BASE_DIR.parent
RESULTS = REPO / 'lesioncls' / 'results_new_splits_open_ZCH_test'

COLUMNS = ['lesion_acc', 'lesion_f1', 'lesion_sen', 'lesion_spec',
           'pat_acc', 'pat_f1', 'pat_sen', 'pat_spec']
READ_COLUMNS = ['fold'] + COLUMNS


def parse(path):
    rows = [ln for ln in path.read_text(encoding='utf-8').splitlines() if ln.strip()]
    if not rows:
        return []
    header = rows[0].split(',')
    records = []
    for line in rows[1:]:
        fields = line.split(',')
        if len(fields) == 22 and len(header) == 22:
            d = dict(zip(header, fields))
            records.append({
                'schema': 22,
                'fold': d['fold'],
                'lesion_acc': float(d['acc']),
                'lesion_f1': float(d['lesion_f1_1']),
                'lesion_sen': float(d['lesion_recall_1']),
                'lesion_spec': float(d['lesion_specificity_0']),
                'pat_acc': float(d['pat_acc']),
                'pat_f1': float(d['pat_f1_1']),
                'pat_sen': float(d['pat_recall_1']),
                'pat_spec': float(d['pat_specificity_0']),
            })
        elif len(fields) == 9:
            d = dict(zip(READ_COLUMNS, fields))
            d['schema'] = 9
            for key in READ_COLUMNS:
                d[key] = float(d[key]) if key != 'fold' else d[key]
            records.append(d)
        elif len(fields) == 8:
            d = dict(zip(COLUMNS, fields))
            d['schema'] = 8
            for key in COLUMNS:
                d[key] = float(d[key])
            records.append(d)
    return records


def pick(records):
    nine = [r for r in records if r['schema'] in (8, 9)]
    twentytwo = [r for r in records if r['schema'] == 22]
    last9 = nine[-1] if nine else None
    last22 = twentytwo[-1] if twentytwo else None
    if last9 and last22 and abs(last22['lesion_acc'] - last9['lesion_acc']) <= 1e-4:
        return last22, 'same run as the 9-column record, patient-level accuracy from the patient confusion matrix'
    if last9:
        return last9, 'current 9-column record'
    if last22:
        return last22, 'last 22-column record'
    return None, 'no record'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='report, do not write')
    args = parser.parse_args()

    for model_dir in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        model = model_dir.name
        path = model_dir / f'{model}_test_metrics.csv'
        if not path.is_file():
            print(f'{model:<16} no CSV')
            continue
        records = parse(path)
        chosen, why = pick(records)
        if chosen is None:
            print(f'{model:<16} no record')
            continue
        print(f'{model:<16} rows={len(records)} -> 1 ({why})')
        if args.check:
            continue
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            writer.writerow([round(chosen[c], 4) for c in COLUMNS])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

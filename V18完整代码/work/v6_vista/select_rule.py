"""Screen fixed, image-only policies and test policy selection by held-out case."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def choice(row, rule):
    mode, operation, min_iou, min_ratio, max_ratio = rule
    if mode == 'base':
        return 'base', 'base'
    evidence = row[mode]
    if evidence['iou'] >= min_iou and min_ratio <= evidence['ratio'] <= max_ratio:
        return mode, operation
    return 'base', 'base'


def measure(case, rule):
    mode_ops = [choice(r, rule) for r in case['records']]
    values = [r['base'] if m == 'base' else r[m][o]
              for r, (m, o) in zip(case['records'], mode_ops)]
    present = [v for v in values if v[0]]
    hits = np.asarray([v[2] for v in present]).reshape(len(present), len(case['gt']))
    sizes = np.asarray([v[0] for v in present])
    iou = hits / (sizes[:, None] + case['gt'] - hits)
    valid = iou >= 0.10
    r, c = linear_sum_assignment(valid * (1 + iou / (1 + len(case['gt']))), maximize=True)
    matched = tuple(sorted(int(j) for i, j in zip(r, c) if valid[i, j]))
    return dict(case=case['case'], matched=matched, tp=len(matched), fp=len(present)-len(matched),
                fn=len(case['gt'])-len(matched), pred=sum(v[0] for v in present), gt=case['gt_union'],
                hit=sum(v[1] for v in present), changes=sum(m != 'base' for m, _ in mode_ops))


def totals(rows):
    out = {k: sum(r[k] for r in rows) for k in ('tp','fp','fn','pred','gt','hit','changes')}
    out['dice'] = 2 * out['hit'] / (out['pred'] + out['gt'])
    return out


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    cases = [json.loads(f.read_text()) for f in sorted(a.cache.glob('PT*.json'))]
    assert len(cases) == 10
    base = ('base','base',0,0,0)
    rules = [base, *product(('point','class'), ('full','intersection','union'),
                           (.00,.05,.10,.15,.20,.30,.40,.50,.60,.70),
                           (.00,.20,.40,.60,.80), (1.25,2,5,100))]
    results = {rule: [measure(case, rule) for case in cases] for rule in rules}
    baseline = results[base]
    assert totals(baseline)['tp'] == 20 and totals(baseline)['fp'] == 17

    def pick(indices):
        eligible = [(rule, totals([rows[i] for i in indices]))
                    for rule, rows in results.items()
                    if all(set(rows[i]['matched']).issuperset(baseline[i]['matched'])
                           and rows[i]['fp'] <= baseline[i]['fp'] for i in indices)]
        return max(eligible, key=lambda pair: (pair[1]['tp'], -pair[1]['fp'],
                                               pair[1]['dice'], -pair[1]['changes']))[0]

    best = pick(range(len(cases)))
    loo = []
    for i, case in enumerate(cases):
        rule = pick([j for j in range(len(cases)) if j != i])
        loo.append(dict(rule=str(rule), **results[rule][i]))
    summary = [dict(mode=r[0],operation=r[1],min_iou=r[2],min_ratio=r[3],max_ratio=r[4],
                    protects_matches=all(set(x['matched']).issuperset(y['matched'])
                                         for x,y in zip(rows,baseline)), **totals(rows))
               for r, rows in results.items()]
    write_csv(a.out/'screen.csv', summary)
    write_csv(a.out/'loo.csv', loo)
    featured = [('baseline',base), ('point_replace',('point','full',0,0,100)),
                ('class_replace',('class','full',0,0,100)), ('best',best)]
    for name, rule in featured:
        print(name, rule, totals(results[rule]))
    print('loo', totals(loo))
    (a.out/'decision.json').write_text(json.dumps(dict(rule=best, baseline=totals(baseline),
                                        selected=totals(results[best]), loo=totals(loo)), indent=2))


if __name__ == '__main__':
    main()

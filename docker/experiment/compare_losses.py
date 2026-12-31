"""Compare trained losses: AUC per run, seed means, bootstrap over drives.

  compare_losses.py <runs folder> <eigen_test.txt> <result.json>
Folders are named <loss>_s<seed> and hold the files of train_loss.py.
The point values use all pixels; the bootstrap uses every 20th pixel of each drive.
"""
import json
import os
import sys

import numpy as np

import protocol

NAMES = ('are', 'rmse', 'bad')
runs, listing, target = sys.argv[1:4]
drive = np.array([line.split('/')[1] for line in open(listing).read().split()])
names = sorted(set(drive))
labels = [x for x in ('binary', 'softmax', 'Gaussian', 'binary_asis') if os.path.isdir(os.path.join(runs, x + '_s0'))]
seeds = [s for s in (0, 1, 2) if all(os.path.exists(os.path.join(runs, '%s_s%d' % (x, s), 'meta.json')) for x in labels)]
table, small = {}, {}
for label in labels:
    for seed in seeds:
        folder = os.path.join(runs, '%s_s%d' % (label, seed))
        with open(os.path.join(folder, 'meta.json')) as f:
            counts = json.load(f)['counts']
        v = {k: np.fromfile(os.path.join(folder, k + '.f32'), np.float32) for k in ('gt', 'exp', 'ent')}
        err = protocol.errors(v['gt'], v['exp'])
        row = {}
        for n in NAMES:
            points = protocol.curve(v['ent'], err[n], n)
            best = protocol.curve(err[n], err[n], n).mean()
            row[n] = {'auc': float(points.mean()), 'first': float(points[0]), 'full': float(points[-1]),
                      'gain': float((points[-1] - points.mean()) / (points[-1] - best)), 'curve': points.round(4).tolist()}
        table['%s_s%d' % (label, seed)] = row
        of = np.repeat(drive, counts)[::20]
        small[label, seed] = [(v['ent'][::20][of == d], {n: err[n][::20][of == d] for n in NAMES}) for d in names]
        print(label, seed, {n: {k: round(x, 3) for k, x in row[n].items() if k != 'curve'} for n in NAMES}, flush=True)
rng = np.random.RandomState(0)
draws = {n: {x: [] for x in labels} for n in NAMES}
for _ in range(1000):
    pick = rng.randint(0, len(names), len(names))
    for label in labels:
        value = dict.fromkeys(NAMES, 0.0)
        for seed in seeds:
            parts = [small[label, seed][i] for i in pick]
            u = np.concatenate([p[0] for p in parts])
            order = np.argsort(u)
            for n in NAMES:
                e = np.concatenate([p[1][n] for p in parts])[order]
                total, ends = np.cumsum(e, dtype=np.float64), np.linspace(0, len(e), 21, dtype=int)[1:]
                points = total[ends - 1] / ends
                value[n] += (np.sqrt(points) if n == 'rmse' else points).mean() / len(seeds)
        for n in NAMES:
            draws[n][label].append(value[n])
result = {'runs': table, 'seeds': seeds, 'differences': {}}
for other in labels[1:]:
    for n in NAMES:
        per_seed = [table['binary_s%d' % s][n]['auc'] - table['%s_s%d' % (other, s)][n]['auc'] for s in seeds]
        d = np.array(draws[n]['binary']) - np.array(draws[n][other])
        entry = {'per_seed': per_seed, 'mean': float(np.mean(per_seed)), 'interval': np.percentile(d, [2.5, 97.5]).tolist()}
        result['differences']['binary - %s, %s' % (other, n)] = entry
        print('binary -', other, n, json.dumps(entry))
with open(target, 'w') as f:
    json.dump(result, f, indent=1)
print('COMPARE_DONE')

"""Compare protocol.py with the authors' utils/evaluation_utils.py on random predictions.

  check_protocol.py <authors' folder iros19mono_uncertainty> <kitti raw folder>
The authors' file is Python 2; a copy in a temporary folder gets three small changes.
"""
import glob
import os
import sys
import tempfile

import numpy as np

import protocol

with open(os.path.join(sys.argv[1], 'utils', 'evaluation_utils.py')) as f:
    text = f.read()
for old, new in (('np.array(map(float, value.split(\' \')))', 'np.array(list(map(float, value.split(\' \'))))'),
                 ('.iteritems()', '.items()'), ('np.int)', 'int)'), ('import pandas as pd', '')):
    text = text.replace(old, new)
folder = tempfile.mkdtemp()
with open(os.path.join(folder, 'authors_eval.py'), 'w') as f:
    f.write(text)
sys.path.insert(0, folder)
import authors_eval  # noqa: E402

rng = np.random.RandomState(0)
root = sys.argv[2]
scans = sorted(glob.glob(root + '/*/*/velodyne_points/data/*.bin'))
scans = [scans[i] for i in rng.choice(len(scans), 12, replace=False)]
gts = []
for scan in scans:
    date = os.path.join(root, os.path.relpath(scan, root).split('/')[0])
    mine = protocol.lidar_depth(date, scan, (375, 1242))
    theirs = authors_eval.generate_depth_map(date + '/', scan, (375, 1242), 2, False, True).astype(np.float32)
    assert np.array_equal(mine, theirs), scan
    gts.append(mine)
print('depth maps equal:', len(gts))
for dataset in ('kitti', 'nyu'):
    if dataset == 'nyu':
        gts = [rng.uniform(0.2, 11, (480, 640)).astype(np.float32) for _ in range(4)]
    preds = [np.clip(g, 1, 80) * np.exp(rng.normal(0, 0.2, g.shape)).astype(np.float32) for g in gts]
    unc = [rng.rand(*g.shape).astype(np.float32) for g in gts]
    low, high = protocol.LIMITS[dataset]
    masks = [protocol.valid_mask(dataset, g) for g in gts]
    err = [protocol.errors(g[m], np.clip(p, low, high)[m]) for g, p, m in zip(gts, preds, masks)]
    px, im = authors_eval.evaluate_depth(dataset, gts, [p.copy() for p in preds], unc, unc, unc, vis=False)
    roc = authors_eval.roc_eval(px, px=True)
    pooled = {n: np.concatenate([e[n] for e in err]) for n in err[0]}
    u = np.concatenate([x[m] for x, m in zip(unc, masks)])
    pairs = [(px['abs_rel'].mean(), protocol.summary(pooled['are'], 'are')),
             (np.sqrt(px['rms'].mean()), protocol.summary(pooled['rmse'], 'rmse')),
             (px['a1'].mean(), 100 - protocol.summary(pooled['bad'], 'bad')),
             (im['rms'].mean(), np.mean([protocol.summary(e['rmse'], 'rmse') for e in err])),
             (roc['abs_rel'].mean(), protocol.curve(u, pooled['are'], 'are').mean()),
             (roc['rms'].mean(), protocol.curve(u, pooled['rmse'], 'rmse').mean()),
             (100 - roc['a1'].mean(), protocol.curve(u, pooled['bad'], 'bad').mean())]
    for a, b in pairs:
        print(dataset, '%.5f %.5f' % (a, b))
        assert abs(a - b) < 2e-4 * abs(a) + 1e-6
print('PROTOCOL_OK')

"""Accuracy, uncertainty curves and hypotheses from the files of infer.py.

  score.py <folder> [<result.json>]
"""
import json
import os
import sys

import numpy as np

import protocol

NAMES = ('are', 'rmse', 'bad')


def aggregate(err, ends):
    starts = np.concatenate([[0], ends[:-1]])
    pixel, image = {}, {}
    for n in NAMES:
        pixel[n] = protocol.summary(err[n], n)
        parts = [protocol.summary(err[n][a:b], n) for a, b in zip(starts, ends) if b > a]
        image[n] = float(np.mean(parts))
    for d in (pixel, image):
        d['delta1'] = 100 - d.pop('bad')
    return {'pixel': pixel, 'image': image}


def rank(err, orders):
    table = {}
    for label, uncertainty in orders.items():
        table[label] = {}
        order = None if uncertainty is None else np.argsort(uncertainty)
        for n in NAMES:
            points = protocol.curve(err[n], err[n], n, order)
            table[label][n] = {'auc': float(points.mean()), 'curve': [round(float(p), 4) for p in points]}
    return table


def main():
    folder = sys.argv[1]
    with open(os.path.join(folder, 'meta.json')) as f:
        meta = json.load(f)
    v = {k: np.fromfile(os.path.join(folder, k + '.f32'), dtype=np.float32)
         for k in ('gt', 'raw', 'exp', 'ml', 'ent', 'entropy_asis', 'conf', 'exp_edges')}
    ends = np.cumsum(meta['counts'])
    result = {'dataset': meta['dataset'], 'size': meta['size'], 'images': len(ends), 'pixels': int(ends[-1]),
              'accuracy': {}, 'median_ms': meta['median_ms']}
    for key in ('ml', 'exp', 'exp_edges'):
        err = protocol.errors(v['gt'], v[key])
        result['accuracy'][key] = aggregate(err, ends)
        result['accuracy'][key]['median_log_ratio'] = float(np.median(np.log(v[key] / v['gt'])))
        if key == 'ml':
            result['ranking_ml'] = rank(err, {'entropy': v['ent'], 'oracle': None})
        if key == 'exp':
            result['ranking'] = rank(err, {
                'entropy': v['ent'], 'oracle': None, 'one minus max prob': v['conf'], 'predicted depth': v['exp'],
                'entropy as released (NaN last)': v['entropy_asis'],
                'random': np.random.RandomState(0).rand(len(v['gt']))})
            result['nan_entropy_share'] = float(np.isnan(v['entropy_asis']).mean())
            inside = {}
            for label, u in (('entropy', v['ent']), ('predicted depth', v['exp']), ('oracle', None), ('random', 0)):
                points = []
                for a, b in zip(np.concatenate([[0], ends[:-1]]), ends):
                    e = err['are'][a:b]
                    if len(e) < 100:
                        continue
                    order = e if u is None else np.random.RandomState(b % 1000).rand(b - a) if label == 'random' else u[a:b]
                    points.append(protocol.curve(order, e, 'are').mean())
                inside[label] = {'mean': float(np.mean(points)), 'per_image': [round(float(p), 3) for p in points]}
            result['ranking_inside_images_are'] = inside
    known = v['raw'] > 0
    if meta['dataset'] == 'nyu':
        inrange = known & (v['raw'] > 0.5) & (v['raw'] < 10)
        sub = np.cumsum(np.add.reduceat(inrange.astype(np.int64), np.concatenate([[0], ends[:-1]])))
        raw = {'share': float(inrange.mean())}
        for key in ('ml', 'exp'):
            err = protocol.errors(v['raw'][inrange], v[key][inrange])
            raw[key] = aggregate(err, sub)
        raw['ranking'] = rank(err, {'entropy': v['ent'][inrange], 'oracle': None})
        result['raw_ground_truth'] = raw
    result['hypotheses'] = {'M': meta['top']} if meta['multi'] else {}
    if meta['multi']:
        hypotheses(meta, result)
    if len(sys.argv) > 2:
        with open(sys.argv[2], 'w') as f:
            json.dump(result, f, indent=1)
    show(result)


def hypotheses(meta, result):
    multi = np.array(meta['multi'])                 # image, kind, metric, M
    weight = np.array(meta['counts'], dtype=float)
    for k, kind in enumerate(('highest scores', 'nearest bins')):
        for m, n in enumerate(NAMES):
            pixel = (multi[:, k, m] * weight[:, None]).sum(0) / weight.sum()
            image = multi[:, k, m]
            if n == 'rmse':
                pixel, image = pixel ** 0.5, image ** 0.5
            result['hypotheses'].setdefault(kind, {})[n] = {
                'pixel': [round(float(p), 3) for p in pixel], 'image': [round(float(p), 3) for p in image.mean(0)]}


def show(r):
    print('%s %s: %d images, %d pixels' % (r['dataset'], r['size'], r['images'], r['pixels']))
    for key, a in r['accuracy'].items():
        for how in ('pixel', 'image'):
            print('  %-9s %-5s ARE %.2f %% RMSE %.3f delta1 %.2f %%' % (key, how, a[how]['are'], a[how]['rmse'], a[how]['delta1']))
        print('  %-9s median log(pred/gt) %.4f' % (key, a['median_log_ratio']))
    for label, t in r['ranking'].items():
        print('  AUC %-32s ARE %.2f RMSE %.3f 1-delta1 %.2f' % (label, t['are']['auc'], t['rmse']['auc'], t['bad']['auc']))
    t = r['ranking']
    for n in NAMES:
        o, f = t['oracle'][n]['auc'], t['random'][n]['auc']
        print('  gain %s: entropy %.3f, predicted depth %.3f' % (
            n, (f - t['entropy'][n]['auc']) / (f - o), (f - t['predicted depth'][n]['auc']) / (f - o)))
    print('  ARE curve', t['entropy']['are']['curve'])
    print('  NaN entropy share %.5f' % r['nan_entropy_share'])
    print('  inside images', {k: round(x['mean'], 3) for k, x in r['ranking_inside_images_are'].items()})
    print('  hypotheses', json.dumps(r['hypotheses']))
    if 'raw_ground_truth' in r:
        g = r['raw_ground_truth']
        print('  raw gt: share %.3f' % g['share'], g['ml'], g['exp'],
              'AUC ARE %.2f RMSE %.3f 1-delta1 %.2f' % tuple(g['ranking']['entropy'][n]['auc'] for n in NAMES))


if __name__ == '__main__':
    main()

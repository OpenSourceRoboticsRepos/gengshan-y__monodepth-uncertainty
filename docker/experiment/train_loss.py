"""Train the authors' network with one of their losses and predict the KITTI test set.

  train_loss.py --code <iros19mono_uncertainty> --imagenet <resnet_v1_50.ckpt> --train <train.npz>
                --test <test.npz> --raw <raw folder> --out <folder> --loss binary|softmax|Gaussian --seed 0
Binary labels: the formula of the paper (Eq. 4, Gaussian around the depth bin), which is in the authors'
code as a comment. The active code has a sharper label with another centre; --loss binary_asis uses it.
Model and losses come from the authors' training archive (not included here), changed at run time:
imports for TensorFlow 2.13, and the image size. Data loading, augmentation (as in their loader)
and the loop are ours. Output: the files that score.py reads.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

import protocol

HERE = os.path.dirname(os.path.abspath(__file__))


class Params(object):
    dataset, dropout, mcsample, mho, fixweights, lowres = 'kitti', False, 1, 1, False, False


def load_authors_model(code, size, asis):
    folder = os.path.join(tempfile.mkdtemp(), 'code')
    shutil.copytree(code, folder)
    subprocess.check_call([sys.executable, os.path.join(HERE, 'port_to_tf2.py'), folder], stdout=subprocess.DEVNULL)
    path = pathlib.Path(folder, 'monodepth_model.py')
    text = path.read_text()
    old = 'self.shape = [384,1152] # output resolution'
    if old not in text:
        raise SystemExit('the authors\' model file is not the expected one')
    # the authors' commented lines for "log binary classifier gaussian soft label", first occurrence
    start = text.index('              #  self.lidar_c5 = math_ops._bucketize')
    stop = text.index('                self.err_dist = tf.nn.sigmoid_cross_entropy_with_logits', start)
    block = text[start:stop]
    label = [line.replace('              #  ', '                ', 1) for line in block.split('\n') if line.startswith('              #  ')]
    if not asis:
        text = text[:start] + '\n'.join(label) + '\n' + text[stop:]
    path.write_text(text.replace(old, 'self.shape = [%d,%d]' % tuple(size)).replace('math_ops._bucketize', 'math_ops.bucketize'))
    Params.config_path = os.path.join(folder, 'configs', 'model-1s64.config')
    sys.path.insert(0, folder)
    import monodepth_model
    return monodepth_model


def augment(rng, rgb, depth):
    """Flip; with probability 0.5 random gamma, brightness and colour (monodepth_dataloader.py)."""
    x = rgb.astype(np.float32) / 255
    if rng.rand() > 0.5:
        x, depth = x[:, ::-1], depth[:, ::-1]
    if rng.rand() > 0.5:
        x = x ** rng.uniform(0.8, 1.2) * rng.uniform(0.5, 2.0) * rng.uniform(0.8, 1.2, 3).astype(np.float32)
        x = np.clip(x, 0, 1)
    return x.astype(np.float32), depth[..., None].astype(np.float32) / 256


def main():
    parser = argparse.ArgumentParser()
    for name in ('code', 'imagenet', 'train', 'test', 'raw', 'out', 'loss'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--no-test', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = np.load(args.train)
    rgbs, depths = data['rgb'], data['depth']
    size = rgbs.shape[1:3]
    upstream = load_authors_model(args.code, size, args.loss == 'binary_asis')
    tf = upstream.tf
    import tensorflow
    tf.disable_v2_behavior()
    tensorflow.config.experimental.enable_tensor_float_32_execution(False)
    tf.set_random_seed(args.seed)
    Params.clsmode, Params.perbatch_size = args.loss.replace('_asis', ''), args.batch

    def batches():
        rng = np.random.RandomState(args.seed)       # the same order and augmentation for every loss
        while True:
            for i in np.array_split(rng.permutation(len(rgbs))[:len(rgbs) // args.batch * args.batch], len(rgbs) // args.batch):
                pairs = [augment(rng, rgbs[j], depths[j]) for j in i]
                yield np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])

    dataset = tf.data.Dataset.from_generator(
        batches, (tf.float32, tf.float32), ((args.batch,) + size + (3,), (args.batch,) + size + (1,))).prefetch(4)
    x, y = tf.data.make_one_shot_iterator(dataset).get_next()
    with tf.variable_scope(tf.get_variable_scope()):
        model = upstream.MonodepthModel(Params, 'train', x, y)
        single = tf.placeholder(tf.float32, (1,) + size + (3,))
        test = upstream.MonodepthModel(Params, 'test', single, reuse_variables=True)
    step = tf.train.get_or_create_global_step()
    rate = tf.train.piecewise_constant(step, [args.steps * 3 // 4], [1e-4, 1e-5])
    optimizer = tf.train.AdamOptimizer(rate)
    if not args.no_amp:
        optimizer = tf.train.experimental.enable_mixed_precision_graph_rewrite(optimizer)
    updates = [u for u in tf.get_collection(tf.GraphKeys.UPDATE_OPS) if not u.name.startswith('model_1/')]
    with tf.control_dependencies(updates):
        train = optimizer.minimize(model.total_loss, global_step=step)
    config = tf.ConfigProto(allow_soft_placement=True, intra_op_parallelism_threads=3, inter_op_parallelism_threads=2)
    config.gpu_options.allow_growth = True
    session = tf.Session(config=config)
    session.run(tf.global_variables_initializer())
    names = {v.op.name.replace('model/encoder/', '', 1): v for v in tf.global_variables()
             if v.op.name.startswith('model/encoder/resnet') and 'Adam' not in v.op.name}
    tf.train.Saver(names).restore(session, args.imagenet)
    print('updates', len(updates), 'imagenet variables', len(names), 'frames', len(rgbs), 'batch', args.batch, flush=True)
    history, begin, last = [], time.time(), time.time()
    window = []
    for i in range(1, args.steps + 1):
        _, loss = session.run([train, model.total_loss])
        window.append(float(loss))
        if i % 100 == 0 or i == args.steps:
            history.append([i, float(np.mean(window)), round(time.time() - begin, 1)])
            print('step %d loss %.4f  %.1f images/s' % (i, history[-1][1], len(window) * args.batch / (time.time() - last)), flush=True)
            window, last = [], time.time()
    if not np.isfinite(history[-1][1]):
        raise SystemExit('FAILED: the loss is not finite')
    os.makedirs(args.out, exist_ok=True)
    record = {'loss': args.loss, 'seed': args.seed, 'steps': args.steps, 'batch': args.batch, 'size': size,
              'frames': len(rgbs), 'amp': not args.no_amp, 'train_seconds': time.time() - begin, 'history': history}
    if args.no_test:
        print('TRAIN_DONE', json.dumps(record)[:300])
        return
    predict(session, single, test, args, record)


def predict(session, single, model, args, record):
    data = np.load(args.test)
    names, rgbs = data['names'], data['rgb']
    low, high = protocol.LIMITS['kitti']
    maps = {'exp': model.expectation, 'ml': model.most_likely, 'ent': model.entropy, 'conf': model.conf}
    keys = ('gt', 'raw', 'exp', 'ml', 'ent', 'entropy_asis', 'conf', 'exp_edges')
    files = {k: open(os.path.join(args.out, k + '.f32'), 'wb') for k in keys}
    counts, times = [], []
    for name, rgb in zip(names, rgbs):
        height, width = cv2.imread(os.path.join(args.raw, name)).shape[:2]
        scan = os.path.join(args.raw, name.replace('image_02', 'velodyne_points')[:-4] + '.bin')
        gt = protocol.lidar_depth(os.path.join(args.raw, name.split('/')[0]), scan, (height, width))
        begin = time.time()
        out = session.run(maps, {single: rgb[None].astype(np.float32) / 255})
        times.append(time.time() - begin)
        mask = protocol.valid_mask('kitti', gt)
        full = {k: cv2.resize(np.nan_to_num(v[0, :, :, 0]) if k == 'ent' else v[0, :, :, 0], (width, height))[mask]
                for k, v in out.items()}
        row = {'gt': gt[mask], 'raw': gt[mask], 'exp': np.clip(full['exp'], low, high), 'ml': np.clip(full['ml'], low, high),
               'ent': full['ent'], 'entropy_asis': full['ent'], 'conf': -full['conf'] if args.loss != 'Gaussian' else full['conf'],
               'exp_edges': np.clip(full['exp'], low, high)}
        for k in keys:
            files[k].write(row[k].astype(np.float32).tobytes())
        counts.append(int(mask.sum()))
    for f in files.values():
        f.close()
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump({'dataset': 'kitti', 'size': record['size'], 'counts': counts, 'top': [1, 2, 3, 5, 10], 'multi': [],
                   'median_ms': float(np.median(times) * 1000), 'training': record}, f)
    print('RUN_DONE', args.loss, args.seed, len(counts))


if __name__ == '__main__':
    main()

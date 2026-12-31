"""Run the released model on a test set and keep the values at the scored pixels.

  infer.py --dataset nyu   --data <nyu_depth_v2_labeled.mat> --list nyu_test.txt   --out <folder>
  infer.py --dataset kitti --data <raw folder>               --list eigen_test.txt --out <folder>
  --size HxW     network input (default: the authors' 480x640 and 384x1152)
  --no-hypotheses   skip the part with several hypotheses (faster)
  --decoder-bn-test   stored batch statistics in the decoder too (upstream uses those of the image)
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.environ.get('MONO_CODE', '/opt/mono'))
import monodepth_model as upstream  # noqa: E402
import protocol  # noqa: E402

tf = upstream.tf
TOP = (1, 2, 3, 5, 10)


class Params(object):
    config_path = os.environ.get('MONO_CODE', '/opt/mono') + '/configs/model-1s100.config'
    dropout = False


def build(size, bn_test=False):
    if tf.__version__.startswith('2'):
        import tensorflow
        tf.disable_v2_behavior()
        tensorflow.config.experimental.enable_tensor_float_32_execution(False)
    image = tf.placeholder(tf.uint8, (None, None, 3))
    x = tf.image.convert_image_dtype(image, tf.float32)
    x = tf.image.resize_images(x, size, tf.image.ResizeMethod.AREA)[None]
    with upstream.slim.arg_scope([upstream.slim.batch_norm], **({'is_training': False} if bn_test else {})):
        model = upstream.MonodepthModel(Params, 'test', x, size)
    edges = tf.constant(model.y3bins)
    prob = model.prob
    safe = -tf.reduce_sum(tf.where(prob > 0, prob * tf.log(tf.maximum(prob, 1e-45)), tf.zeros_like(prob)), -1)
    top = tf.nn.top_k(prob, k=TOP[-1])[1]
    out = {'exp': model.expectation[0, :, :, 0], 'ml': model.most_likely[0, :, :, 0], 'ent': safe[0],
           'entropy_asis': model.entropy[0, :, :, 0], 'conf': 1 - model.conf[0, :, :, 0],
           'exp_edges': tf.exp(tf.tensordot(prob, edges, [-1, 0]))[0],
           'top': tf.exp(tf.gather(model.my3bins, top))[0], 'mode': tf.argmax(prob, -1)[0]}
    config = tf.ConfigProto(allow_soft_placement=True, intra_op_parallelism_threads=3, inter_op_parallelism_threads=1)
    config.gpu_options.allow_growth = True
    session = tf.Session(config=config)
    root = os.environ.get('MONO_CODE', '/opt/mono')
    tf.train.Saver().restore(session, root + '/weights-kitti-nyu-resizespp-100-v2/model-320000')
    centres = np.exp(session.run(model.my3bins))
    return session, image, out, centres


def samples(args):
    with open(args.list) as f:
        names = f.read().split()
    if args.dataset == 'nyu':
        import h5py
        with h5py.File(args.data, 'r') as f:
            for name in names:
                i = int(name) - 1
                yield f['images'][i].transpose(2, 1, 0), f['depths'][i].T, f['rawDepths'][i].T
    else:
        for name in names:
            rgb = cv2.imread(os.path.join(args.data, name))[:, :, ::-1]
            scan = os.path.join(args.data, name.replace('image_02', 'velodyne_points')[:-4] + '.bin')
            gt = protocol.lidar_depth(os.path.join(args.data, name.split('/')[0]), scan, rgb.shape[:2])
            yield rgb, gt, gt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['nyu', 'kitti'], required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--list', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--size', default='')
    parser.add_argument('--decoder-bn-test', action='store_true')
    parser.add_argument('--no-hypotheses', action='store_true')
    args = parser.parse_args()
    size = [int(v) for v in (args.size or {'nyu': '480x640', 'kitti': '384x1152'}[args.dataset]).split('x')]
    session, image, out, centres = build(size, args.decoder_bn_test)
    if args.no_hypotheses:
        del out['top'], out['mode']
    low, high = protocol.LIMITS[args.dataset]
    keys = ('gt', 'raw', 'exp', 'ml', 'ent', 'entropy_asis', 'conf', 'exp_edges')
    os.makedirs(args.out, exist_ok=True)
    files = {k: open(os.path.join(args.out, k + '.f32'), 'wb') for k in keys}
    counts, multi, times = [], [], []
    for rgb, gt, raw in samples(args):
        begin = time.time()
        maps = session.run(out, {image: rgb})
        times.append(time.time() - begin)
        mask = protocol.valid_mask(args.dataset, gt)
        shape = gt.shape[::-1]
        picked = {'gt': gt[mask], 'raw': raw[mask]}
        for key in keys[2:]:
            full = maps[key] if maps[key].shape == gt.shape else cv2.resize(maps[key], shape)
            picked[key] = full[mask]
        for key in ('exp', 'ml', 'exp_edges'):
            picked[key] = np.clip(picked[key], low, high)
        for key in keys:
            files[key].write(picked[key].astype(np.float32).tobytes())
        counts.append(int(mask.sum()))
        if len(counts) % 50 == 0:
            print(len(counts), 'images', flush=True)
        if args.no_hypotheses:
            continue
        # several hypotheses: highest scores, and as a control the bins nearest to the best one
        steps = np.array([0, 1, -1, 2, -2, 3, -3, 4, -4, 5])
        near = centres[np.clip(maps['mode'][..., None] + steps, 0, len(centres) - 1)].astype(np.float32)
        row = []
        for stack in (maps['top'], near):
            values = np.stack([np.clip((stack[..., m] if stack.shape[:2] == gt.shape else
                                        cv2.resize(stack[..., m], shape))[mask], low, high) for m in range(TOP[-1])])
            err = protocol.errors(picked['gt'][None], values)
            row.append([[float(err[e][:m].min(0).mean(dtype=np.float64)) for m in TOP] for e in ('are', 'rmse', 'bad')])
        multi.append(row)
    for f in files.values():
        f.close()
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump({'dataset': args.dataset, 'size': size, 'counts': counts, 'top': TOP, 'multi': multi,
                   'median_ms': float(np.median(times) * 1000)}, f)
    print('INFER_DONE', args.dataset, size, len(counts), 'images', sum(counts), 'pixels')


if __name__ == '__main__':
    main()

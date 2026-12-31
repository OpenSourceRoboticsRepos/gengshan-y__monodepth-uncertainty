"""Resize KITTI training frames once: images (area) and sparse LiDAR depth.

  prepare_kitti.py <raw folder> <list> <out.npz> [HxW]
A LiDAR point keeps its value and moves to the pixel of the smaller image; the nearest wins.
"""
import os
import sys

import cv2
import numpy as np

import protocol

root, names, target = sys.argv[1], open(sys.argv[2]).read().split(), sys.argv[3]
H, W = [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '256x768').split('x')]
cv2.setNumThreads(2)
rgbs = np.zeros((len(names), H, W, 3), np.uint8)
depths = np.zeros((len(names), H, W), np.uint16)
for i, name in enumerate(names):
    bgr = cv2.imread(os.path.join(root, name))
    h, w = bgr.shape[:2]
    rgbs[i] = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    scan = os.path.join(root, name.replace('image_02', 'velodyne_points')[:-4] + '.bin')
    depth = protocol.lidar_depth(os.path.join(root, name.split('/')[0]), scan, (h, w))
    v, u = np.nonzero(depth)
    d = depth[v, u]
    order = np.argsort(-d)                      # far first, so the nearest is written last
    small = np.zeros((H, W), np.float32)
    small[(v * H // h)[order], (u * W // w)[order]] = d[order]
    depths[i] = np.round(small * 256)
    if (i + 1) % 250 == 0:
        print(i + 1, 'frames, share of pixels with depth %.3f' % (depths[i] > 0).mean(), flush=True)
np.savez(target, rgb=rgbs, depth=depths, names=np.array(names))
print('PREPARE_DONE', len(names))

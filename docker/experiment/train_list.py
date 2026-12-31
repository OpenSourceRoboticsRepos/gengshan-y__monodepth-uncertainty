"""Draw the training frames of our comparison from the authors' eigen_train_files.txt.

  train_list.py <eigen_train_files.txt> <out.txt> [number]
"""
import random
import sys

with open(sys.argv[1]) as f:
    frames = [line.split()[0].replace('KITTI/', '', 1).replace('.jpg', '.png') for line in f]
random.Random(0).shuffle(frames)
with open(sys.argv[2], 'w') as f:
    f.write('\n'.join(frames[:int(sys.argv[3]) if len(sys.argv) > 3 else 3000]) + '\n')

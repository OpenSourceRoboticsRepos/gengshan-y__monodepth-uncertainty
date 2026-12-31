"""Make a copy of the upstream code run with TensorFlow 2.13 (TF1 mode).

TensorFlow 1.x has no build for recent NVIDIA GPUs. Only import lines change:
tensorflow -> tensorflow.compat.v1, tensorflow.contrib -> tf_slim.
  port_to_tf2.py <folder with the copy>
"""
import pathlib
import sys

RULES = [
    ('import tensorflow as tf', 'import tensorflow.compat.v1 as tf'),
    ('import tensorflow.contrib.slim as slim', 'import tf_slim as slim'),
    ('from tensorflow.contrib import layers as layers_lib', 'from tf_slim.layers import layers as layers_lib'),
    ('from tensorflow.contrib import layers', 'from tf_slim.layers import layers'),
    ('from tensorflow.contrib.framework.python.ops import', 'from tf_slim.ops.arg_scope import'),
    ('from tensorflow.contrib.layers.python.layers import', 'from tf_slim.layers import'),
]

root = pathlib.Path(sys.argv[1])
for path in sorted(root.glob('*.py')) + sorted((root / 'utils').glob('*.py')):
    lines = path.read_text().split('\n')
    for i, line in enumerate(lines):
        for old, new in RULES:
            if line.startswith(old):
                lines[i] = line.replace(old, new)
                print('%s:%d: %s' % (path.name, i + 1, lines[i]))
                break
    path.write_text('\n'.join(lines))

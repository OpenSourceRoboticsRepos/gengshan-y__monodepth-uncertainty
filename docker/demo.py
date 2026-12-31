"""Demo: the two README examples, then depth error and uncertainty ranking on 9 KITTI test images."""
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = ROOT + '/weights-kitti-nyu-resizespp-100-v2/model-320000'
EXAMPLES = (('KITTI', 'kitti_2011_09_26_drive_0001_sync_02_0000000012.jpg', 100, 'kitti-exp.png', 1.0),
            ('NYU', 'nyu_1449.jpg', 10, 'nyu-exp.png', 10 / 255.0))


def read_pfm(path):
    with open(path, 'rb') as f:
        f.readline()
        width, height = [int(v) for v in f.readline().split()]
        f.readline()
        return np.frombuffer(f.read(), '<f4').reshape(height, width)[::-1]


def main():
    work = os.environ.get('DEMO_OUT') or tempfile.mkdtemp()
    good = True
    for name, image, limit, figure, metres in EXAMPLES:
        subprocess.check_call([
            sys.executable, ROOT + '/test.py', '--check', WEIGHTS, '--con', ROOT + '/configs/model-1s100.config',
            '--input_image', ROOT + '/figs/' + image, '--max_depth', str(limit)], cwd=work)
        depth = read_pfm(work + '/disp0.pfm')
        # the shipped picture has whole grey levels: 1 m each for KITTI, 4 cm for NYU
        shipped = cv2.resize(cv2.imread(ROOT + '/figs/' + figure, -1).astype(np.float32), depth.shape[::-1])
        ok = shipped * metres >= 1              # test.py clips the pfm file at 1 m
        difference = np.mean(np.abs(depth[ok] / metres - shipped[ok]))
        good &= difference < 1
        print('[demo] README example %-5s depth %.1f to %.1f m, mean difference to figs/%s: %.2f grey levels'
              % (name, depth.min(), depth.max(), figure, difference), flush=True)
    tools = ROOT + '/docker/experiment/'
    subprocess.check_call([sys.executable, tools + 'infer.py', '--dataset', 'kitti', '--data', '/opt/kitti',
                           '--list', ROOT + '/docker/demo_frames.txt', '--out', work + '/kitti'])
    subprocess.check_call([sys.executable, tools + 'score.py', work + '/kitti', work + '/kitti.json'],
                          stdout=subprocess.DEVNULL)
    with open(work + '/kitti.json') as f:
        result = json.load(f)
    accuracy = result['accuracy']['exp']['pixel']
    auc = {k: v['are']['auc'] for k, v in result['ranking'].items()}
    gain = (auc['random'] - auc['entropy']) / (auc['random'] - auc['oracle'])
    curve = result['ranking']['entropy']['are']['curve']
    print('[demo] %d KITTI test images: relative error %.1f %%, RMSE %.2f m, delta1 %.1f %%'
          % (result['images'], accuracy['are'], accuracy['rmse'], accuracy['delta1']))
    print('[demo] relative error of the 20 / 50 / 80 / 100 %% most certain pixels: %.1f / %.1f / %.1f / %.1f %%'
          % (curve[3], curve[9], curve[15], curve[19]))
    print('[demo] area under the curve: entropy %.2f, random %.2f, oracle %.2f (gain %.2f of 1)'
          % (auc['entropy'], auc['random'], auc['oracle'], gain))
    good &= accuracy['are'] < 15 and gain > 0.5
    print('[demo] RESULT: ' + ('PASS' if good else 'FAIL'))
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())

# CLAUDE.md

Code of "Inferring Distributions Over Depth from a Single Image" (Yang, Hu, Ramanan, IROS 2019, arXiv 1912.06268).
A ResNet-50 encoder-decoder gives a score for each of 100 depth bins (0.5 to 80 m, even in log space) per pixel. A softmax turns
the scores into a distribution. Its mean is the depth, its entropy the uncertainty.

## Upstream files

- `test.py`: one image in, four files out in the current folder (`output-ml.png`, `output-exp.png`, `output-entropy.png`, `disp0.pfm`).
- `monodepth_model.py`: network, most likely depth, expected depth, entropy. `utils/`: ResNet (slim) and PFM writer.
- `configs/`: number of bins (100 for the released weights, 64 for the models of the paper).
- Weights and training code are separate downloads (links in the README). Training and evaluation code are not in the repository.

## Notes

- Python 3.6, TensorFlow 1.8. `--check` and `--con` in the README are short forms of `--checkpoint_path` and `--config_path`.
- `test.py` cuts the checkpoint path at the first dot, so paths such as `./weights/...` do not work.
- The input is resized to multiples of 32. The pooling needs at least 256 pixels per side.
- The entropy is NaN where a bin probability becomes 0; `test.py` replaces it by 0.

## Docker (added for the replication)

- `docker/Dockerfile`, `docker/demo.py`: TensorFlow 1.8 on the CPU, README examples and 9 KITTI test images.
- `docker/experiment/`: full evaluation and the training comparison on a recent GPU (`Dockerfile.gpu`, TensorFlow 2.13 in TF1 mode).
  `port_to_tf2.py` changes the imports in a copy, `infer.py` runs the released model, `score.py` computes errors and curves,
  `train_loss.py` trains with the authors' losses (needs their training archive).

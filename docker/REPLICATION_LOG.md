---
venue: IROS
year: 2019
repo: gengshan-y__monodepth-uncertainty
url: https://github.com/gengshan-y/monodepth-uncertainty
commit: 700f2d4
paper: "Inferring Distributions Over Depth from a Single Image"
languages: Python (TensorFlow 1)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, docker/ (Dockerfile, demo.py, demo_frames.txt, experiment/)
base_image: "python:3.6.15-slim-bullseye (demo); tensorflow/tensorflow:2.13.0-gpu (full evaluation and training)"
gpu_required: "optional (demo and released model run on the CPU; training needs a GPU)"
data: "downloaded: authors' weights (604 MB); NYU-v2 labelled set (3.0 GB); KITTI raw, single files through HTTP ranges (30 MB for the demo, 1.9 GB for the test split, 8.4 GB for training)"
demo: "runs the two README examples, then scores depth and uncertainty on 9 KITTI test images (CPU, 1.3 minutes)"
run_command: "docker build -f docker/Dockerfile -t osrr/gengshan-y__monodepth-uncertainty:demo . && docker run --rm --cpus 3 --memory 8g osrr/gengshan-y__monodepth-uncertainty:demo"
result: partial
result_detail: "Released mixed model on the full test sets. NYU ARE 15.7 %, RMSE 0.561 m (paper 15.3, 0.541): reproduced. KITTI 10.3 %, 4.22 m (paper 9.9, 3.97): partly. Uncertainty from entropy: 78 % (KITTI) and 40 % (NYU) of the possible gain over random order (paper 74 and 42 %). In a short training (6 runs), Binary has a lower AUC than Softmax (6.40 against 6.92) and than Gaussian (11.89, a loss that this schedule may not suit)"
fixes: "unmodified code runs with TensorFlow 1.8 on the CPU; for a recent GPU only imports were changed (TensorFlow 2.13 in TF1 mode, tf_slim), same output; evaluation protocol written again and checked against the authors' training archive"
image_size: 1.38 GB
build_minutes: 2
work_minutes: 260
date: "2026-12-31"
---

## Summary

The paper turns depth estimation from one image into many yes/no questions, one per depth interval. This gives a distribution of depth for each pixel. The entropy of this
distribution tells how uncertain the network is. The paper reports accurate depth and better uncertainty than a softmax loss and a Gaussian model, on KITTI and NYU-v2.

The repository has the test code for one image. The README links to weights and to the training code. The released weights are the "mixed" model, trained on KITTI and NYU together
(Table IV of the paper). The models of Tables I and II, one per dataset, are not released.

- **Accuracy of the released model: reproduced on NYU, partly on KITTI with the inference named in the paper.** With the expected depth, both datasets agree with Table IV almost to the last digit.
- **Uncertainty: reproduced.** Entropy ranks the pixels well on both full test sets. It gives 78 % (KITTI) and 40 % (NYU) of the possible gain over random order. The paper's curves give 74 % and 42 %.
- **Several hypotheses (Fig. 9): reproduced as a trend.**
- **Binary against Softmax: reproduced in a short training.** The AUC is lower in both seeds, and the Softmax curve has the shape shown in Fig. 7: its most certain pixels are not its best ones.
- **Binary against Gaussian: same direction, but the size of our gap says little.** The rule we wrote beforehand is met. Our Gaussian networks are much less accurate than the others, which is not so in the paper. The short schedule may simply not suit this loss.

The result is partial: the KITTI accuracy is only partly reproduced under our rule, and the losses were compared with about 2 % of the paper's training steps, not with the final models.

## Repository

- `test.py`: one image in, depth and entropy images out. `monodepth_model.py`: network and statistics. `utils/`: ResNet and a file writer. MIT licence; `monodepth_model.py` carries the header of Monodepth (UCL, non-commercial).
- Training code: separate 3.6 MB archive on Google Drive, with evaluation code and file lists. We found no licence file in it, so none of its code is published here. The two test lists in `docker/experiment/` name the images of the public Eigen and NYU test splits.
- Weights: 604 MB on Google Drive, SHA-256 `6cfdca15...`. Both links still work without an account.

### Code and paper

- As in the paper (Appendix B): 100 depth bins from 0.5 to 80 m, even in log space (`monodepth_model.py:50`, `configs/model-1s100.config`). Softmax over the scores at test time (`:168`),
  expected depth in log space (`:33`), Shannon entropy (`:36`). Dropout only with `--dropout`.
- **Batch normalisation.** The pooling and decoder layers do not get `is_training` (`monodepth_model.py:70-75`), and the default is `True`. So they normalise with the statistics of the test image.
  With the stored statistics, the released model is slightly better on both datasets (see below). Is the present behaviour intended?
- **Label of the binary loss.** The paper has a Gaussian label (Eq. 4) that is above 0.5 within 25 % of the true depth. In the training archive this is a comment (`monodepth_model.py:343-348`); the active code (`:350-353`) has
  a narrower label, `exp(-15 |difference of log depth|)`, centred on the bin edge, while the depth is read at the bin centre. This would shift the depth by half a bin (2.6 %).
  The released weights show no such shift. Were they trained with the first version?
- **Gaussian loss.** Log depth is cut at 0 (`monodepth_model.py:415-416` of the archive), so depths below 1 m count as 1 m. This matters for NYU only.
- **NYU training images.** The mixed list has 26,683 NYU frames (the paper mentions 13k for its NYU model). They are numbered without scene names. Do all of them come from training scenes?
  We could not check this. For KITTI we could: no test image and no test drive is in the training lists.
- **README example.** The KITTI image is described as "test set". It is in the authors' training lists (`eigen_train_files.txt`, line 18556) and not in the Eigen test split. The NYU image is a test image.
- `test.py` replaces undefined entropy (a bin probability of exactly 0) by 0. On NYU this affects 0.1 to 2 % of the pixels, all in the white image border, outside the scored area.
- `test.py` cuts the checkpoint path at the first dot, so `./weights/...` does not work. The README commands work as written.

## Steps

1. **README commands**, TensorFlow 1.8 on the CPU, code unmodified: both run (12 and 9 s). Our NYU depth image differs from the one in `figs/` by 0.24 grey levels of 255 on average. `figs/kitti-exp.png` also agrees
   (correlation 0.9997), but its scale is 1 m per grey level, not the 100 m range of the command.
2. **GPU.** TensorFlow 1.x has no build for this card. A copy with changed imports runs on TensorFlow 2.13. Mean difference of the depth to TensorFlow 1.8 on the CPU: 4e-6 (relative).
   This needs TensorFloat-32 switched off; with it, the difference was 4e-4.
3. **Data.** NYU-v2 labelled set, 654 test images. KITTI raw, 697 images of the Eigen split with their laser scans, read as single files from the public zip archives.
4. **Protocol.** Written again after the authors' evaluation code: Eigen crop and 0.5 to 10 m for NYU, Garg crop and 1 to 80 m for KITTI. On random predictions it gives the same numbers as their code (5 digits).
5. **Definition of the AUC.** The figures of the paper are vector graphics. The mean of the 20 points of each curve in Fig. 7 and 8 gives exactly the ARE column of Table I, so we use this definition.
6. **Criterion**, written before any depth error was computed. Only the README examples had run.
7. **Scoring** of the released model on KITTI.
8. **Addendum 1**, the only one: rules for the training comparison. Known at that time: the KITTI scores of the released model and the speed of a 400-step pilot. Not known: any NYU score, and any test score of a trained model.
9. **Scoring** on NYU, then **training**: 6 of 6 runs finished, no run was repeated. Nothing was changed after the scores.
10. **Demo.** The first complete run ended with FAIL. Its rule asked for less than 3 % difference to `figs/kitti-exp.png`, but this picture has steps of 1 m, and rounding alone gives 6 %. The rule is now a mean difference below one grey level.

## Result

### Accuracy of the released model (Table IV)

| Test set | Output | Aggregation | ARE (%) | RMSE (m) | delta1 (%) |
|---|---|---|---|---|---|
| KITTI | paper, "most likely class" | | 9.9 | 3.969 | 89.1 |
| | most likely depth | image mean | 10.29 | 4.216 | 89.52 |
| | expected depth | image mean | 9.91 | 3.965 | 89.15 |
| | expected depth | all pixels | 9.80 | 4.155 | 89.27 |
| NYU | paper, "most likely class" | | 15.3 | 0.541 | 80.3 |
| | most likely depth | image mean | 15.68 | 0.561 | 79.97 |
| | expected depth | image mean | 15.29 | 0.541 | 80.45 |
| | expected depth | all pixels | 15.29 | 0.629 | 80.45 |

- Our rule was 5 % for ARE and RMSE and 1 point for delta1, with the most likely depth. NYU: **reproduced**. KITTI: **partly**, because the RMSE is 6.2 % higher (image mean; 11 % with all pixels).
- The numbers of Table IV agree with our *expected* depth on both datasets. Could the table show the expected depth, although the caption says "most likely class"?
  Our rule followed the caption, so the KITTI verdict stays "partly".
- NYU ground truth: filled depth maps. With the raw sensor depth, the expected depth gives 14.60 %, 0.494 m, 82.07 %.
- With the input size of `test.py` (384x1248), KITTI gives 10.27 %, 4.017 m, 88.62 %.

### Uncertainty of the released model (Table I, Fig. 7)

Expected depth, all pixels, sorted by entropy. AUC is the mean error over the 5, 10, ..., 100 % most certain pixels. Lower is better. The paper has no AUC for the mixed model, so its "Binary" models (one per dataset) are the reference.

| Order of the pixels | KITTI ARE | RMSE | 1-delta1 | NYU ARE | RMSE | 1-delta1 |
|---|---|---|---|---|---|---|
| paper, Binary, entropy | 4.17 | 1.33 | 1.79 | 10.28 | 0.42 | 9.26 |
| **entropy** | 4.39 | 1.41 | 2.20 | 11.48 | 0.46 | 10.82 |
| 1 - highest probability | 4.47 | 1.37 | 2.25 | 11.67 | 0.47 | 11.23 |
| predicted depth | 7.94 | 1.93 | 8.09 | 16.64 | 0.47 | 24.33 |
| random | 9.81 | 4.16 | 10.73 | 15.29 | 0.63 | 19.55 |
| oracle (true error) | 2.82 | 0.65 | 0.88 | 5.63 | 0.18 | 2.54 |

| Share of the possible gain, (random - entropy) / (random - oracle), ARE | KITTI | NYU |
|---|---|---|
| paper, from the curves of Fig. 7 | 0.74 | 0.42 |
| released model | 0.78 | 0.40 |

- **Reproduced on both datasets** (rule: not more than 0.10 below the paper). The ARE curves rise at every step, as the paper says for its loss.
- The AUC values themselves are 5 to 23 % higher than in Table I. This was not part of the rule, because the models are different.
- ARE of the 20 / 50 / 80 / 100 % most certain pixels: KITTI 2.3 / 3.6 / 6.1 / 9.8 %, NYU 9.7 / 10.9 / 13.0 / 15.3 %.
- The entropy also works inside single images: mean AUC per image 4.68 (KITTI) and 12.53 (NYU), against 9.90 and 15.29 for random order.

### Batch normalisation of the decoder (secondary)

| Expected depth | KITTI ARE | RMSE, image mean | AUC of ARE | NYU ARE | RMSE, image mean | AUC of ARE |
|---|---|---|---|---|---|---|
| as released | 9.80 | 3.965 | 4.39 | 15.29 | 0.541 | 11.48 |
| stored statistics | 9.32 | 3.978 | 4.25 | 14.59 | 0.526 | 10.33 |

### Several hypotheses (Fig. 9, KITTI)

The best of the M depths with the highest scores is counted. Paper values are read from the figure (64 bins, KITTI model).

| M | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| ARE (%), paper | 9.2 | 7.5 | 6.4 | 5.0 | 3.1 |
| ARE (%), released model | 10.2 | 8.6 | 7.5 | 5.9 | 3.6 |
| ARE (%), the M bins nearest to the best one | 10.2 | 9.0 | 7.2 | 5.5 | 3.6 |
| RMSE (m), paper | 4.03 | 3.73 | 3.44 | 2.92 | 1.86 |
| RMSE (m), released model | 4.41 | 4.17 | 3.95 | 3.52 | 2.53 |

The trend is **reproduced**. The third line is our own control: simply taking the neighbours of the best bin gives about the same gain. So in this test most of the gain comes from covering a wider range around the best depth.
It does not say much about separate modes.

### Binary against Softmax and Gaussian (Table I, short training)

Network and losses from the authors' training archive, 64 bins from 1 to 80 m. 3000 random frames of the Eigen training split (paper: 22,600), 256x768 (paper 384x1152), 2800 steps with batch 8 (7.5 epochs, paper 60), Adam 1e-4,
divided by 10 after 75 % of the steps, mixed precision, ImageNet start, last checkpoint. Data, order of the images and schedule are the same for each loss. For Binary we used the label formula of the paper (see "Code and paper").
Scored on the 697 test images, expected depth, all pixels. Two seeds each:

| Loss | AUC of ARE | AUC of RMSE | AUC of 1-delta1 | ARE, all pixels (%) | ARE, 5 % most certain (%) |
|---|---|---|---|---|---|
| Binary | 6.33 / 6.47 | 1.76 / 1.76 | 4.84 / 5.15 | 13.2 / 13.3 | 2.6 / 2.5 |
| Softmax | 6.82 / 7.02 | 2.59 / 2.62 | 5.24 / 5.36 | 13.2 / 13.8 | 4.7 / 5.0 |
| Gaussian | 12.66 / 11.12 | 2.32 / 2.56 | 9.48 / 9.23 | 18.4 / 19.8 | 12.1 / 7.8 |
| paper: Binary, Softmax, Gaussian | 4.17, 5.19, 4.38 | 1.33, 2.88, 1.42 | 1.79, 2.93, 2.63 | 8.8, 8.9, 10.2 | 1.9, 6.7, 1.4 |

(The last two columns of the paper are read from the curves of Fig. 7 and 8.)

| Check, AUC of ARE | Difference, mean of seeds | 95 % interval (28 test drives resampled) | Verdict |
|---|---|---|---|
| D1, Binary - Softmax | -0.52 (-0.48, -0.55) | [-0.68, -0.35] | **reproduced** |
| D2, Binary - Gaussian | -5.49 (-6.33, -4.65) | [-6.06, -4.94] | **reproduced, by our rule** |

- **Softmax.** Plain accuracy is about the same as with Binary, but the ranking is worse. The error first falls and then rises along the curve, as in Fig. 7. For Binary it rises at every step. This agrees well with the paper.
- **Gaussian: do not read the size of the gap as evidence about the final models.** The paper has 4.17 against 4.38, a gap of 5 %. Ours is almost a factor of two.
  Our Gaussian networks predict depth much worse than the others (ARE 18 to 20 % against 13 %), so a large part of the gap may be plain accuracy, not uncertainty.
- The Gaussian training logs suggest that these networks were not finished. The loss moved up and down in the first phase: from step 1500 to 2100 it only went from -1.60 to -1.68 (seed 0) and from -1.53 to -1.67 (seed 1).
  When the learning rate was lowered it dropped at once, to -1.92 and -1.94 within 200 steps, and it was still falling in the last 400 steps (to -2.03 and -2.01).
  The Binary and Softmax losses changed smoothly and were nearly flat at the end. The two Gaussian seeds also differ more (12.66 and 11.12). So the short schedule may simply not suit this loss. We did not test a longer one.
- The intervals cover the choice of test drives, but not the randomness of training. There are only two seeds.

### Demo

```
[demo] README example KITTI depth 1.0 to 73.5 m, mean difference to figs/kitti-exp.png: 0.23 grey levels
[demo] README example NYU   depth 1.0 to 10.0 m, mean difference to figs/nyu-exp.png: 0.37 grey levels
[demo] 9 KITTI test images: relative error 10.3 %, RMSE 4.09 m, delta1 88.7 %
[demo] relative error of the 20 / 50 / 80 / 100 % most certain pixels: 2.4 / 3.7 / 6.7 / 10.3 %
[demo] area under the curve: entropy 4.63, random 10.37, oracle 3.13 (gain 0.79 of 1)
[demo] RESULT: PASS
```

78 s on 3 CPU cores, exit code 0, same numbers in repeated runs. It passes if both README examples are within one grey level of the shipped pictures on average, the relative error is below 15 %, and the gain is above 0.5.
The demo runs on the CPU only: TensorFlow 1.8 has no build for recent GPUs.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/gengshan-y__monodepth-uncertainty.git
cd gengshan-y__monodepth-uncertainty
docker build -f docker/Dockerfile -t osrr/gengshan-y__monodepth-uncertainty:demo .
docker run --rm --cpus 3 --memory 8g osrr/gengshan-y__monodepth-uncertainty:demo
```

Full evaluation (NVIDIA GPU). `<data>` is an empty folder; put `nyu_depth_v2_labeled.mat` from the NYU-v2 website in it.

```
docker build -f docker/experiment/Dockerfile.gpu -t monodepth-uncertainty:gpu .
F="docker run --rm --gpus all --memory 20g -u $(id -u) -e HOME=/tmp -v <data>:/data -w /opt/experiment monodepth-uncertainty:gpu python3"
$F fetch_kitti.py /data/kitti eigen_test.txt
$F infer.py --dataset kitti --data /data/kitti --list eigen_test.txt --out /data/out/kitti
$F score.py /data/out/kitti /data/out/kitti.json
$F infer.py --dataset nyu --data /data/nyu_depth_v2_labeled.mat --list nyu_test.txt --out /data/out/nyu --no-hypotheses
$F score.py /data/out/nyu /data/out/nyu.json
```

Training comparison. Unpack the authors' training archive (link in the README) in `<data>`, and `resnet_v1_50_2016_08_28.tar.gz` from the TensorFlow model server in `<data>/imagenet`.
Repeat the training for `binary`, `softmax` and `Gaussian` with seeds 0 and 1.

```
$F train_list.py /data/iros19mono_uncertainty/utils/filenames/eigen_train_files.txt /data/train.txt
$F fetch_kitti.py /data/kitti /data/train.txt
$F prepare_kitti.py /data/kitti /data/train.txt /data/train.npz
$F prepare_kitti.py /data/kitti eigen_test.txt /data/test.npz
$F train_loss.py --code /data/iros19mono_uncertainty --imagenet /data/imagenet/resnet_v1_50.ckpt --train /data/train.npz \
  --test /data/test.npz --raw /data/kitti --loss binary --seed 0 --steps 2800 --out /data/runs/binary_s0
$F compare_losses.py /data/runs eigen_test.txt /data/compare.json
```

The demo commands were run as written, with a local copy instead of the clone. The evaluation and training commands were run in a shortened form (7 KITTI and 3 NYU test images, 10 training images, 8 steps).

## Limitations / notes

- The released model is the mixed one. The models of Tables I and II are not released, so their numbers serve only as a reference for the uncertainty.
- We used PNG images; the authors' lists name JPG files.
- Not tested: Monte Carlo dropout, the MHL baseline, the ordinal regression baseline, and the map building of Section V. The loss comparison was done on KITTI only.
  NYU's labelled set has only 795 training images, against 13k in the paper, so a comparison there would answer another question.
- The checkpoints of our six trainings were not kept, only their predictions.
- GPU time: the six trainings with their tests took 2.3 hours (20 to 26 minutes each), of which 1.3 hours were pauses to cool the laptop. With the evaluation and pilots, about 2.8 hours in total (estimate from logs).
  The whole replication took about 4.3 hours. GPU: RTX 3080 Laptop, 16 GB.
- The training archive has no licence file. Its code is downloaded by the user and not included here.

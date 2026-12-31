# Demo of "Inferring Distributions Over Depth from a Single Image" (IROS 2019).
# TensorFlow 1.8 on the CPU, as asked by the README. No GPU is needed.
#
#   docker build -f docker/Dockerfile -t monodepth-uncertainty:demo .
#   docker run --rm --cpus 3 --memory 8g monodepth-uncertainty:demo
#
# The build downloads the authors' weights (604 MB) from the link in the README
# and 9 images of the KITTI test split from the official server.
FROM python:3.6.15-slim-bullseye AS weights
RUN python - <<'EOF'
import hashlib
import urllib.request
import zipfile
URL = ("https://drive.usercontent.google.com/download"
       "?id=1wSlShyZevyOxRxYBYkwkqaW82IlaVSoz&export=download&confirm=t")
SHA = "6cfdca158defd33e27733cbd318d93d999867ede7e5a2d3c76980279e20c4e3c"
digest = hashlib.sha256()
with urllib.request.urlopen(URL, timeout=120) as src, open("/w.zip", "wb") as dst:
    for block in iter(lambda: src.read(1 << 20), b""):
        digest.update(block)
        dst.write(block)
if digest.hexdigest() != SHA:
    raise SystemExit("checksum of the weights does not match: " + digest.hexdigest())
with zipfile.ZipFile("/w.zip") as archive:
    archive.extractall("/weights")
EOF
# 9 images of the KITTI test split and their laser scans, about 30 MB, from the official server.
# KITTI is published under CC BY-NC-SA 3.0, https://www.cvlibs.net/datasets/kitti/
COPY docker/experiment/fetch_kitti.py docker/demo_frames.txt /fetch/
RUN python /fetch/fetch_kitti.py /kitti /fetch/demo_frames.txt

FROM python:3.6.15-slim-bullseye
RUN pip install --no-cache-dir tensorflow==1.8.0 numpy==1.14.6 \
        opencv-python-headless==4.5.5.64 configparser==5.0.2 scipy==1.5.4 h5py==2.10.0
COPY --from=weights /weights /opt/mono
COPY --from=weights /kitti /opt/kitti
COPY . /opt/mono
WORKDIR /opt/mono
RUN useradd -m demo
USER demo
ENV TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
CMD ["python", "docker/demo.py"]

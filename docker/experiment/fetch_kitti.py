#!/usr/bin/env python3
"""Fetch only the needed files of the public KITTI raw recordings.

The zip archives are read through HTTP byte ranges, so a sequence costs about
0.8 MB per frame instead of a multi-gigabyte archive. One connection, standard
library only, existing files are skipped.

  fetch_kitti.py <raw folder> <list of images>

Gets the images and their laser scans; the folder keeps the layout of the raw data set.
KITTI is published under CC BY-NC-SA 3.0; see https://www.cvlibs.net/datasets/kitti/
"""
import io
import os
import sys
import time
import urllib.request
import zipfile

BASE = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/'


class RangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP ranges with one read-ahead block."""

    def __init__(self, url, block):
        super().__init__()
        self.url, self.block = url, block
        self.pos, self.start, self.buf, self.fetched = 0, 0, b'', 0
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as r:
            self.size = int(r.headers['Content-Length'])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        off = self.pos - self.start
        if off < 0 or off + n > len(self.buf):
            self._fill(self.pos, max(n, self.block))
            off = 0
        self.pos += n
        return self.buf[off:off + n]

    def _fill(self, start, length):
        end = min(start + length, self.size) - 1
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={'Range': 'bytes=%d-%d' % (start, end)})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != end - start + 1:
                    raise OSError('short read')
                break
            except urllib.error.HTTPError:
                raise                     # the server refuses: do not insist
            except OSError as err:
                print('retry', attempt, err, flush=True)
                time.sleep(5 * (attempt + 1))
        else:
            raise OSError('download failed')
        self.start, self.buf = start, data
        self.fetched += len(data)


def fetch(url, wanted, root, block):
    """Extract the members in `wanted` (a set of names) of the archive below root."""
    missing = {m for m in wanted if not os.path.exists(os.path.join(root, m))}
    if not missing:
        return
    remote = RangeFile(url, 1 << 20)
    with zipfile.ZipFile(remote) as archive:
        members = [i for i in archive.infolist() if i.filename in missing]
        absent = missing - {i.filename for i in members}
        if absent:
            raise SystemExit('%s: %d files are not in the archive, e.g. %s' % (url, len(absent), min(absent)))
        for info in sorted(members, key=lambda i: i.header_offset):
            remote.block = max(block, info.compress_size + 4096)
            target = os.path.join(root, info.filename)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target + '.part', 'wb') as f:
                f.write(archive.read(info))      # checks the CRC
            os.rename(target + '.part', target)
    print('%s: %d files, %.0f MB transferred' % (url.split('/')[-1], len(members), remote.fetched / 1e6), flush=True)


def fetch_calib(date, raw):
    names = {'%s/%s' % (date, n) for n in ('calib_cam_to_cam.txt', 'calib_velo_to_cam.txt')}
    fetch(BASE + date + '_calib.zip', names, raw, 1 << 20)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    raw = sys.argv[1]
    with open(sys.argv[2]) as f:
        images = f.read().split()
    drives = {}
    for name in images:
        drives.setdefault(name.split('/')[1], set()).update(
            {name, name.replace('image_02', 'velodyne_points').replace('.png', '.bin')})
    for drive in sorted(drives):
        fetch_calib(drive[:10], raw)
        fetch(BASE + '%s/%s.zip' % (drive[:-5], drive), drives[drive], raw, 1 << 12)


if __name__ == '__main__':
    main()

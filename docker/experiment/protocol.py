"""Ground truth, errors and uncertainty curves, as in the authors' evaluation code.

The authors' evaluation is in a separate archive without a licence file, so the
protocol is written again here and was checked against theirs.
"""
import numpy as np

LIMITS = {'kitti': (1.0, 80.0), 'nyu': (0.5, 10.0)}


def read_calib(path):
    values = {}
    with open(path) as f:
        for line in f:
            key, _, text = line.partition(':')
            try:
                values[key] = np.array([float(v) for v in text.split()])
            except ValueError:
                pass                                # the date line
    return values


def lidar_depth(date_dir, scan_file, shape):
    """Sparse depth map of the left colour camera from one Velodyne scan."""
    cam = read_calib(date_dir + '/calib_cam_to_cam.txt')
    velo = read_calib(date_dir + '/calib_velo_to_cam.txt')
    to_cam = np.eye(4)
    to_cam[:3, :3], to_cam[:3, 3] = velo['R'].reshape(3, 3), velo['T']
    rect = np.eye(4)
    rect[:3, :3] = cam['R_rect_00'].reshape(3, 3)
    project = cam['P_rect_02'].reshape(3, 4).dot(rect).dot(to_cam)
    points = np.fromfile(scan_file, dtype=np.float32).reshape(-1, 4)
    points[:, 3] = 1.0
    points = points[points[:, 0] >= 0]
    image = project.dot(points.T).T
    u = np.round(image[:, 0] / image[:, 2]) - 1
    v = np.round(image[:, 1] / image[:, 2]) - 1
    ok = (u >= 0) & (v >= 0) & (u < shape[1]) & (v < shape[0])
    u, v, d = u[ok].astype(int), v[ok].astype(int), points[ok, 0].astype(float)
    depth = np.zeros(shape)
    depth[v, u] = d
    # Several points on one pixel: the nearest counts. The index formula is the one
    # commonly used for this benchmark (factor n - 1), kept for equal numbers.
    index = v * (shape[1] - 1) + u - 1
    order = np.argsort(index, kind='mergesort')
    _, first, count = np.unique(index[order], return_index=True, return_counts=True)
    for start, n in zip(first[count > 1], count[count > 1]):
        same = order[start:start + n]
        depth[v[same[0]], u[same[0]]] = d[same].min()
    return depth.astype(np.float32)


def valid_mask(dataset, gt):
    low, high = LIMITS[dataset]
    mask = (gt > low) & (gt < high)
    h, w = gt.shape
    if dataset == 'kitti':
        rows = slice(int(0.40810811 * h), int(0.99189189 * h))
        cols = slice(int(0.03594771 * w), int(0.96405229 * w))
    else:
        rows, cols = slice(44, 471), slice(40, 601)
    inside = np.zeros_like(mask)
    inside[rows, cols] = True
    return mask & inside


def errors(gt, pred):
    """Relative error (%), squared error, and 100 where the 1.25 threshold fails."""
    ratio = np.maximum(gt / pred, pred / gt)
    return {'are': np.abs(gt - pred) / gt * 100, 'rmse': (gt - pred) ** 2,
            'bad': np.where(ratio < 1.25, 0, 100).astype(np.float32)}


def summary(err, name):
    value = float(np.mean(err, dtype=np.float64))
    return value ** 0.5 if name == 'rmse' else value


def curve(uncertainty, err, name, order=None):
    """Error of the 5, 10, ..., 100 % least uncertain pixels (20 points)."""
    order = np.argsort(uncertainty) if order is None else order
    total = np.cumsum(err[order], dtype=np.float64)
    ends = np.linspace(0, len(err), 21, dtype=int)[1:]
    points = total[ends - 1] / ends
    return np.sqrt(points) if name == 'rmse' else points

"""
LiDAR odometry with a from-scratch point-to-point ICP (KD-tree + SVD).

Consecutive point clouds of a KITTI sequence are registered pairwise; the
relative motions are chained into a trajectory and compared with the ground
truth (given in the KITTI camera frame).
"""
import glob
import os

import numpy as np
from scipy.spatial import cKDTree

# Point clouds: x right, y forward, z up.  KITTI camera frame: x right, y down, z forward.
LIDAR_TO_CAM = np.array([[1, 0, 0, 0],
                         [0, 0, -1, 0],
                         [0, 1, 0, 0],
                         [0, 0, 0, 1]], dtype=float)


# --------------------------------------------------------------------------- #
# Point cloud utilities
# --------------------------------------------------------------------------- #
def load_obj_points(path):
    """Read the vertices ('v x y z' lines) of a .obj file."""
    pts = [line.split()[1:4] for line in open(path) if line.startswith("v ")]
    return np.asarray(pts, dtype=float)


def voxel_downsample(points, voxel):
    """Keep one point (the centroid) per occupied voxel."""
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    sums = np.zeros((counts.size, 3))
    np.add.at(sums, inverse, points)
    return sums / counts[:, None]


def transform(points, T):
    return points @ T[:3, :3].T + T[:3, 3]


# --------------------------------------------------------------------------- #
# ICP
# --------------------------------------------------------------------------- #
def best_fit_transform(src, dst):
    """Least-squares rigid transform mapping src onto dst (Kabsch / SVD)."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    H = (src - mu_s).T @ (dst - mu_d)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:          # reflection -> flip the last singular vector
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = mu_d - R @ mu_s
    return T


def estimate_normals(points, k=10, tree=None):
    """Unit normals from PCA of the k nearest neighbours (smallest-eigenvalue direction)."""
    tree = tree if tree is not None else cKDTree(points)
    _, idx = tree.query(points, k=k)
    nb = points[idx] - points[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vecs = np.linalg.eigh(cov)
    return vecs[:, :, 0]


def point_to_plane_step(src, dst, normals):
    """Linearised least-squares rigid update minimising sum(((R p + t - q) . n)^2)."""
    A = np.hstack([np.cross(src, normals), normals])          # (N, 6): [rotation | translation]
    b = np.einsum("ij,ij->i", dst - src, normals)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    rx, ry, rz, tx, ty, tz = x
    # Exact rotation from the small-angle vector (Rodrigues)
    theta = np.array([rx, ry, rz])
    angle = np.linalg.norm(theta)
    K = np.array([[0, -rz, ry], [rz, 0, -rx], [-ry, rx, 0]])
    if angle > 1e-12:
        R = np.eye(3) + np.sin(angle) / angle * K + (1 - np.cos(angle)) / angle ** 2 * K @ K
    else:
        R = np.eye(3) + K
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [tx, ty, tz]
    return T


def icp(source, target, init=np.eye(4), max_iterations=60, max_dist=1.0, tol=1e-6,
        target_tree=None, target_normals=None):
    """Point-to-point ICP.

    Point-to-point (SVD) by default; point-to-plane when `target_normals` is given.
    Returns the 4x4 transform that maps `source` onto `target` (the composition
    of every iteration's increment), and the final mean correspondence distance.
    """
    tree = target_tree if target_tree is not None else cKDTree(target)
    T = init.copy()
    prev_err = np.inf
    for _ in range(max_iterations):
        moved = transform(source, T)
        dist, idx = tree.query(moved, distance_upper_bound=max_dist)
        valid = np.isfinite(dist)              # reject correspondences farther than max_dist
        if valid.sum() < 10:
            break
        if target_normals is None:
            dT = best_fit_transform(moved[valid], target[idx[valid]])
        else:
            dT = point_to_plane_step(moved[valid], target[idx[valid]], target_normals[idx[valid]])
        T = dT @ T
        err = dist[valid].mean()
        if abs(prev_err - err) < tol:
            break
        prev_err = err
    return T, err


def coarse_to_fine_icp(source, target, init, schedule, method="point_to_point"):
    """Run ICP several times with a shrinking correspondence-rejection distance."""
    tree = cKDTree(target)
    normals = estimate_normals(target, tree=tree) if method == "point_to_plane" else None
    T = init
    for max_dist in schedule:
        T, err = icp(source, target, init=T, max_dist=max_dist, target_tree=tree,
                     target_normals=normals)
    return T, err


def run_odometry(clouds, voxel=0.3, schedule=(2.0, 1.0, 0.5), method="point_to_point"):
    """Chain pairwise ICP into a trajectory (poses of each scan in the frame of scan 0)."""
    down = [voxel_downsample(c, voxel) for c in clouds]
    poses = [np.eye(4)]
    motion = np.eye(4)                        # constant-velocity initial guess
    for k in range(1, len(down)):
        # Register scan k onto scan k-1: T maps points of frame k into frame k-1
        T, _ = coarse_to_fine_icp(down[k], down[k - 1], motion, schedule, method)
        poses.append(poses[-1] @ T)
        motion = T
    return np.array(poses)


def to_camera_frame(poses_lidar):
    C, Ci = LIDAR_TO_CAM, np.linalg.inv(LIDAR_TO_CAM)
    return np.array([C @ P @ Ci for P in poses_lidar])


def ate_rmse(est, gt):
    """Absolute trajectory error (translation RMSE, no alignment needed: same start pose)."""
    return float(np.sqrt(np.mean(np.sum((est[:, :3, 3] - gt[:, :3, 3]) ** 2, axis=1))))


def load_sequence(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "*", "*_points.obj")))
    return [load_obj_points(f) for f in files]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--gt", default="ground_truth.npy")
    ap.add_argument("--method", default="point_to_point", choices=["point_to_point", "point_to_plane"])
    args = ap.parse_args()

    clouds = load_sequence(args.data)
    gt = np.load(args.gt)
    est = to_camera_frame(run_odometry(clouds, method=args.method))
    np.save("trajectory_icp.npy", est)
    print(f"{len(clouds)} scans, ATE RMSE = {ate_rmse(est, gt):.3f} m, "
          f"GT path length = {np.sum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1)):.2f} m")

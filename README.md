# LiDAR Odometry with ICP from Scratch (KITTI)

Frame-to-frame LiDAR odometry on a 30-scan KITTI sequence. The Iterative Closest Point algorithm is written from scratch in NumPy/SciPy (KD-tree correspondences, SVD / Kabsch alignment, point-to-plane variant) and checked against the ground truth and against Open3D's ICP.

![Trajectory](docs/trajectory.png)

| Method | ATE RMSE | Final position error | Drift |
|---|---|---|---|
| **Point-to-point ICP (this repo, default)** | **0.92 m** | 1.14 m | 4.4 % |
| Point-to-plane ICP (this repo) | 1.06 m | 1.25 m | 4.9 % |
| Open3D point-to-point ICP (reference, same settings) | 0.86 m | 1.05 m | 4.1 % |
| First version (timed technical test, see below) | 15.6 m | 27.3 m | 106 % |

All figures are over a 25.65 m path. ATE is the RMSE of the position over all frames. Drift is the final error divided by the path length.

![Map](docs/map.png)

*The 30 scans merged with the estimated poses. Building walls, parked cars and the kerb lines stay sharp, a visual check that the registrations are consistent.*

## Pipeline

1. **Pre-processing**: each scan (~62k points) is voxel-downsampled to 0.3 m.
2. **Correspondences**: each source point is matched to its nearest neighbour in the previous scan through a KD-tree (`scipy.spatial.cKDTree`). Pairs farther apart than a rejection distance are discarded.
3. **Alignment**:
   - *point-to-point*: closed-form rigid transform from the SVD of the cross-covariance (Kabsch), with a reflection fix.
   - *point-to-plane*: normals are estimated by PCA over 10 neighbours, then a linearised 6-DoF least-squares step is solved and mapped back to SO(3) with Rodrigues' formula.
4. **Coarse-to-fine**: the rejection distance shrinks over three rounds (2.0 → 1.0 → 0.5 m). Each round accumulates the per-iteration increments until the mean residual stops changing.
5. **Odometry**: scan *k* is registered onto scan *k−1*, the relative transforms are chained (`P_k = P_{k−1} · T_k`), and the previous motion is the initial guess for the next pair (constant-velocity model).
6. **Evaluation**: the poses are converted from the LiDAR frame (x right, y forward, z up) to the KITTI camera frame of the ground truth (x right, y down, z forward) by conjugation: `C · P · C⁻¹`.

## Lessons from the first version

The first version was written in about a week for a technical test, and its trajectory did not follow the ground truth. Fixing it came down to four bugs that are typical of ICP implementations:

- **Only the last increment was returned.** ICP refines the pose iteratively, so the result must be the *composition* of every iteration's update.
- **The target cloud was overwritten by its matched subset** at each iteration (`target = target[idx]`). The cloud then shrinks and fills with duplicates.
- **The stopping threshold (0.3 m change in mean residual) was far too loose.** The loop exited after one or two iterations.
- **Frames and chaining.** Registering scan *k−1* onto scan *k* gives the *inverse* of the vehicle motion. The ground truth is also expressed in the camera frame, not in the LiDAR frame.

## Observations

- Every variant tried here, with or without ground points, at several crop radii and voxel sizes, finds that the vehicle moves about 0.68 m between the first scans and about 0.9 m later on. The ground truth gives a constant 0.86 m per frame. This early under-estimate causes most of the final error, and since all variants agree on it, it is most likely a property of the data (for example motion distortion inside a scan) rather than a solver issue.
- On this sequence point-to-plane is not better than point-to-point. A likely reason is that the long, straight street gives weak constraints along the direction of travel for both variants.

## Run

```bash
pip install numpy scipy matplotlib
python icp_odometry.py --data path/to/sequence --gt ground_truth.npy [--method point_to_plane]
```

The sequence folder holds one sub-folder per scan (`000000/000000_points.obj`, …) and `ground_truth.npy` holds 30 poses of shape 4×4. The data come from the [KITTI dataset](https://www.cvlibs.net/datasets/kitti/) (CC BY-NC-SA 3.0) and are not redistributed here.

"""Descriptor-based estimators for motion from the first frame to the second."""

import cv2
import numpy as np

from flow import fit


def _matches(a, b, detector, norm, ratio):
    keypoints_a, desc_a = detector.detectAndCompute(a, None)
    keypoints_b, desc_b = detector.detectAndCompute(b, None)
    if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
        empty = np.empty((0, 2), dtype=np.float64)
        return empty, empty

    matcher = cv2.BFMatcher(norm)
    forward = matcher.knnMatch(desc_a, desc_b, k=2)
    reverse = {match.queryIdx: match.trainIdx for match in matcher.match(desc_b, desc_a)}
    matches = [
        best
        for best, second in forward
        if best.distance < ratio * second.distance
        and reverse[best.trainIdx] == best.queryIdx
    ]
    source = np.array([keypoints_a[m.queryIdx].pt for m in matches], dtype=np.float64)
    destination = np.array([keypoints_b[m.trainIdx].pt for m in matches], dtype=np.float64)
    return source.reshape(-1, 2), destination.reshape(-1, 2)


def _orb_matches(a, b):
    detector = cv2.ORB_create(nfeatures=1800, edgeThreshold=19, fastThreshold=12)
    return _matches(a, b, detector, cv2.NORM_HAMMING, 0.80)


def _sift_matches(a, b):
    detector = cv2.SIFT_create(nfeatures=1500)
    return _matches(a, b, detector, cv2.NORM_L2, 0.78)


def orb(a, b):
    source, destination = _orb_matches(a, b)
    return fit(source, destination, a.shape)


def orb_affine(a, b):
    source, destination = _orb_matches(a, b)
    return fit(source, destination, a.shape, affine_only=True)


def sift(a, b):
    source, destination = _sift_matches(a, b)
    return fit(source, destination, a.shape)


def _rays(points, inverse_intrinsics):
    homogeneous = np.column_stack((points, np.ones(len(points))))
    rays = homogeneous @ inverse_intrinsics.T
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _solve_rotation(source, destination):
    covariance = np.swapaxes(destination, -1, -2) @ source
    left, _, right = np.linalg.svd(covariance)
    left[..., :, -1] *= np.linalg.det(left @ right)[..., None]
    return left @ right


def _reprojection_error(rotations, source, destination, intrinsics):
    projected = source @ np.swapaxes(intrinsics @ rotations, -1, -2)
    depth = projected[..., 2]
    xy = projected[..., :2] / np.where(depth > 1e-8, depth, 1)[..., None]
    return np.where(depth > 1e-8, np.linalg.norm(xy - destination, axis=-1), np.inf)


def rotation(a, b):
    source, destination = _sift_matches(a, b)
    if len(source) < 6:
        return None

    h, w = a.shape
    intrinsics = np.array([[w, 0, (w - 1) / 2], [0, w, (h - 1) / 2], [0, 0, 1]])
    inverse_intrinsics = np.linalg.inv(intrinsics)
    source_rays = _rays(source, inverse_intrinsics)
    destination_rays = _rays(destination, inverse_intrinsics)

    rng = np.random.default_rng(0)
    samples = np.array([rng.choice(len(source), 3, replace=False) for _ in range(256)])
    rotations = _solve_rotation(source_rays[samples], destination_rays[samples])
    errors = _reprojection_error(rotations, source_rays, destination, intrinsics)
    threshold = 2.5
    counts = np.count_nonzero(errors < threshold, axis=1)
    costs = np.minimum(errors, threshold).sum(axis=1)
    best = np.lexsort((costs, -counts))[0]
    inliers = errors[best] < threshold
    minimum_support = max(6, int(np.ceil(0.2 * len(source))))
    for _ in range(2):
        if np.count_nonzero(inliers) < minimum_support:
            return None
        model = _solve_rotation(source_rays[inliers], destination_rays[inliers])
        inliers = _reprojection_error(model, source_rays, destination, intrinsics) < threshold
    if np.count_nonzero(inliers) < minimum_support:
        return None

    transform = intrinsics @ model @ inverse_intrinsics
    return transform / transform[2, 2] if abs(transform[2, 2]) > 1e-8 else None

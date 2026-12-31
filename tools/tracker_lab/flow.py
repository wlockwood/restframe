"""Estimate frame-to-frame motion from DIS optical flow."""

import cv2
import numpy as np


def _valid(matrix, src, dst, mask, shape, tolerance):
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return False

    h, w = shape
    if abs(matrix[2, 2]) < 1e-8:
        return False
    matrix = matrix / matrix[2, 2]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
    denominators = corners @ matrix[2, :2] + 1
    if np.any(denominators < 0.5) or np.any(denominators > 2):
        return False

    warped = cv2.perspectiveTransform(corners[None], matrix)[0]
    edges = np.roll(warped, -1, axis=0) - warped
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    edge_scale = np.linalg.norm(edges, axis=1) / [w - 1, h - 1, w - 1, h - 1]
    if (np.any(turns < 0.2 * w * h) or np.any(edge_scale < 0.45)
            or np.any(edge_scale > 2) or np.any(np.abs(warped - corners) > [0.5 * w, 0.5 * h])):
        return False

    supported = mask.ravel().astype(bool)
    predicted = cv2.perspectiveTransform(src[None], matrix)[0]
    supported &= np.linalg.norm(predicted - dst, axis=1) <= tolerance
    inliers = src[supported]
    if len(inliers) < max(8, 0.45 * len(src)):
        return False

    # A tight cluster can fit a convincing model that extrapolates badly.
    hull = cv2.convexHull(inliers.astype(np.float32))
    cells = np.floor(inliers / [w, h] * [4, 3]).astype(int)
    return cv2.contourArea(hull) >= 0.12 * w * h and len(np.unique(cells, axis=0)) >= 5


def fit(src, dst, shape, affine_only=False):
    """Fit a validated source-to-destination transform, falling back to affine."""
    h, w = shape
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    finite = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    inside = ((src >= 0) & (src < [w, h]) & (dst >= 0) & (dst < [w, h])).all(axis=1)
    src, dst = src[finite & inside], dst[finite & inside]
    if len(src) < 8 or min(h, w) < 2:
        return None

    tolerance = max(1.5, 0.009 * min(h, w))
    if not affine_only:
        matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, tolerance)
        if _valid(matrix, src, dst, mask, shape, tolerance):
            return matrix.astype(np.float64) / matrix[2, 2]

    affine, mask = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=tolerance)
    if affine is not None:
        matrix = np.vstack([affine, [0., 0., 1.]])
        if _valid(matrix, src, dst, mask, shape, tolerance):
            return matrix
    return None


def dis(a, b, affine_only=False):
    """Estimate the transform mapping grayscale uint8 frame a to frame b."""
    h, w = a.shape
    if a.shape != b.shape or min(h, w) < 16:
        return None

    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = estimator.calc(a, b, None)
    backward = estimator.calc(b, a, None)
    step = max(4, min(h, w) // 32)
    y, x = np.mgrid[step:h - step:step, step:w - step:step]
    texture = cv2.cornerMinEigenVal(a, blockSize=5)[y, x]
    textured = texture >= max(1e-5, 0.02 * float(np.percentile(texture, 90)))
    src = np.column_stack([x[textured], y[textured]]).astype(np.float32)
    vectors = forward[y[textured], x[textured]]
    if len(src) < 8:
        return None

    dst = src + vectors
    inverse = cv2.remap(backward, dst[:, 0:1].copy(), dst[:, 1:2].copy(),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
    consistent = np.linalg.norm(vectors + inverse, axis=1) <= max(1.5, 0.007 * min(h, w))
    return fit(src[consistent], dst[consistent], a.shape, affine_only)

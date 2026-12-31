"""Fit frame-to-frame homographies to a shared frame-zero coordinate system."""

import heapq

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix


def _unit_scale(matrix):
    if abs(matrix[2, 2]) < 1e-10:
        return None
    return matrix / matrix[2, 2]


def _project(matrix, points):
    homogeneous = points @ np.swapaxes(matrix, -1, -2)
    divisor = homogeneous[..., 2]
    safe = np.abs(divisor) >= 1e-8
    divisor = np.where(safe, divisor, np.copysign(1e-8, divisor))
    return homogeneous[..., :2] / divisor[..., None], divisor, safe


def optimize(count, edges, shape):
    """Return transforms from frame zero, with None for unreachable frames.

    Each edge is (source, destination, homography) in pixel coordinates.
    Short links initialize the path. A robust fit then uses all available
    links together, measuring disagreement at nine points across each frame.
    """
    if count == 0:
        return []
    height, width = shape
    scale = max(height, width)
    normalize = np.array(
        [[1 / scale, 0, -(width - 1) / (2 * scale)],
         [0, 1 / scale, -(height - 1) / (2 * scale)],
         [0, 0, 1]]
    )
    pixels = np.linalg.inv(normalize)
    samples = np.array(
        [[x * width / scale, y * height / scale, 1]
         for y in (-0.4, 0, 0.4) for x in (-0.4, 0, 0.4)]
    )
    graph = [[] for _ in range(count)]
    links = []
    for source, destination, matrix in edges:
        if matrix is None or source == destination:
            continue
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            continue
        matrix = _unit_scale(normalize @ matrix @ pixels)
        if matrix is None or np.linalg.cond(matrix) > 1e8:
            continue
        mapped, divisor, _ = _project(matrix, samples)
        if np.min(divisor) < 0.05 or np.max(np.abs(mapped)) > 10:
            continue
        gap = abs(destination - source)
        graph[source].append((destination, np.linalg.inv(matrix), gap))
        graph[destination].append((source, matrix, gap))
        links.append((source, destination, mapped, gap))

    # Store inverse poses, mapping each frame into frame zero.
    poses = [None] * count
    poses[0] = np.eye(3)
    costs = [float("inf")] * count
    costs[0] = 0
    queue = [(0, 0)]
    while queue:
        cost, source = heapq.heappop(queue)
        if cost != costs[source]:
            continue
        for destination, matrix, gap in graph[source]:
            candidate = cost + gap ** 2
            if candidate >= costs[destination]:
                continue
            pose = _unit_scale(poses[source] @ matrix)
            if pose is None:
                continue
            poses[destination] = pose
            costs[destination] = candidate
            heapq.heappush(queue, (candidate, destination))

    active = [frame for frame in range(1, count) if poses[frame] is not None]
    if not active:
        return poses

    frames = [0] + active
    slots = {frame: index for index, frame in enumerate(frames)}
    links = [link for link in links if link[0] in slots and link[1] in slots]
    first = np.array([slots[source] for source, _, _, _ in links])
    second = np.array([slots[destination] for _, destination, _, _ in links])
    first_points = np.broadcast_to(samples, (len(links), *samples.shape))
    second_points = np.array(
        [np.column_stack((mapped, np.ones(len(samples)))) for _, _, mapped, _ in links]
    )
    weights = np.array([1 / np.sqrt(1 + gap / 10) for _, _, _, gap in links])
    weights = weights[:, None, None]
    initial = np.array([poses[frame].ravel()[:8] for frame in active]).ravel()

    def matrices(parameters):
        rows = np.column_stack((parameters.reshape(-1, 8), np.ones(len(active))))
        return np.concatenate((np.eye(3)[None], rows.reshape(-1, 3, 3)))

    def projections(parameters):
        current = matrices(parameters)
        return (
            _project(current[first], first_points),
            _project(current[second], second_points),
        )

    def residual(parameters):
        left, right = projections(parameters)
        return ((left[0] - right[0]) * weights).ravel()

    row_count = len(links) * len(samples) * 2
    rows = np.arange(row_count).reshape(len(links), len(samples), 2, 1)
    columns = np.arange(8)[None, None, None, :]
    sparse_indices = []
    for indices in (first, second):
        free = indices > 0
        row_indices = np.broadcast_to(rows[free], (free.sum(), len(samples), 2, 8))
        col_indices = np.broadcast_to(
            (indices[free, None, None, None] - 1) * 8 + columns,
            row_indices.shape,
        )
        sparse_indices.append((free, row_indices.ravel(), col_indices.ravel()))

    def jacobian(parameters):
        values = []
        for sign, points, result, (free, _, _) in zip(
            (1, -1), (first_points, second_points), projections(parameters), sparse_indices
        ):
            projected, divisor, safe = result
            linear = points[free] / divisor[free, :, None]
            derivative = np.zeros((*linear.shape[:2], 2, 8))
            derivative[:, :, 0, :3] = linear
            derivative[:, :, 1, 3:6] = linear
            derivative[:, :, :, 6:] = (
                -projected[free, :, :, None]
                * linear[:, :, None, :2]
                * safe[free, :, None, None]
            )
            values.append((sign * weights[free, :, :, None] * derivative).ravel())
        return coo_matrix(
            (np.concatenate(values),
             (np.concatenate([entry[1] for entry in sparse_indices]),
              np.concatenate([entry[2] for entry in sparse_indices]))),
            shape=(row_count, initial.size),
        ).tocsr()

    fit = least_squares(
        residual, initial, jac=jacobian, loss="soft_l1",
        f_scale=3 / scale, x_scale="jac", max_nfev=40,
    )
    fitted = matrices(fit.x)
    for slot, frame in enumerate(frames[1:], start=1):
        pose = fitted[slot]
        if np.linalg.cond(pose) > 1e8:
            pose = poses[frame]
        matrix = pixels @ np.linalg.inv(pose) @ normalize
        unit = _unit_scale(matrix)
        poses[frame] = matrix if unit is None else unit
    return poses


def _self_test():
    def translation(x):
        return np.array([[1., 0., x], [0., 1., 0.], [0., 0., 1.]])

    edges = [(0, 1, translation(3)), (1, 2, translation(3)),
             (0, 2, translation(6)), (2, 3, None)]
    path = optimize(4, edges, (480, 640))
    for frame in range(3):
        np.testing.assert_allclose(path[frame], translation(3 * frame), atol=1e-9)
    assert path[3] is None
    path = optimize(3, [(1, 0, translation(-3)), (1, 2, translation(3))], (480, 640))
    np.testing.assert_allclose(path[2], translation(6), atol=1e-9)


if __name__ == "__main__":
    _self_test()

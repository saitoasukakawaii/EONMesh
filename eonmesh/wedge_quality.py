"""Geometry and outward local faces for linear Wedge6 cells."""
import numpy as np

_TRI = np.array([[0, 2, 1], [3, 4, 5]])
_QUAD = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]])


def _wedge_status(points, wedges):
    """解析求出整个参考棱柱上的最小雅可比行列式与积分体积。"""
    low, high = points[wedges[:, :3]], points[wedges[:, 3:]]
    lift = high - low
    e, f = low[:, 1] - low[:, 0], low[:, 2] - low[:, 0]
    de, df = lift[:, 1] - lift[:, 0], lift[:, 2] - lift[:, 0]

    def dot(v):
        return np.einsum("ij,ikj->ik", v, lift)

    # 行列式对三角形内的重心坐标呈线性，对挤出坐标 t 呈二次多项式。
    # 在三个角点分别检查两个端点和区间内的抛物线极小点。
    a, b, c = dot(np.cross(de, df)), dot(np.cross(de, f) + np.cross(e, df)), dot(np.cross(e, f))
    inside = (a > 0) & (b < 0) & (-b < 2 * a)
    t = np.divide(-b, 2 * a, out=np.zeros_like(a), where=inside)
    minimum = np.minimum(np.minimum(c, a + b + c), c + t * (b + t * a)).min(axis=1)
    volumes = (a / 3 + b / 2 + c).sum(axis=1) / 6
    span = np.ptp(points[wedges], axis=1).max(axis=1)
    limit = 32 * np.finfo(float).eps * span**3
    bad = (minimum <= limit) | (volumes <= 0) | ~np.isfinite(minimum) | ~np.isfinite(volumes)
    return minimum, volumes, bad


def _wedge_metrics(points, wedges):
    minimum, volumes, bad = _wedge_status(points, wedges)
    if bad.any():
        raise ValueError(f"Wedge6 单元 {bad.argmax()} 的雅可比非正、退化或非有限")
    return minimum, volumes

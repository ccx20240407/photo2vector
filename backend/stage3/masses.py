"""概括乱处（S-16，照草稿画时用，纯算法）：石头、树叶、盔甲、皱布、机器堆，照片上全是碎块，照着描就是一片迷彩，谁也说不出是什么。
画插画的人会先眯起眼看：这样东西一共就两三种颜色，各占哪一大块。

1. 眯眼（_kinds）：一样东西的颜色并成至多三种。只差明暗的容易并，色味不同的不容易；暗处的深浅差压小，黑衣服的反光不算另一种颜色。
2. 乱不乱（_order）：把分好的颜色抹一抹再看，真的形状抹完，分界还是那么长；纹理一抹就没了大半。留下不到四成半的才算乱。
   插画、3D、简洁的照片本来就干净，这里一点不动它们。
3. 抹成大块（_blurred）：每种颜色的范围抹匀，谁占得多归谁；零碎的归旁边。
4. 扎眼的留着（_loud）：红十字、披风、灯，颜色和它所在的大块差得远，照原来的画。"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

_LARGE = 0.012  # 占画面不到这么多的东西不概括：本来就没几块
_CELL, _MOST_CELLS = 0.035, 60  # 数颜色的格子；最多从多少种颜色并起
_MOST, _APART = 3, 0.10  # 至多几种；差到这么多就是两种
_LIGHT, _TINT, _TOE = 0.72, 1.9, 0.30  # 比颜色时明度、色味的分量；暗处压小
_RARE = (0.35, 0.10)  # 占得少的颜色容易并：占到后者以上不打折，再少最多打到前者
_SQUINT, _MESSY = 0.004, (0.30, 0.15)  # 量乱不乱时抹多宽（长边的倍数）；分界留下不到「前者 + 后者 × 力度」的算乱
_SPREAD, _WIDE = 0.007, 0.08  # 抹成大块时抹多宽：长边的倍数，也不超过这样东西边长的后者
_CRUMB = (0.0020, 0.03)  # 不到画面、不到这样东西的这么多：零碎
_HUED, _LAMP, _BRIGHT = 0.055, 0.28, 0.75  # 扎眼：色味差过第一个；或者亮出第二个，又亮过第三个（灯）
_SPOT, _SHARE = 0.0006, 0.25  # 扎眼的块占画面至少这么多，占这样东西最多这么多


def _toned(color: np.ndarray) -> np.ndarray:
    out = np.array(color, np.float64)
    out[..., 0] = np.cbrt(np.maximum(out[..., 0], 0.0) ** 3 + _TOE**3)
    return out * [_LIGHT, _TINT, _TINT]


def _kinds(color: np.ndarray) -> np.ndarray:
    """每个像素是哪一种颜色（从 0 起）。先数格子，再把最像的两种并成一种，直到都分得开、又不超过 _MOST 种。"""
    _cells, index, count = np.unique(np.floor(color / _CELL).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    index, weight = index.ravel(), count.astype(np.float64)
    seen = _toned(np.stack([np.bincount(index, color[:, k]) for k in range(3)], axis=1) / weight[:, None])
    owner = np.arange(len(weight))
    if len(weight) > _MOST_CELLS:  # 零星的颜色先归给最近的大色
        major = np.argsort(-weight, kind="stable")[:_MOST_CELLS]
        owner = major[np.linalg.norm(seen[:, None] - seen[major][None], axis=2).argmin(axis=1)]
        total = np.bincount(owner, weight, len(weight))
        seen = np.stack([np.bincount(owner, weight * seen[:, k], len(weight)) for k in range(3)], axis=1) / np.maximum(total, 1e-9)[:, None]
        weight = total
    alive = np.unique(owner).tolist()
    while len(alive) > 1:
        at, size = seen[alive], weight[alive]
        rare = np.minimum(size[:, None], size[None]) / size.sum() / _RARE[1]
        far = np.linalg.norm(at[:, None] - at[None], axis=2) * np.clip(_RARE[0] + rare, _RARE[0], 1.0) + np.where(np.eye(len(alive)) > 0, np.inf, 0.0)
        i, j = np.unravel_index(int(far.argmin()), far.shape)
        if far[i, j] > _APART and len(alive) <= _MOST:
            break
        keep, gone = alive[i], alive[j]
        seen[keep] = (seen[keep] * weight[keep] + seen[gone] * weight[gone]) / (weight[keep] + weight[gone])
        weight[keep] += weight[gone]
        owner[owner == gone] = keep
        alive.remove(gone)
    return np.searchsorted(np.array(alive), owner)[index]


def _blurred(kinds: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """每种颜色的范围抹匀，每个像素归占得最多的那种。"""
    whole = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma) + 1e-4
    return np.stack([cv2.GaussianBlur(((kinds == k) & mask).astype(np.float32), (0, 0), sigma) / whole for k in range(int(kinds.max()) + 1)]).argmax(axis=0)


def _border(kinds: np.ndarray, mask: np.ndarray) -> int:
    """里面的分界一共多长（像素）。"""
    return sum(int(np.count_nonzero((kinds[at] != kinds[to]) & mask[at] & mask[to])) for at, to in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])))


def _order(kinds: np.ndarray, mask: np.ndarray, long_side: int) -> float:
    """抹一抹之后分界还剩几成：越少越乱。"""
    before = _border(kinds, mask)
    return 1.0 if before == 0 else _border(_blurred(kinds, mask, max(_SQUINT * long_side, 0.6)), mask) / before


def masses(mask: np.ndarray, lab: np.ndarray, long_side: int, amount: float) -> tuple[np.ndarray, np.ndarray] | None:
    """一样东西画成几大块：(从 1 起编号，外面是 0；每一块是第几种颜色，第 0 个不用)。不乱的、太小的、只有一种颜色的返回 None。
    mask：这样东西在哪；lab：去纹理的工作图；amount：力度，越大越容易算作乱。"""
    from skimage.measure import label as label_parts

    area, canvas = int(np.count_nonzero(mask)), 0.75 * long_side * long_side
    if amount <= 0 or area < _LARGE * canvas:
        return None
    look = cv2.bilateralFilter(np.ascontiguousarray(lab, np.float32), 9, 0.05, 4)
    kinds = np.zeros(mask.shape, np.int64)
    kinds[mask] = _kinds(look[mask].astype(np.float64))
    if kinds.max() == 0 or _order(kinds, mask, long_side) > _MESSY[0] + _MESSY[1] * amount:
        return None
    kinds = _blurred(kinds, mask, max(0.6, min(_SPREAD * long_side, _WIDE * float(np.sqrt(area)))))
    parts = label_parts(np.where(mask, kinds, -1), connectivity=1, background=-1)
    crumbs = np.bincount(parts.ravel()) < max(_CRUMB[0] * canvas, _CRUMB[1] * area)
    crumbs[0] = False
    if crumbs.any() and not crumbs[1:].all():
        solid = mask & ~crumbs[parts]
        at = distance_transform_edt(~solid, return_distances=False, return_indices=True)
        kinds = kinds[tuple(at)]
        parts = label_parts(np.where(mask, kinds, -1), connectivity=1, background=-1)
    first = np.zeros(int(parts.max()) + 1, np.int64)
    first[parts[mask]] = kinds[mask] + 1
    return parts.astype(np.int32), first


def with_loud(parts: np.ndarray, kinds: np.ndarray, plain: np.ndarray, mask: np.ndarray, lab: np.ndarray, long_side: int) -> tuple[np.ndarray, np.ndarray]:
    """大块上面，扎眼的照原来的画。plain：照常分出来的块（从 1 起编号）。返回值同 masses；扎眼的每块自成一种。"""
    area, canvas = int(np.count_nonzero(mask)), 0.75 * long_side * long_side
    under = np.zeros((int(parts.max()) + 1, 3))
    for k in range(1, len(under)):
        under[k] = np.median(lab[parts == k], axis=0)
    out, names = parts.copy(), kinds.tolist()
    for k in range(1, int(plain.max()) + 1):
        where = plain == k
        size = int(np.count_nonzero(where))
        if not _SPOT * canvas <= size <= _SHARE * area:
            continue
        own = np.median(lab[where], axis=0)
        beneath = under[np.bincount(parts[where]).argmax()]
        if np.hypot(*(own - beneath)[1:]) > _HUED or own[0] - beneath[0] > _LAMP and own[0] > _BRIGHT:
            out[where] = len(names)
            names.append(len(names) + _MOST)  # 不和大块、不和别的扎眼的同一种
    left, out = np.unique(out, return_inverse=True)  # 整个被盖掉的不留空号；外面一定还是 0
    out = out.reshape(mask.shape)
    if left[0] != 0:
        out, left = out + 1, np.concatenate([[0], left])
    return out.astype(np.int32), np.array(names, np.int64)[left]

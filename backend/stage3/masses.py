"""概括乱处（S-16，照草稿画时用，纯算法）：石头、树叶、盔甲、皱布、机器堆，照片上全是碎块，照着描就是一片迷彩，谁也说不出是什么。
画插画的人会先眯起眼看：这样东西一共就两三种颜色，各占哪一大块。

1. 乱不乱，三条都占才算（_one）：
   照常分出来的块很挤（_CROWDED）——本来就只有几块的，一点不动；
   颜色抹一抹，分界就没了大半（_order）——真的形状抹完，分界还是那么长，纹理一抹就散；
   不是花纹（_regular）——格子、条纹隔一段就重复，那是图案，不是乱。
   隔开的几处各看各的：背景里剩下的一块格子布，和天空不是一样东西。
2. 眯眼（_kinds）：颜色并成至多三种。只差明暗的容易并，色味不同的不容易；暗处的深浅差压小，黑衣服的反光不算另一种颜色。
3. 抹成大块（_blurred）：每种颜色的范围抹匀，谁占得多归谁；零碎的归旁边。大块的颜色只看占多数的那种，不取平均：
   黑石头缝里的雪平均进来，黑就成了脏灰。
4. 扎眼的留着（_loud）：红十字、披风、灯，颜色和它所在的大块差得远，照原来的画；圆整的一块（车轮、表盘）深浅差得明显也留着，
   没了轮子就看不出是车。"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

_LARGE = 0.012  # 占画面不到这么多的一处不概括：本来就没几块
_CROWDED = 1.0  # 照常分出来的块，里面的分界总长过同样面积的圆的周长这么多倍（除以力度），才算挤
_CELL, _MOST_CELLS = 0.035, 60  # 数颜色的格子；最多从多少种颜色并起
_MOST, _APART = 3, 0.10  # 至多几种；差到这么多就是两种
_LIGHT, _TINT, _TOE = 0.72, 1.9, 0.30  # 比颜色时明度、色味的分量；暗处压小
_RARE = (0.35, 0.10)  # 占得少的颜色容易并：占到后者以上不打折，再少最多打到前者
_SQUINT, _MESSY = 0.004, (0.30, 0.15)  # 量乱不乱时抹多宽（长边的倍数）；分界留下不到「前者 + 后者 × 力度」的算乱
_REPEAT, _LOBE, _OVERLAP = 0.42, 0.12, 0.35  # 花纹：挪开一段之后和自己还像到第一个；像过第二个、又连着原点的一片不算挪开；重叠不到第三个的不看
_SPREAD, _WIDE = 0.007, 0.08  # 抹成大块时抹多宽：长边的倍数，也不超过这一处边长的后者
_CRUMB = (0.0020, 0.03)  # 不到画面、不到这一处的这么多：零碎
_HUED, _LAMP, _BRIGHT = 0.055, 0.28, 0.75  # 扎眼：色味差过第一个；或者亮出第二个，又亮过第三个（灯）
_SPOT, _SHARE = 0.0006, 0.25  # 扎眼的块占画面至少这么多，占这一处最多这么多
_ROUND = (0.85, 0.55, 0.18, 0.01)  # 圆整：占自己凸包的第一个以上，圆度（4π面积 ÷ 周长²）过第二个；明度差过第三个、占这一处第四个以上的留着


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


def _crowd(parts: np.ndarray, mask: np.ndarray) -> float:
    """里面的分界总长是同样面积的圆的周长的几倍。数格子数出来的长度平均是真长度的 4/π 倍，先折回去。"""
    return _border(parts, mask) * np.pi / 4.0 / (2.0 * np.sqrt(np.pi * np.count_nonzero(mask)))


def _order(kinds: np.ndarray, mask: np.ndarray, long_side: int) -> float:
    """抹一抹之后分界还剩几成：越少越乱。"""
    before = _border(kinds, mask)
    return 1.0 if before == 0 else _border(_blurred(kinds, mask, max(_SQUINT * long_side, 0.6)), mask) / before


def _regular(light: np.ndarray, mask: np.ndarray) -> float:
    """是不是花纹：先去掉慢慢变的明暗，再挪开一段和自己比，最像的时候有多像（0–1）。格子、条纹多在 0.45 以上，石头、树叶、毛多在 0.3 以下。"""
    inside = mask.astype(np.float32)
    sigma = max(2.0, 0.1 * float(np.sqrt(inside.sum())))
    slow = cv2.GaussianBlur(light.astype(np.float32) * inside, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(inside, (0, 0), sigma), 1e-3)
    seen = (light - slow) * inside
    seen -= inside * seen.sum() / inside.sum()
    shape = (2 * mask.shape[0], 2 * mask.shape[1])
    alike, over = (np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(image, shape)) ** 2, shape)) for image in (seen, inside))
    middle = (shape[0] // 2, shape[1] // 2)
    if alike[middle] < 1e-6 * inside.sum():  # 一片平
        return 0.0
    alike = np.where(over >= _OVERLAP * inside.sum(), alike / np.maximum(over, 1.0), -1.0)
    alike = alike / alike[middle]
    _count, lobes = cv2.connectedComponents((alike > _LOBE).astype(np.uint8))
    return float(max(0.0, np.where(lobes == lobes[middle], -1.0, alike).max()))


def masses(mask: np.ndarray, lab: np.ndarray, long_side: int, amount: float, parts: np.ndarray, spots: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """一样东西里乱的地方画成几大块。mask：这样东西在哪；lab：去纹理的工作图；amount：力度，越大越容易算作乱；
    parts、spots：照常分出来的块（从 1 起编号，外面是 0）和每块属于里面的哪一处，不乱的地方照它的来。
    返回 (块, 每块属于哪一处, 取颜色时看哪些像素)；哪里都不乱的返回 None。"""
    from skimage.measure import label as label_parts

    if amount <= 0:
        return None
    places = label_parts(mask, connectivity=1)
    out, group, clean = np.where(mask, parts, 0).astype(np.int64), np.asarray(spots).tolist(), np.ones(mask.shape, bool)
    changed = False
    for place in np.flatnonzero(np.bincount(places.ravel()) >= _LARGE * 0.75 * long_side * long_side).tolist():
        here = places == place
        found = _one(here, lab, long_side, amount, parts) if place else None
        if found is None:
            continue
        own, kind, pure = _loud(*found, parts, here, lab, long_side)
        out[here] = own[here] + len(group) - 1
        group += (kind[1:] + max(group)).tolist()  # 新的几处，不和原来的同号
        clean[here] = pure[here]
        changed = True
    if not changed:
        return None
    left, out = np.unique(np.where(mask, out, 0), return_inverse=True)  # 被盖掉的不留空号；外面一定还是 0
    out = out.reshape(mask.shape)
    if left[0] != 0:
        out, left = out + 1, np.concatenate([[0], left])
    return out.astype(np.int32), np.array(group, np.int64)[left], clean


def _one(mask: np.ndarray, lab: np.ndarray, long_side: int, amount: float, plain: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """连在一起的一处：(从 1 起编号，外面是 0；每一块是第几种颜色，从 1 起，第 0 个不用；哪些像素真是它那一块的颜色)。不乱的返回 None。"""
    from skimage.measure import label as label_parts

    if _crowd(plain, mask) < _CROWDED / amount:
        return None
    area, canvas = int(np.count_nonzero(mask)), 0.75 * long_side * long_side
    look = cv2.bilateralFilter(np.ascontiguousarray(lab, np.float32), 9, 0.05, 4)
    seen = np.zeros(mask.shape, np.int64)
    seen[mask] = _kinds(look[mask].astype(np.float64))
    if seen.max() == 0 or _order(seen, mask, long_side) > _MESSY[0] + _MESSY[1] * amount or _regular(lab[..., 0], mask) > _REPEAT:
        return None
    kinds = _blurred(seen, mask, max(0.6, min(_SPREAD * long_side, _WIDE * float(np.sqrt(area)))))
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
    return parts, first, seen == kinds


def _round(where: np.ndarray) -> bool:
    """是不是圆整的一块。"""
    outline = max(cv2.findContours(where.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    area, hull, length = cv2.contourArea(outline), cv2.contourArea(cv2.convexHull(outline)), cv2.arcLength(outline, True)
    return area > _ROUND[0] * hull and 4.0 * np.pi * area > _ROUND[1] * length**2


def _loud(parts: np.ndarray, kinds: np.ndarray, pure: np.ndarray, plain: np.ndarray, mask: np.ndarray, lab: np.ndarray, long_side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """大块上面，扎眼的照原来的画。plain：照常分出来的块。返回值同 _one；扎眼的每块自成一种。"""
    area, canvas = int(np.count_nonzero(mask)), 0.75 * long_side * long_side
    under = np.zeros((int(parts.max()) + 1, 3))
    for k in range(1, len(under)):
        own = (parts == k) & pure
        under[k] = np.median(lab[own if own.any() else parts == k], axis=0)
    out, names, pure = parts.copy(), kinds.tolist(), pure.copy()
    for k in np.unique(plain[mask]).tolist():
        where = (plain == k) & mask
        size = int(np.count_nonzero(where))
        if k == 0 or not _SPOT * canvas <= size <= _SHARE * area:
            continue
        own = np.median(lab[where], axis=0)
        beneath = under[np.bincount(parts[where]).argmax()]
        if np.hypot(*(own - beneath)[1:]) > _HUED or own[0] - beneath[0] > _LAMP and own[0] > _BRIGHT \
                or abs(own[0] - beneath[0]) > _ROUND[2] and size > _ROUND[3] * area and _round(where):
            out[where], pure[where] = len(names), True
            names.append(max(names) + 1)
    return out, np.array(names, np.int64), pure

"""重切明暗（S-7，绘制层）：像人画插画那样上明暗——每样东西一个底色，影子是干脆的一两刀。

照片分出来的明暗块跟着纹理和局部的反光走：格子袖子上一块「E」字形的深绿，毛毡上一团团的灰。边磨得再顺，也还是一块
没有意义的形状。这里不磨边，把它们丢掉重来：

1. 归组：同一样东西里（redraw._things），分界在照片上不清楚、又不是两样东西的块归成一组。从最弱的分界合起，每合一次按两组整体
   重算（平均的边缘证据、平均的色味），不会顺着一串小碎块把头发和脸连成一片。有清楚边缘的（胡子、牙齿、眼睛、镜框）不归进来。
   一大块底色上只有零星几处细节的（脸上的嘴、鼻尖的高光），本来就是插画的样子，这一组不切。
2. 切：组里旧的分界全部不要。明度用很宽的高斯在组内抹开（组外的不掺进来），只剩大的受光面，一刀切成亮、暗两档；很大的一片
   可以再切一刀。抹开之后两档差得很少的，整组只要一个底色。
3. 刀法：弧刀是抹开的明度的等高线，天生圆顺；直刀用一个倾斜的平面去配它，切出来是一条直线。gen_blade 从弧刀掺到直刀。

外轮廓不动。组外的块、只有一块的东西一个像素都不改。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

# gen_shade 重切的程度（分界多不清楚才归进来）；gen_blade 刀法：0 = 弧刀，1 = 直刀
SHADE_DEFAULTS = {"gen_shade": 0.0, "gen_blade": 0.0}
SHADE_RANGES = {"gen_shade": (0.0, 1.0), "gen_blade": (0.0, 1.0)}

_VAGUE = 1.8  # gen_shade = 1 时，强度不到它的分界归进来。强度 = 边缘证据（tidy.arc_evidence，中位数约 2.6）× 明度差的影响：
_STEP, _STEP_LEAST = 0.2, 0.05  # 明度差是 _STEP 时照原样，差得多的按平方根加强（毛茸茸的白耳朵边虽然不锐利，也是要留的形状）
_NEAR_RIM, _SHRED = 3.0, 30.0  # 挂在外轮廓上的碎屑：分界不到 _SHRED 长，大半离外轮廓不过 _NEAR_RIM（长边 1024 时的像素）
_SURE = 0.3  # 是两样东西的把握过了它，不归到一起
_TINT, _TINT_DARK = 0.10, 0.12  # 两组的平均色味（a、b 除以明度）相差不过它；很暗的按 _TINT_DARK 的明度除
_PLAIN = 0.8  # 组里最大的一块占到这么多，就是一整块底色加几处细节，不重切
_WIDE, _WIDE_LEAST, _WIDE_MOST = 0.10, 3.0, 42.0  # 抹开的 σ：组的边长（面积的平方根）的这么多倍，上下限是长边 1024 时的像素
_RIM = 2.0  # 贴着外轮廓的几个像素掺了旁边的颜色，不参与抹开（长边 1024 时的像素）
_LEAST = 0.055  # 抹开之后亮暗两档至少差这么多明度才切
_SIDE = 0.08  # 一刀下去小的一侧至少占这么多
_BIG, _AGAIN, _TALL = 0.09, 1.6, 0.5  # 占画面 _BIG 以上、两档差到 _AGAIN × _LEAST 的，再切一刀：其中一档里还差着第一刀的 _TALL 以上
_CRUMB, _CRUMB_WIDE = 0.06, 1.1  # 切下来的零碎：不到组的这么多，或者还没有半径 _CRUMB_WIDE × σ 的圆大，并回另一档
_PLANE = 0.25  # 平面至少能解释这么多明度的起伏，才用直刀


def active(params: dict) -> bool:
    return float(params.get("gen_shade", 0.0)) > 0


def _borders(labels: np.ndarray, evidence: np.ndarray, thing: np.ndarray) -> dict[tuple[int, int], tuple[int, float]]:
    """同一样东西里每对相邻块：(边界长度, 边缘证据的平均)。thing：每块属于哪样东西。
    挂在外轮廓上的小碎屑（分界很短、大半贴着外轮廓）当成没有边缘：量到的其实是外轮廓的强边。"""
    count = len(thing)
    where = thing[labels]
    pairs = ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]))
    rim = np.zeros(labels.shape, np.uint8)
    for at, to in pairs:
        edge = where[at] != where[to]
        rim[at] |= edge
        rim[to] |= edge
    unit = max(labels.shape) / 1024.0
    reach = 2 * int(round(_NEAR_RIM * unit)) + 1
    close = cv2.dilate(rim, np.ones((reach, reach), np.uint8)) > 0
    keys, values, beside = [], [], []
    for at, to in pairs:
        a, b = labels[at], labels[to]
        m = (a != b) & (where[at] == where[to])
        keys.append(np.minimum(a[m], b[m]).astype(np.int64) * count + np.maximum(a[m], b[m]))
        values.append(np.maximum(evidence[at][m], evidence[to][m]))
        beside.append(close[at][m] | close[to][m])
    pair, index, length = np.unique(np.concatenate(keys), return_inverse=True, return_counts=True)
    index = index.ravel()
    mean = np.bincount(index, np.concatenate(values)) / length
    mean[(length < _SHRED * unit) & (np.bincount(index, np.concatenate(beside)) > 0.5 * length)] = 0.0
    return {(int(k // count), int(k % count)): (int(n), float(v)) for k, n, v in zip(pair, length, mean)}


def groups(canvas, labels: np.ndarray, evidence: np.ndarray, things: list[list[int]], limit: float) -> list[list[int]]:
    """要重切的组：每组两块以上。canvas：redraw._Canvas；labels：现在每个像素归哪一块；evidence：边缘证据落在边界像素上的图。"""
    thing = np.arange(-len(canvas.area), 0)  # 不在 things 里的各是各的
    for k, group in enumerate(things):
        thing[group] = k
    near: dict[int, dict[int, list[float]]] = {r: {} for group in things for r in group}
    for (r, s), (length, sharp) in _borders(labels, evidence, thing).items():
        if s not in canvas.adj[r]:
            continue
        near[r][s] = near[s][r] = [length, length * sharp, length * canvas.apart(r, s)]
    group = {r: [r] for r in near}
    size = {r: canvas.area[r] for r in near}
    color = {r: np.asarray(canvas.color[r], np.float64) for r in near}

    def look(r: int) -> tuple[float, float, float]:
        light, a, b = (color[r] / size[r]).tolist()
        dark = max(light, _TINT_DARK)
        return light, a / dark, b / dark

    seen = {r: look(r) for r in near}
    while True:
        best = None
        for r, around in near.items():
            p = seen[r]
            for s, (length, sharp, apart) in around.items():
                if r > s or apart > _SURE * length:
                    continue
                q = seen[s]
                # 明度差按两组整体算：白眼珠和黑鼻子之间隔着一串灰色的小块，也不会连成一组
                strength = sharp / length * math.sqrt(max(abs(p[0] - q[0]), _STEP_LEAST) / _STEP)
                if strength < limit and (best is None or strength < best[0]) and math.hypot(p[1] - q[1], p[2] - q[2]) < _TINT:
                    best = (strength, r, s)
        if best is None:
            # 一大块底色上零星几小块（脸上的眼睛、嘴、鼻尖的高光），本来就是插画的样子，不切；几块势均力敌、拼成迷彩的才切
            return [sorted(members) for r, members in group.items()
                    if len(members) > 1 and max(canvas.area[s] for s in members) < _PLAIN * size[r]]
        _weakest, keep, gone = best
        group[keep] += group.pop(gone)
        size[keep] += size.pop(gone)
        color[keep] = color[keep] + color.pop(gone)
        seen[keep] = look(keep)
        for other, item in near.pop(gone).items():
            del near[other][gone]
            if other == keep:
                continue
            known = near[keep].get(other)
            near[keep][other] = near[other][keep] = item if known is None else [x + y for x, y in zip(known, item)]


def _split(value: np.ndarray) -> tuple[float, float]:
    """一维两分（Otsu）：(阈值, 两档平均值之差)；分不出来时差为 0。"""
    count, edge = np.histogram(value, 96)
    middle = 0.5 * (edge[1:] + edge[:-1])
    share = np.cumsum(count) / max(len(value), 1)
    total = np.cumsum(count * middle) / max(len(value), 1)
    between = (total[-1] * share - total) ** 2 / np.maximum(share * (1.0 - share), 1e-9)
    between[(share < _SIDE) | (share > 1.0 - _SIDE)] = 0.0
    at = float(edge[int(between.argmax()) + 1])
    high = value > at
    if between.max() <= 0 or not high.any() or high.all():
        return at, 0.0
    return at, float(value[high].mean() - value[~high].mean())


def _light(light: np.ndarray, mask: np.ndarray, sigma: float, rim: float, blade: float) -> np.ndarray:
    """组内抹开的明度；blade：往一个倾斜的平面上掺多少。"""
    solid = mask
    if rim >= 1.0:
        inner = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1] > rim
        if np.count_nonzero(inner) > 0.4 * np.count_nonzero(mask):
            solid = inner
    weight = solid.astype(np.float32)
    # 掺一点很宽的，σ 够不着的角落（细长的尾巴）也有值
    top = light.astype(np.float32) * weight
    value, total = cv2.GaussianBlur(top, (0, 0), sigma), cv2.GaussianBlur(weight, (0, 0), sigma)
    value += 1e-3 * cv2.GaussianBlur(top, (0, 0), 3.0 * sigma) + 1e-7 * float(top.sum() / max(weight.sum(), 1.0))
    total += 1e-3 * cv2.GaussianBlur(weight, (0, 0), 3.0 * sigma) + 1e-7
    value = value / total
    if blade <= 0:
        return value
    ys, xs = np.nonzero(mask)
    step = max(1, len(ys) // 6000)
    ys, xs = ys[::step] / 100.0, xs[::step] / 100.0
    seen = value[mask][::step].astype(np.float64)
    plane, *_rest = np.linalg.lstsq(np.stack([xs, ys, np.ones(len(ys))], axis=1), seen, rcond=None)
    left = seen - (plane[0] * xs + plane[1] * ys + plane[2])
    if left.var() > (1.0 - _PLANE) * max(float(seen.var()), 1e-12):
        return value
    x, y = np.meshgrid(np.arange(mask.shape[1]) / 100.0, np.arange(mask.shape[0]) / 100.0)
    return (1.0 - blade) * value + blade * (plane[0] * x + plane[1] * y + plane[2]).astype(np.float32)


def cut(light: np.ndarray, mask: np.ndarray, long_side: int, blade: float = 0.0, most: int = 99) -> np.ndarray:
    """一组重切：返回和 mask 同样大的整数图，每一片一个编号（从 1 起），组外 0；最多 most 片。light：明度。"""
    from skimage.measure import label as label_parts

    area = int(np.count_nonzero(mask))
    unit = long_side / 1024.0
    sigma = float(np.clip(_WIDE * math.sqrt(area), _WIDE_LEAST * unit, _WIDE_MOST * unit))
    tone = mask.astype(np.int32)  # 0 = 组外；1 起是几档
    value = _light(light, mask, sigma, _RIM * unit, blade)
    at, step = _split(value[mask])
    if step >= _LEAST:
        tone[mask & (value > at)] = 2
        if area > _BIG * 0.75 * long_side * long_side and step > _AGAIN * _LEAST:  # 画面按 3:4 算，裁成什么比例都一样
            for side in (1, 2):
                here = tone == side
                again, more = _split(value[here])
                if more >= max(_TALL * step, _LEAST):
                    tone[here & (value > again)] = 3
                    break
    islands = label_parts(mask, connectivity=1, background=0)  # 组本来就断成几截的，自成一截的不算零碎
    whole = np.bincount(islands.ravel())
    crumb = max(_CRUMB * area, math.pi * (_CRUMB_WIDE * sigma) ** 2)
    while True:
        parts = label_parts(tone, connectivity=1, background=0)
        extent = np.bincount(parts.ravel())
        seen, first = np.unique(parts, return_index=True)
        seen, first = seen[seen > 0], first[seen > 0]
        joined = seen[extent[seen] < whole[islands.ravel()[first]]]  # 旁边还有组里的别的片，能并过去
        loose = joined[(extent[joined] < crumb) | (len(seen) > most)]
        if len(loose) == 0:
            return parts
        here = parts == loose[extent[loose].argmin()]
        ring = (cv2.dilate(here.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0) & ~here & mask
        tone[here] = np.bincount(tone[ring]).argmax()


def recut(canvas, labels: np.ndarray, evidence: np.ndarray, light: np.ndarray, things: list[list[int]], params: dict) -> tuple[np.ndarray, list[list[int]]]:
    """labels（每个像素归哪一块）→ (重切之后的标签图, 每组切成了哪几片)。编号沿用组里原来的块，用不着的不再出现。"""
    out = labels.copy()
    cuts: list[list[int]] = []
    long_side = max(labels.shape)
    for group in groups(canvas, labels, evidence, things, _VAGUE * float(params["gen_shade"])):
        member = np.zeros(len(canvas.area), bool)
        member[group] = True
        mask = member[labels]
        ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        box = np.s_[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
        mask, old, view = mask[box], labels[box], out[box]
        parts = cut(light[box], mask, long_side, float(params.get("gen_blade", 0.0)), len(group))
        free, pieces = list(group), []
        # 大的先挑：每一片沿用它盖住最多的那一块的编号
        for part in np.argsort(-np.bincount(parts.ravel())[1:], kind="stable") + 1:
            here = parts == part
            covered = np.bincount(old[here], minlength=len(canvas.area))
            name = max(free or group, key=lambda r: covered[r])  # 编号不够时剩下的都是自成一截的，和别的片不挨着，可以共用
            if name in free:
                free.remove(name)
                pieces.append(name)
            view[here] = name
        cuts.append(pieces)
    return out, cuts

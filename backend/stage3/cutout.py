"""剪影平涂（S-18、S-19，绘制层，纯算法）：照画插画的人下笔的次序，把无线平涂重画一遍。

无线平涂每一块都贴着照片：哪里都一样细，背景和主角一样碎，颜色也是照片取平均的颜色。画画的人先把主角的剪影圈出来，背景几笔带过，
再画主角里面，最后定颜色。这里照这个次序：

1. 底稿是无线平涂整理好的分块，同色又挨着的算一块（_blocks）。块是沿拉开对比的颜色分区图切的（zonecut.py），底稿先不配色。
2. 圈主角（figure.outline）：背景虚不虚、贴不贴画边、显不显眼，几样老线索加图割；再照颜色分区改正（figure.sides）。
   圈不出来的照片（草地、菜摊）不分主次，跳过第 4 步。
3. 接着并（zones.refine）：同一个颜色区、中间没有真边界的并成一块。主角里并得少一点，眼睛、嘴留得住；背景并得狠；里外不并在一起。
4. 背景收成几大块（figure.ground）。
5. 认出哪几块是一样东西（同一件衣服的亮面和暗面），排好远近，背景整个在后面（zones.family、far_to_near）。
6. 每样东西的外形整条重画，再画里面的分界（silhouette.py）。
7. 每块先取照片的颜色，再把整幅画的颜色和明暗重新设计（scheme.py）。

提取只比无线平涂多「沿颜色分区切」一样（ts_zone）。没沿分区切的场景（黑白照片、无线平涂提取好的）也画得了，几步都照 S-18 的老规则。
原图本身就是线稿的，一笔不并、不重画，只配色。重点区域的局部放大在这个画法里不画：要的是整张概括，放大了细画正好相反。"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects

from stage3 import figure, silhouette, zonecut, zones
from stage3.edge_routing import lab_to_hex
from stage3.focus import palette_shares

# cut_merge 并到什么程度（0 = 整个画法关闭，照无线平涂画；1 是标准）；cut_bold 外形概括的力度（0 = 不重画）；
# cut_calm 背景安静到什么程度（0 = 不圈主角、不分主次；1 是标准）
CUT_DEFAULTS = {"cut_merge": 0.0, "cut_bold": 1.0, "cut_calm": 1.0}
CUT_RANGES = {"cut_merge": (0.0, 2.0), "cut_bold": (0.0, 2.0), "cut_calm": (0.0, 2.0)}
# 分块概括好之后定轮廓用的参数：不再概括；描线的话，每一段轮廓都描
_ADAPT = {"gen_level": 0.0, "gen_neat": 0, "gen_spots": 0.0, "gen_shade": 0.0, "gradients": 0,
          "line_gate": 0.0, "line_form": 0.0, "line_thin": 0.0, "line_thin_light": 0.0}
_EASE = {"tidy_scale": 0.5, "geo_scale": 2.0 / 3.0}  # 重画的边本来就顺，只要抹掉一点毛刺；抹得和无线平涂一样重，方口袋、细胡须就磨没了

_DUST, _DUST_ZONE = 0.00018, 0.0004  # 不到画面这么多的并掉；有颜色分区时并给最像的邻居，可以放心多并一点
_LIKE = 0.7  # 零碎并给谁：挨得越长越好，但分区图上差到这么多就打一大截折扣
_INSIDE, _OUTSIDE = 0.8, 1.4  # 主角里并到标准的几成；背景比标准多并几成（cut_calm = 1 时）
_INSIDE_ZONE, _OUTSIDE_ZONE, _PLAIN_ZONE = 2.2, 4.0, 3.2  # 有颜色分区时都可以放心多并（不同的颜色在分区图上隔得远，并不到一起）：主角里、背景、圈不出主角的整张照片
_CALM, _CALM_ZONE = 0.001, 0.002  # 背景收成大块的界限（figure.ground）：占画面 1%、颜色差 0.32 的一块，或者占 5%、差 0.14 的，差不多正好并掉
_SEEN, _SURE = 3.0, 6.0  # 边缘证据（tidy.arc_evidence）到前者就是十分清楚的边；最多记到后者
_BIT = 0.0004  # 重画之后断开的零碎，不到画面这么多的归旁边
_THREAD, _CRUMB = 1.6, 0.02  # 重画之后剩下的细条（最宽处的一半，长边 1024 时的像素）、不到这样东西最大一截这么多的零碎：归旁边


def active(params: dict) -> bool:
    return float(params.get("cut_merge", 0.0)) > 0


def adapt(params: dict) -> dict:
    """分块概括好之后，定轮廓用的参数。"""
    return {**params, **_ADAPT, **{name: share * float(params[name]) for name, share in _EASE.items()}}


def key(params: dict) -> tuple:
    return tuple(round(float(params[name]), 4) for name in CUT_DEFAULTS)


def build(scene: dict, base: dict, params: dict) -> dict:
    """base：无线平涂配好色、整理好的分区。返回概括好的分区，颜色还是照片的（scheme.py 接着配）；多两项：
    thing 每个区域属于第几样东西（从最远到最近）；behind 每个区域是不是背景（圈不出主角时没有这一项）。传进来的不改。"""
    lab = np.asarray(scene["lab"], np.float32)
    merge, bold, calm = (float(params[name]) for name in CUT_DEFAULTS)
    drawn = silhouette.inked(lab)
    zone = zonecut.of(scene)
    pieces, front, seen = _blocks(base, zone), None, zones.maps(scene)
    if not drawn:
        mask = figure.outline(seen) if calm > 0 else None
        level = merge if zone is None else merge * _PLAIN_ZONE
        if mask is not None:
            pieces, front = figure.along(pieces, mask, seen["fine"])
            front = figure.limbs(pieces, front, lab) if zone is None else figure.sides(pieces, front, zone)
            inside, outside = (_INSIDE, _OUTSIDE) if zone is None else (_INSIDE_ZONE, _OUTSIDE_ZONE)
            level = merge * np.where(front, inside, 1.0 + outside * calm)
        fine = seen if zone is None else {**seen, "zone": zone[..., : zonecut.COLORS]}
        pieces, front = _followed(pieces, front, zones.refine(pieces, fine, level, front))
        if front is not None:
            stop, least, hue = (_CALM, 3, None) if zone is None else (_CALM_ZONE, 1, lab)
            pieces, front = _followed(pieces, front, figure.ground(pieces, front, figure.far_view(lab, zone), stop * calm, seen["edge"], least, hue))
    kin = zones.family(pieces, seen)
    side = None
    if front is not None:  # 东西只在自己那边认
        kin = np.unique(kin * 2 + front, return_inverse=True)[1].ravel()
        side = np.zeros(int(kin.max()) + 1, bool)
        side[kin] = front
    thing = zones.far_to_near(pieces, kin, seen["saliency"], side)
    labels, whose, color = _drawn(pieces, thing, lab, np.asarray(base["labels"]), 0.0 if drawn else bold)
    out = _filled(base, labels, whose, color)
    if front is not None:
        far = np.zeros(int(thing.max()) + 1, bool)
        far[thing] = ~front
        out["behind"] = far[whose]
    return out


def follow(partition: dict, was: dict) -> dict:
    """换过标签的分区（照参考图换墨之后）：thing、behind 照每块占得最多的那个旧区域来。"""
    old, new = np.asarray(was["labels"]).ravel().astype(np.int64), np.asarray(partition["labels"]).ravel().astype(np.int64)
    span, count = int(old.max()) + 1, int(new.max()) + 1
    pair, pixels = np.unique(new * span + old, return_counts=True)
    order = np.argsort(pixels, kind="stable")
    lead = np.zeros(count, np.int64)
    lead[pair[order] // span] = pair[order] % span
    return {**partition, **{name: np.asarray(was[name])[lead] for name in ("thing", "behind") if was.get(name) is not None}}


def _followed(old: np.ndarray, front: np.ndarray | None, new: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """并过之后，每个新块是不是主角（里外从不并在一起）。"""
    if front is None:
        return new, None
    out = np.zeros(int(new.max()) + 1, bool)
    out[new.ravel()] = front[old.ravel()]
    return new, out


def _blocks(base: dict, zone: np.ndarray | None = None) -> np.ndarray:
    """现成的分块：同色又相连的一片算一块，太小的并进共有的边最长的邻居；有颜色分区时，还要看颜色像不像。"""
    from skimage.measure import label as label_parts

    fill = np.unique(np.asarray(base["hex"]), return_inverse=True)[1].ravel()
    labels = label_parts(fill[np.asarray(base["labels"])], connectivity=1, background=-1) - 1
    for _again in range(12):
        area = np.bincount(labels.ravel())
        small = area < (_DUST if zone is None else _DUST_ZONE) * labels.size
        if not small.any() or small.all():
            break
        to, best = np.arange(len(area)), np.zeros(len(area))
        a, b, length, _edge = zones.pairs(labels, np.zeros(labels.shape))
        if zone is not None:
            middle = zones.means(labels, zone)[1]
            length = length * (np.exp(-((np.linalg.norm(middle[a] - middle[b], axis=1) / _LIKE) ** 2)) + 1e-6)
        for i, j, n in zip(a.tolist(), b.tolist(), length.tolist()):
            for p, q in ((i, j), (j, i)):
                if small[p] and (area[q], q) > (area[p], p) and n > best[p]:
                    best[p], to[p] = n, q
        for _hop in range(8):
            to = to[to]
        labels = zones.packed(to[labels])
    return labels


def _drawn(pieces: np.ndarray, thing: np.ndarray, lab: np.ndarray, cells: np.ndarray, bold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """重画轮廓：先是每样东西的外形，从最前面的画起，再是里面的分界。cells：量边缘清不清楚用的分块。
    返回 (标签图, 每块属于第几样东西, 每块在照片上的颜色)。"""
    owner, pieces, count = thing[pieces].astype(np.int64), pieces.astype(np.int64), int(thing.max()) + 1
    clear = np.zeros(owner.shape)
    if bold > 0:
        from stage3.redraw import _edge_map

        clear = np.clip(np.minimum(_edge_map(cells, lab, lambda item: item), _SURE) / _SEEN, 0.0, 1.0)
        room = silhouette.rooms(np.bincount(owner.ravel(), minlength=count), owner.shape, bold)
        fresh = _swept(silhouette.redraw(owner, np.arange(count), room, clear))
        pieces, lab, clear = silhouette.carried(fresh != owner, fresh, pieces, lab, clear)
        owner = fresh
    span = int(pieces.max()) + 1
    pair, labels = np.unique(owner * span + pieces, return_inverse=True)
    labels, whose, color = labels.reshape(owner.shape), pair // span, []
    for i, box in enumerate(find_objects(labels + 1)):  # 颜色取靠里面的中位数：边上混了邻居
        mask = labels[box] == i
        deep = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        solid = deep > min(2.5, 0.5 * float(deep.max()))
        color.append(np.median(lab[box][solid if solid.sum() >= 12 else mask], axis=0))
    color = np.array(color, np.float64)
    if bold > 0:
        labels = silhouette.inner(labels, whose, bold, clear, _BIT * labels.size)
        left, labels = np.unique(labels, return_inverse=True)
        labels, whose, color = labels.reshape(owner.shape), whose[left], color[left]
    return labels, whose, color


def _swept(owner: np.ndarray) -> np.ndarray:
    """被挤剩下的细条、零碎归旁边的：它们是几条轮廓对不齐留下的，不是画面里的形状。"""
    from skimage.measure import label as label_parts

    parts = label_parts(owner, connectivity=1, background=-1) - 1
    count = int(parts.max()) + 1
    area = np.bincount(parts.ravel(), minlength=count)
    whose = np.empty(count, np.int64)
    whose[parts.ravel()] = owner.ravel()
    biggest = np.zeros(int(owner.max()) + 1, np.int64)
    np.maximum.at(biggest, whose, area)
    drop = np.zeros(count, bool)
    for k, box in enumerate(find_objects(parts + 1, max_label=count)):
        if area[k] == biggest[whose[k]]:
            continue
        inner = cv2.distanceTransform(np.pad((parts[box] == k).astype(np.uint8), 1), cv2.DIST_L2, 5)
        drop[k] = area[k] < _CRUMB * biggest[whose[k]] or float(inner.max()) < _THREAD * max(owner.shape) / 1024.0
    gone = drop[parts]
    if gone.any() and not gone.all():
        owner = owner[tuple(distance_transform_edt(gone, return_distances=False, return_indices=True))]
    return owner


def _filled(base: dict, labels: np.ndarray, whose: np.ndarray, color: np.ndarray) -> dict:
    """写成分区的样子。"""
    count = len(color)
    area = np.bincount(labels.ravel(), minlength=count).astype(float)
    saliency = np.bincount(labels.ravel(), np.asarray(base["saliency"], float)[np.asarray(base["labels"])].ravel(), count) / area
    hexes = [lab_to_hex(item) for item in color]
    out = {**base, "labels": labels.astype(np.int32), "fill": color.astype(np.float32), "mean": color.astype(np.float32), "area": area,
           "saliency": saliency.astype(np.float32), "chroma": np.hypot(color[:, 1], color[:, 2]).astype(np.float32), "hex": hexes,
           "palette": palette_shares(hexes, area), "region_count": count, "thing": whose.astype(np.int64)}
    out.pop("behind", None)
    if base.get("extraction") is not None:
        regions = [{"id": i, "kind": "material", "material": i, "shade_level": 0, "layer": "base", "parent": -1, "detail_level": 0, "area": float(area[i]),
                    "lab": [round(float(v), 4) for v in color[i]], "hex": hexes[i]} for i in range(count)]
        out["extraction"] = {**base["extraction"], "regions": regions, "boundaries": _boundaries(labels, whose), "materials": len(np.unique(whose)),
                             "shade_parts": count - len(np.unique(whose)), "details": 0}
        out["extraction"].pop("cues", None)  # 旧分块的累计量，对不上新的编号
    return out


def _boundaries(labels: np.ndarray, whose: np.ndarray) -> list[dict]:
    """相邻的每对块：两样东西之间是轮廓，一样东西里面是明暗（描线、换墨时看）。"""
    a, b, length, _on = zones.pairs(labels, np.zeros(labels.shape))
    out = []
    for i, j, n in zip(a.tolist(), b.tolist(), length.tolist()):
        apart = 0.95 if whose[i] != whose[j] else 0.05
        out.append({"a": i, "b": j, "type": "material" if apart > 0.5 else "shadow", "length": float(n), "lined": False, "edge_px": float(n),
                    "supported_px": float(n), "support": 1.0, "apart": apart, "apart_px": apart * n})
    return out

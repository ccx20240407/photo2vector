"""照参考图画（S-8，绘制层）：给一张喜欢的插画，量出它的画法，照着重画——只用它那几种颜色，按它的配比、它的明暗反差。

「跟参考图的用色」（grade.py）只把颜色往参考图上靠，每块原来是什么颜色还看得出来，二十来种颜色一种不少，明暗也还是照片的。
插画不是这样画的：一共五六种墨，一块颜色选哪种，先看它该多亮，再看和旁边分不分得开。这里照这个办法给每块派一种墨。

读参考图（read_style）：
- 墨色和配比：只数平涂的像素，在 OKLab 里逐个找最密的颜色；只在两块交界上出现的过渡色不算。最多 _MOST 种。
- 直线多少：色块轮廓里长直边的比例，决定明暗用直刀还是弧刀切（shading.py 的 gen_blade）。
- 描线：细而暗的线够长，就照它的粗细描线，用它最深的那种墨。

派墨（assign）让下面几样加起来最合适：
1. 自己：该有的明暗（照片的明暗范围对到参考图最深和最浅的墨之间）；色相相近。暖色不许派成冷的（脸不能变蓝），冷色变暖可以商量。
2. 和旁边：照片上分得清的两块不许同一种墨，是两样东西的更不许；本来看不太出的分界，不许突然变得刺眼；谁亮谁暗不许颠倒。
3. 颜色差不多的块（被挡成几截的背景、同一件外套）用同一种墨。
4. 各种墨用多少，往参考图的配比上靠：点缀色还是点缀。
派完之后同墨相邻的并成一块，画面自然变得概括。没有随机：同样的输入每次一样。
"""

from __future__ import annotations

import math
import re

import cv2
import numpy as np

from color_space import oklab_to_srgb, srgb_to_oklab

# ink_ref 参考图的画法，read_style 量出来、pack 写成的一行字；空 = 不用
INK_DEFAULTS = {"ink_ref": ""}

# ---------- 读参考图 ----------
_MOST = 10  # 最多几种墨
_LONG = 480  # 量的时候长边缩到这么多像素
_FLAT = 0.02  # 相邻像素差不到这么多算平涂
_CELL, _BLUR, _REACH = 0.02, 0.03, 0.065  # 找最密的颜色：格子边长、密度的平滑半径、同一种墨的半径
_VIVID = 6.0  # 小而鲜艳的点缀色也要，按彩度多算一些
_SHARE = 0.002  # 至少占这么多
_CORE, _CORE_LEAST = 0.12, 0.0006  # 每块收两个像素之后还剩这么多，才是一种墨（交界上的过渡色一收就没了）
_END, _END_SHARE = 0.06, 0.004  # 最深、最浅的墨比别的深（浅）这么多、又占到这么多的，一定留着：明暗反差靠它们
_UNLIKE = 0.2  # 和已经挑好的墨差到这么多，才算新的一种；差得少的往后排
_EDGE_LONG, _EDGE_OFF = 0.045, 0.002  # 长直边：长过长边的 _EDGE_LONG，偏离不过 _EDGE_OFF
_PIECE = 0.0008  # 小于画面这么多的色块不量直线
_STRAIGHT = (0.35, 0.55)  # 长直边占轮廓的比例到前者开始用直刀，到后者全用直刀
_LINE_LONG, _LINE_WIDE = 3.0, 0.008  # 有描线：细暗线总长过对角线的这么多倍；宽过长边的 _LINE_WIDE 不算线
_LINE_DARK = 0.38  # 线的明度不过它
_FLATTER = (2.5, 2.0)  # 照草稿画时，扁平的力度加到这么多倍，最多到后者（见 swatches.calmed）
_INNER_LONG = 0.06  # 内部线至少长过对角线的这么多才画
_OUTER, _OUTER_SEEN = 0.5, 0.25  # 边两侧是两样东西的把握到前者就描；到后者、又大半有真实边缘的也描

# ---------- 派墨 ----------
_LIGHT, _LIGHT_STEP = 1.0, 0.2  # 明暗不合的代价：差 _LIGHT_STEP 时是 1
_RANGE = (0.04, 0.96)  # 照片的明暗范围取这两个分位数
_RANK = 0.35  # 该有的明暗里，这么多按「明暗排名」对到参考图的配比上，其余按范围拉伸
_HUE, _CROSS, _CROSS_FROM = 2.5, 8.0, 0.2  # 色相不合的代价；冷暖颠倒的再加 _CROSS（色相差的余弦低于 _CROSS_FROM 起算）
_WARM, _COOL_EASE = 55.0, 0.1  # 暖色的中心色相；冷色变暖，冷暖颠倒只算这么多
_CHROMA = (0.005, 0.07)  # 彩度低于前者没有色相，高于后者色相全算
_INK_CHROMA, _GREY = 0.05, 0.5  # 墨的彩度到它才算有色相；灰的派成彩色、彩的派成灰色的代价
_AREA = 0.35  # 每块的分量：面积占比的这个次方，再按主体度加
_SPLIT, _THINGS = 3.0, 2.0  # 分得清的两块派成一样的代价；是两样东西的再加这么多倍
_SEEN = (0.03, 0.13)  # 照片上两块的色差：低于前者看不出分界，高于后者看得很清楚（色味差按 _SEEN_TINT 倍算）
_SEEN_TINT = 1.5
_APART = 0.22  # 两种墨差到这么多才算分得开
_CALM = 1.2  # 看不太出的分界派成差得很多的两种墨的代价
_ORDER, _ORDER_STEP = 2.0, 0.15  # 明暗颠倒的代价
_SAME, _KIN = 3.0, 0.035  # 颜色差不多的（_KIN）派成不同墨的代价
_PART, _PART_LEAST = 0.4, 0.03  # 往参考图的配比上靠的力度；占比加上 _PART_LEAST 再比，太小的不计较
_HINT = 2.0  # 重点区域的窗口：和全图同一个地方用的墨不同的代价
_LEEWAY = 2.0  # 比最合自己的那种墨多出这么多代价的，算离得太远
_DEAR, _DEAR_VIVID = 2.5, 0.1  # 皮肤派得不像自己，代价算前者这么多倍：衣服红一点蓝一点都行，脸深了、冷了一眼就看出来；鲜艳程度也要像，差后者这么多时是 1：苍白的脸不派成橙的
_HELD = 1e3  # 墨已经定好的，换别的墨的代价
_FAMILY = 4.0  # 同一样东西的两档明暗派成色相相反的两种墨的代价
_INSIST, _PRESS, _CLEAR = 10, 1.5, 0.6  # 还撞色的边（分得清的程度过了 _CLEAR）最多再加几次价，每次加原来的这么多倍
_FIRM = 3.0  # 找得更细的派法（_search）：过了 _CLEAR 的边一律加重这么多倍，不一次次加
_KICKED, _TURNS, _STEPS = 12, 3, 400  # 轮流顶一顶最大的几块；最多几轮；每次最多换几步（到不了，只是防万一）
_ROUNDS, _BALANCE, _STARTS = 25, 8, 4  # 一轮轮换到不再变好；配比调几遍；从几个起点各试一次


def _hex(lab: np.ndarray) -> list[str]:
    rgb = np.clip(np.round(oklab_to_srgb(np.asarray(lab, np.float32)[None])[0] * 255.0), 0, 255).astype(int)
    return ["#" + "".join(f"{v:02x}" for v in row) for row in rgb]


def _lab(colors: list[str]) -> np.ndarray:
    rgb = np.array([[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in colors], np.float32)
    return srgb_to_oklab(rgb.reshape(1, -1, 3) / 255.0)[0].astype(np.float64)


# ====================== 读参考图 ======================


def read_style(rgb: np.ndarray) -> dict:
    """参考图的画法：{"inks": 十六进制，从多到少, "shares": 各占多少, "straight": 长直边占轮廓的比例, "line": 描线的粗细（占长边）}。"""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    rgb = rgb[..., :3]
    line, line_lab = _drawn_lines(rgb)
    scale = _LONG / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    small = cv2.medianBlur(cv2.medianBlur(np.ascontiguousarray(small), 5), 5)  # 纸纹、噪点、描线都抹掉，只剩色块
    lab = srgb_to_oklab(small.astype(np.float32) / 255.0).astype(np.float64)
    color, share, own = _find_inks(lab)
    inks, shares = _hex(color), share.tolist()
    if line > 0 and float(np.linalg.norm(color - line_lab, axis=1).min()) > _REACH and len(inks) < _MOST + 1:
        # 线的墨只画线、没有成块的，也算一种：派墨时可以拿来画最深的地方
        inks, shares = inks + _hex(line_lab[None]), shares + [_SHARE]
    return {"inks": inks, "shares": [round(float(v), 4) for v in shares], "straight": round(_straight(own), 3), "line": round(line, 5)}


def _find_inks(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """平涂的几种颜色：(OKLab，从多到少；各占多少；每个像素归哪一种)。"""
    down, across = np.gradient(lab, axis=(0, 1))
    flat = np.sqrt((down**2 + across**2).sum(axis=2)) < _FLAT
    points = lab[flat] if flat.mean() > 0.05 else lab.reshape(-1, 3)
    _cells, index, count = np.unique(np.floor(points / _CELL).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    index = index.ravel()
    middle = np.stack([np.bincount(index, points[:, k]) for k in range(3)], axis=1) / count[:, None]
    if len(middle) > 4000:  # 照片、厚涂的参考图：只看像素最多的那些格子
        keep = np.argsort(-count, kind="stable")[:4000]
        middle, count = middle[keep], count[keep]
    gap = np.linalg.norm(middle[:, None] - middle[None], axis=2)
    near = np.exp(-((gap / _BLUR) ** 2))
    lively = 1.0 + _VIVID * np.hypot(middle[:, 1], middle[:, 2])
    left = count.astype(np.float64)
    found = []
    while len(found) < 24 and left.max() > 0:
        best = int(np.where(left > 0, near @ left * lively, -1.0).argmax())
        at = middle[best]
        for _ in range(8):  # 挪到附近最密的地方
            close = (np.linalg.norm(middle - at, axis=1) < 0.6 * _REACH) & (left > 0)
            if not close.any():
                break
            at = np.average(middle[close], axis=0, weights=left[close])
        close = np.linalg.norm(middle - at, axis=1) < _REACH
        close[best] = True
        if left[close].sum() >= _SHARE * len(points):
            found.append(at)
        left[close] = 0.0
    color = np.array(found) if found else middle[[int(count.argmax())]]

    def owner(color: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        own = np.linalg.norm(lab[:, :, None] - color[None, None], axis=3).argmin(axis=2)
        return own, np.bincount(own.ravel(), minlength=len(color)) / own.size

    own, share = owner(color)
    core = np.array([cv2.erode((own == k).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2, borderValue=1).mean() for k in range(len(color))])
    solid = (core >= _CORE * share) & (core >= _CORE_LEAST)
    if not solid.any():
        solid = share == share.max()
    color, share = color[solid], share[solid]
    rank = share * (1.0 + _VIVID * np.hypot(color[:, 1], color[:, 2]))
    gap = np.linalg.norm(color[:, None] - color[None], axis=2)
    chosen = [int(rank.argmax())]
    for end in (int(color[:, 0].argmin()), int(color[:, 0].argmax())):
        rest = np.delete(color[:, 0], end)
        if end not in chosen and share[end] >= _END_SHARE and len(rest) and np.abs(rest - color[end, 0]).min() >= _END:
            chosen.append(end)
    while len(chosen) < min(_MOST, len(color)):  # 一种种挑：占得多、鲜艳、和挑好的都不像的先挑（一点橙色比第四种蓝要紧）
        new = rank * np.minimum(gap[:, chosen].min(axis=1) / _UNLIKE, 1.0) ** 2
        new[chosen] = -1.0
        chosen.append(int(new.argmax()))
    color = color[chosen]
    own, share = owner(color)
    # 每种墨取它名下平涂像素的中位数：不带交界上的过渡
    color = np.array([np.median(lab[(own == k) & flat], axis=0) if ((own == k) & flat).any() else color[k] for k in range(len(color))])
    order = np.argsort(-share, kind="stable")
    place = np.empty(len(order), np.int64)
    place[order] = np.arange(len(order))
    return color[order], share[order], place[own]


def _straight(own: np.ndarray) -> float:
    """色块轮廓里长直边的比例；贴着画布边的不算。"""
    from skimage.measure import label as label_parts

    parts = label_parts(own, connectivity=1, background=-1)
    height, width = own.shape
    long_side = max(height, width)
    total = straight = 0.0
    for part in np.flatnonzero(np.bincount(parts.ravel()) >= _PIECE * own.size):
        if part == 0:
            continue
        for ring in cv2.findContours(np.pad((parts == part).astype(np.uint8), 1), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            if len(ring) < 24:
                continue
            p = cv2.approxPolyDP(ring, max(1.0, _EDGE_OFF * long_side), True)[:, 0].astype(np.float64) - 1.0
            q = np.roll(p, -1, axis=0)
            size = np.hypot(*(q - p).T)
            rim = np.zeros(len(p), bool)
            for axis, far in ((0, width - 1), (1, height - 1)):
                rim |= (np.abs(p[:, axis] - q[:, axis]) < 1.0) & ((p[:, axis] < 1.5) | (p[:, axis] > far - 1.5))
            size = size[~rim]
            total += float(size.sum())
            straight += float(size[size > _EDGE_LONG * long_side].sum())
    return straight / total if total > 0 else 0.0


def _drawn_lines(rgb: np.ndarray) -> tuple[float, np.ndarray]:
    """描线的粗细（占长边；没有描线是 0）和颜色（OKLab）：暗、而且细到用小圆盘一开运算就没了的部分。"""
    from skimage.morphology import skeletonize

    scale = min(1.0, 1200.0 / max(rgb.shape[:2]))
    if scale < 1.0:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = srgb_to_oklab(rgb.astype(np.float32) / 255.0)
    long_side = max(rgb.shape[:2])
    dark = (lab[..., 0] < _LINE_DARK).astype(np.uint8)
    reach = max(2, int(round(0.5 * _LINE_WIDE * long_side)))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    thin = ((dark > 0) & (cv2.morphologyEx(dark, cv2.MORPH_OPEN, disc) == 0)).astype(np.uint8)
    thin = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0  # 粗的暗块边上一像素的毛边不算
    length = int(np.count_nonzero(skeletonize(thin))) if thin.any() else 0
    if length < _LINE_LONG * math.hypot(*rgb.shape[:2]):
        return 0.0, np.zeros(3)
    return float(np.count_nonzero(thin)) / length / long_side, np.median(lab[thin], axis=0).astype(np.float64)


def pack(style: dict) -> str:
    """画法写成一行字，当参数传：「#7d2d28:42.5,#f29e74:33.4;straight=0.56;line=0」（颜色后面是百分比）。"""
    inks = ",".join(f"{color}:{100.0 * share:.1f}" for color, share in zip(style["inks"], style["shares"]))
    return f"{inks};straight={style['straight']:.2f};line={style['line']:.4f}"


def parse(value) -> dict | None:
    """pack 的反面。只给几种颜色（没有百分比）也行，当成一样多。认不出两种以上颜色返回 None。"""
    text = str(value or "")
    inks: dict[str, float] = {}
    for color, share in re.findall(r"#([0-9a-fA-F]{6})(?::(\d+(?:\.\d+)?))?", text)[: _MOST + 1]:
        inks.setdefault("#" + color.lower(), max(float(share), 0.1) if share else 0.0)
    if len(inks) < 2:
        return None
    if not all(inks.values()):
        inks = dict.fromkeys(inks, 1.0)
    total = sum(inks.values())

    def number(name: str, top: float) -> float:
        found = re.search(name + r"=(\d+(?:\.\d+)?)", text)
        return min(float(found[1]), top) if found else 0.0

    return {"inks": list(inks), "shares": [v / total for v in inks.values()], "straight": number("straight", 1.0), "line": number("line", 0.05)}


def tidy(value) -> str:
    """参数里的画法规整一遍；认不出的变成空。"""
    style = parse(value)
    return pack(style) if style else ""


def active(params: dict) -> bool:
    return bool(params.get("ink_ref"))


def adapt(params: dict, shade: float) -> dict:
    """照参考图画时，别的绘制参数跟着它定。shade：明暗至少重切到这个程度。"""
    style = parse(params["ink_ref"])
    out = {**params, "grade_vivid": 0.0, "grade_ref": "",  # 颜色就用参考图的，不再调
           "gen_shade": max(float(params.get("gen_shade", 0.0)), shade),
           "gen_blade": max(float(params.get("gen_blade", 0.0)), float(np.clip((style["straight"] - _STRAIGHT[0]) / (_STRAIGHT[1] - _STRAIGHT[0]), 0.0, 1.0)))}
    if "sk_flat" in params:  # 墨少、颜色跳，块越少越清楚：柔光多抹一些（关着的还是关着）
        out["sk_flat"] = min(_FLATTER[1], _FLATTER[0] * float(params["sk_flat"]))
    if style["line"] > 0:
        out.update({"line_mode": "outline", "line_color_mode": "black", "line_color": "black", "line_width": 1024.0 * style["line"],
                    "line_gate": 0.0})  # 该描的边（两样东西之间）整圈都描，毛茸茸的、虚的地方也不断开
    return out


def lines(strokes: list[dict], params: dict, size: tuple[int, int]) -> list[dict]:
    """照参考图描的线：用最深的那种墨；内部线只留长的（毛絮、格纹带出来的碎线不要）。"""
    from stage3.edge_routing import _flatten

    inks = parse(params["ink_ref"])["inks"]
    ink = inks[int(_lab(inks)[:, 0].argmin())]
    least = _INNER_LONG * math.hypot(*size)

    def long_enough(stroke: dict) -> bool:
        flat = _flatten(stroke["commands"], 2.0)
        return float(np.hypot(*np.diff(flat, axis=0).T).sum()) >= least

    return [{**stroke, "hex": ink} for stroke in strokes if stroke["paint_tier"] == "primary" or long_enough(stroke)]


# ====================== 派墨 ======================


def _wanted(color: np.ndarray, area: np.ndarray, inks: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """每块该有的明度。一半多按范围：照片最暗到最亮，拉到最深到最浅的墨；其余按排名：从暗到亮数到百分之几，
    就是参考图的墨从深到浅数到百分之几的那种。"""
    order = np.argsort(color[:, 0], kind="stable")
    rank = np.empty(len(area))
    rank[order] = np.cumsum(area[order]) - 0.5 * area[order]
    low, high = np.interp(_RANGE, rank[order], color[order, 0])
    dark, bright = inks[:, 0].min(), inks[:, 0].max()
    spread = dark + (bright - dark) * np.clip((color[:, 0] - low) / max(high - low, 0.1), 0.0, 1.0)
    by = np.argsort(inks[:, 0], kind="stable")
    return (1.0 - _RANK) * spread + _RANK * np.interp(rank, np.cumsum(shares[by]) - 0.5 * shares[by], inks[by, 0])


def _ramp(x, low: float, high: float):
    return np.clip((np.asarray(x) - low) / (high - low), 0.0, 1.0)


def assign(color: np.ndarray, wanted: np.ndarray, area: np.ndarray, saliency: np.ndarray, pairs: np.ndarray, length: np.ndarray,
           apart: np.ndarray, inks: np.ndarray, shares: np.ndarray, hint: np.ndarray | None = None,
           held: np.ndarray | None = None, unit: np.ndarray | None = None, dear: np.ndarray | None = None, deep: bool = False) -> np.ndarray:
    """每块派哪种墨。color：每块在照片上的平均色（OKLab）；wanted：该有的明度（_wanted）；area：占画面多少（和为 1）；pairs：相邻的两块；
    length：共有的边长 ÷ 对角线；apart：是两样东西的把握；hint：[块, 墨] 全图在这块的位置上各种墨占多少（重点区域的窗口才有，
    这时不凑配比：一张脸里本来就只有几种墨）。held：已经定好用第几种墨的块，-1 = 没定。
    unit：每块属于第几组，一组只派一种墨；dear：哪些块是皮肤，更要像自己；deep：找得更细（_search）。"""
    count, kinds = len(area), len(inks)
    if count == 0 or kinds == 1:
        return np.zeros(count, np.int64)
    # ---- 自己：[块, 墨] ----
    chroma, hue = np.hypot(color[:, 1], color[:, 2]), np.arctan2(color[:, 2], color[:, 1])
    ink_chroma, ink_hue = np.hypot(inks[:, 1], inks[:, 2]), np.arctan2(inks[:, 2], inks[:, 1])
    tinted = _ramp(chroma, *_CHROMA)[:, None]
    vivid = np.clip(ink_chroma / _INK_CHROMA, 0.0, 1.0)[None]
    turn = np.cos(hue[:, None] - ink_hue[None])
    warm = (np.cos(hue - math.radians(_WARM)) > 0)[:, None]
    own = _LIGHT * ((wanted[:, None] - inks[None, :, 0]) / _LIGHT_STEP) ** 2
    own += _HUE * tinted * vivid * 0.5 * (1.0 - turn) * np.where(warm, 1.0, 0.5 + 0.5 * _COOL_EASE)
    own += _CROSS * tinted * vivid * np.clip(_CROSS_FROM - turn, 0.0, 1.0) * np.where(warm, 1.0, _COOL_EASE)
    own += _GREY * ((1.0 - tinted) * _ramp(ink_chroma, _INK_CHROMA, 0.15)[None] + tinted * (1.0 - vivid))
    if hint is not None:
        own += _HINT * (hint.sum(axis=1, keepdims=True) - hint)
    odd = own - own.min(axis=1, keepdims=True) > _LEEWAY  # 离自己太远的墨：为了和旁边分开也不许用
    if dear is not None:
        own[dear] = _DEAR * (own[dear] + ((chroma[dear][:, None] - ink_chroma[None]) / _DEAR_VIVID) ** 2)
    if held is not None:
        own[held >= 0] += _HELD * (held[held >= 0][:, None] != np.arange(kinds))
    weight = np.maximum(area, 1e-9) ** _AREA * (0.6 + np.clip(saliency, 0.0, 1.0))
    own *= weight[:, None]
    # ---- 和旁边：[边, 左边的墨, 右边的墨] ----
    a, b = pairs[:, 0], pairs[:, 1]
    step = color[a] - color[b]
    seen = _ramp(np.sqrt(step[:, 0] ** 2 + _SEEN_TINT**2 * (step[:, 1] ** 2 + step[:, 2] ** 2)), *_SEEN)
    clear = np.clip(seen * (0.45 + 0.55 * _ramp(apart, 0.15, 0.6)) + 0.5 * _ramp(apart, 0.5, 0.9) * (seen > 0), 0.0, 1.0)
    clear = clear * (1.0 + _THINGS * _ramp(apart, 0.35, 0.75) * seen)
    far = np.clip(np.linalg.norm(inks[:, None] - inks[None], axis=2) / _APART, 0.0, 1.0)[None]
    rise = (inks[:, None, 0] - inks[None, :, 0])[None]
    flip = np.clip(-rise * np.sign(step[:, 0])[:, None, None] / _ORDER_STEP, 0.0, 1.0)
    meet = (_SPLIT * clear * np.sqrt(length))[:, None, None] * (1.0 - far)  # 该分开的没分开
    edge = (_CALM * np.maximum(1.0 - clear, 0.0))[:, None, None] * far
    edge += (_ORDER * np.minimum(np.abs(step[:, 0]) / _ORDER_STEP, 1.0) * (np.abs(step[:, 0]) > _SEEN[0]))[:, None, None] * flip
    # 同一样东西的亮面和暗面：两种墨的色相要合得来，不许一半红一半蓝
    clash = np.outer(vivid[0], vivid[0]) * np.clip(0.5 - np.cos(ink_hue[:, None] - ink_hue[None]), 0.0, 1.0)
    edge += (_FAMILY * (1.0 - _ramp(apart, 0.2, 0.5)))[:, None, None] * clash[None]
    edge = edge * np.sqrt(length)[:, None, None] + meet
    # ---- 颜色差不多的一起 ----
    scale = np.array([1.0, _SEEN_TINT, _SEEN_TINT])
    kin = np.exp(-((np.linalg.norm((color[:, None] - color[None]) * scale, axis=2) / _KIN) ** 2)) * weight[None]
    np.fill_diagonal(kin, 0.0)
    kin[kin < 0.05 * weight[None]] = 0.0
    around = kin.sum(axis=1)
    bond = (_SAME * weight * np.minimum(1.0, around / weight) / np.maximum(around, 1e-9))[:, None] * kin
    bond = bond + bond.T
    close, shares, part = kin > 0.5 * weight[None], shares / shares.sum(), _PART if hint is None else 0.0
    if unit is None:
        return _search(own, odd, a, b, edge, meet, clear, bond, close, area, shares, part) if deep \
            else _solve(own, odd, a, b, edge, meet, clear, far[0], bond, close, weight, area, shares, part)
    # ---- 一组只派一种墨：各块的代价加起来，和谁挨着也加起来 ----
    member = np.zeros((int(unit.max()) + 1, count))
    member[unit, np.arange(count)] = 1.0
    own, weight, area, bond = member @ own, member @ weight, member @ area, member @ bond @ member.T
    np.fill_diagonal(bond, 0.0)
    u, v = unit[a], unit[b]
    edge = np.where((u > v)[:, None, None], edge.transpose(0, 2, 1), edge)
    keys, at = np.unique(np.stack([np.minimum(u, v), np.maximum(u, v)], axis=1)[u != v], axis=0, return_inverse=True)
    joint = np.zeros((len(keys), len(a)))
    joint[at.ravel(), np.flatnonzero(u != v)] = 1.0
    clear = joint @ (clear * np.sqrt(length)) / np.maximum(joint @ np.sqrt(length), 1e-12)
    odd = (own - own.min(axis=1, keepdims=True)) / weight[:, None] > _LEEWAY
    close = member @ close @ member.T > 0.5 * np.outer(member.sum(axis=1), member.sum(axis=1))
    edge, meet = (np.einsum("ij,jkl->ikl", joint, item) for item in (edge, meet))
    if deep:
        return _search(own, odd, keys[:, 0], keys[:, 1], edge, meet, clear, bond, close, area, shares, part)[unit]
    return _solve(own, odd, keys[:, 0], keys[:, 1], edge, meet, clear, far[0], bond, close, weight, area, shares, part)[unit]


def _solve(own, odd, a, b, edge, meet, clear, far, bond, close, weight, area, shares, part) -> np.ndarray:
    """逐块换到最省的墨，换到不能再省；颜色差不多的一群也一起换换看。从几个起点各做一次，取最省的。
    最后盯着还撞色的：分得清的两块派成了同一种（或很像的）墨，这条边的代价一遍遍加上去再换，直到分开或者加够次数。"""
    count, kinds = own.shape
    order = np.argsort(-weight, kind="stable")
    row = np.arange(len(a))
    both = np.stack([edge, edge.transpose(0, 2, 1)])  # [我在哪一头, 边, 我的墨, 对方的墨]
    touch: list[tuple[list[int], list[int], list[int]]] = [([], [], []) for _ in range(count)]
    for k, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
        for me, other, side in ((x, y, 0), (y, x, 1)):
            for box, value in zip(touch[me], (side, k, other)):
                box.append(value)
    around = [tuple(np.array(v, np.int64) for v in item) for item in touch]
    herds, free = [], np.ones(count, bool)
    for r in order:
        if free[r]:
            herd = np.flatnonzero(free & (close[r] | (np.arange(count) == r)))
            free[herd] = False
            if len(herd) > 1:
                herds.append(herd)
    apart = bond.sum(axis=1)

    def total(pick: np.ndarray, cost: np.ndarray) -> float:
        return float(cost[np.arange(count), pick].sum() + edge[row, pick[a], pick[b]].sum() + 0.5 * (bond * (pick[:, None] != pick[None])).sum())

    def settle(pick: np.ndarray, cost: np.ndarray) -> np.ndarray:
        for _ in range(_ROUNDS):
            moved = False
            with_me = bond @ (pick[:, None] == np.arange(kinds)[None]).astype(np.float64)  # 颜色差不多的里面，用每种墨的有多少
            for r in order:
                side, k, other = around[r]
                price = cost[r] + apart[r] - with_me[r]
                if len(k):
                    price = price + both[side, k, :, pick[other]].sum(axis=0)
                best = int(price.argmin())
                if price[best] < price[pick[r]] - 1e-9:
                    with_me[:, pick[r]] -= bond[:, r]
                    with_me[:, best] += bond[:, r]
                    pick[r] = best
                    moved = True
            now = total(pick, cost)
            for herd in herds:
                before, best = pick[herd].copy(), None
                for ink in range(kinds):
                    pick[herd] = ink
                    price = total(pick, cost)
                    if price < now - 1e-9:
                        now, best = price, ink
                pick[herd] = before if best is None else best
                moved |= best is not None
            if not moved:
                break
        return pick

    def excess(pick: np.ndarray) -> np.ndarray:
        used = np.bincount(pick, area, kinds)
        return np.log((used + _PART_LEAST) / (shares + _PART_LEAST))

    noise = np.random.default_rng(0)
    found = None
    for start in range(_STARTS):
        pick = settle((own if start == 0 else own * (1.0 + 2.0 * noise.random(own.shape))).argmin(axis=1), own)
        # 用多了的墨加价、用少了的减价，几遍下来配比就靠过去了
        price = np.zeros(kinds)
        for _ in range(_BALANCE if part > 0 else 0):
            price = np.clip(price + 0.5 * excess(pick), -3.0, 3.0)
            pick = settle(pick, own + part * price[None] * weight[:, None])
        value = total(pick, own) + 2.0 * part * float((np.bincount(pick, area, kinds) * excess(pick)).sum())
        if found is None or value < found[0] - 1e-9:
            found = (value, pick.copy())
    pick = found[1]
    price = part * np.clip(excess(pick), -3.0, 3.0)[None] * weight[:, None] + 1e3 * odd
    price[np.arange(count), pick] -= 1e3 * odd[np.arange(count), pick]
    for _ in range(_INSIST):
        stuck = (clear >= _CLEAR) & (far[pick[a], pick[b]] < 0.5)
        if not stuck.any():
            break
        edge = edge + _PRESS * stuck[:, None, None] * meet
        both = np.stack([edge, edge.transpose(0, 2, 1)])
        pick = settle(pick, own + price)
    return pick


def _search(own, odd, a, b, edge, meet, clear, bond, close, area, shares, part) -> np.ndarray:
    """找得更细的派法，扁平时用：块又大又少，一块块换容易卡住（白的星星和背景都成了白的，谁单独换都更贵）。
    账和 _solve 一样：自己像不像、和旁边分不分得开、差不多的颜色一不一样、配比。先不管撞色找一遍；再把分得清的边一起加重，整个重找，
    这一遍里离自己太远的墨不许新用。"""
    count, kinds = own.shape
    row, every = np.arange(len(a)), np.arange(count)
    out: list[list[tuple[int, int, int]]] = [[] for _ in range(count)]  # 每块有哪些边：[(第几条, 对方, 我是不是左边)]
    for k, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
        out[x].append((k, y, 1))
        out[y].append((k, x, 0))
    tied, order, free = bond[a, b][:, None, None], np.argsort(-area, kind="stable"), np.ones(count, bool)
    kicked = [np.array([r]) for r in order[:_KICKED]]  # 轮流顶一顶的：最大的几块，和颜色差不多的每一群（一群要一起动才动得了）
    for r in order:
        if free[r]:
            herd = np.flatnonzero(free & (close[r] | (every == r)))
            free[herd] = False
            if len(herd) > 1:
                kicked.append(herd)
    same = np.eye(kinds, dtype=bool)[None]

    def load(used: np.ndarray) -> np.ndarray:
        return 2.0 * part * used * np.log((used + _PART_LEAST) / (shares + _PART_LEAST))

    def total(pick: np.ndarray, cost: np.ndarray, edge: np.ndarray) -> float:
        return float(cost[every, pick].sum() + edge[row, pick[a], pick[b]].sum() + 0.5 * (bond * (pick[:, None] != pick[None])).sum()
                     + load(np.bincount(pick, area, kinds)).sum())

    def settle(pick: np.ndarray, cost: np.ndarray, edge: np.ndarray, held: np.ndarray | None = None) -> np.ndarray:
        """哪一步省得最多就先换哪一步：换一块，或者挨着的两块一起换，直到没有可省的。held：这几块不许动。"""
        pick = pick.copy()
        price = cost + bond.sum(axis=1)[:, None] - bond @ (pick[:, None] == np.arange(kinds)[None]).astype(np.float64)
        np.add.at(price, a, edge[row, :, pick[b]])
        np.add.at(price, b, edge[row, pick[a], :])
        used = np.bincount(pick, area, kinds)

        def change(r: int, ink: int) -> None:
            old = int(pick[r])
            for k, mate, left in out[r]:
                price[mate] += edge[k, ink] - edge[k, old] if left else edge[k, :, ink] - edge[k, :, old]
            price[:, old] += bond[:, r]
            price[:, ink] -= bond[:, r]
            used[old] -= area[r]
            used[ink] += area[r]
            pick[r] = ink

        for _ in range(_STEPS):
            now = load(used)
            fill = load(used[None] + area[:, None]) - now[None]  # 这种墨多用这一块、少用这一块，配比的账各差多少
            leave = load(np.maximum(used[pick] - area, 0.0)[:, None].repeat(kinds, 1))[every, pick] - now[pick]
            full = price + fill
            full[every, pick] = price[every, pick] - leave
            gain = (full[every, pick])[:, None] - full
            if held is not None:
                gain[held] = 0.0
            r, ink = np.unravel_index(int(gain.argmax()), gain.shape)
            if gain[r, ink] > 1e-9:
                change(int(r), int(ink))
                continue
            if not len(a):
                break
            left = full[a] - edge[row, :, pick[b]]
            right = full[b] - edge[row, pick[a], :]
            joint = left[:, :, None] + right[:, None, :] + edge
            joint += tied * (~same * 1.0 - (np.arange(kinds)[None, :, None] != pick[b][:, None, None]) - (np.arange(kinds)[None, None, :] != pick[a][:, None, None]))
            gain = joint[row, pick[a], pick[b]][:, None, None] - joint
            if held is not None:
                gain[np.isin(a, held) | np.isin(b, held)] = 0.0
            m, i, j = np.unravel_index(int(gain.argmax()), gain.shape)
            if gain[m, i, j] <= 1e-9:
                break
            x, y, was = int(a[m]), int(b[m]), (int(pick[a[m]]), int(pick[b[m]]))
            before = total(pick, cost, edge)
            change(x, int(i))
            change(y, int(j))
            if total(pick, cost, edge) >= before - 1e-9:  # 两块一起动，配比的账不是简单相加：真省了才算数
                change(x, was[0])
                change(y, was[1])
                break
        return pick

    def hunt(pick: np.ndarray, cost: np.ndarray, edge: np.ndarray) -> np.ndarray:
        """把大块、同色的一群轮流顶到别的墨上，旁边的跟着换好，再放开；更省就从那里接着找。"""
        pick = settle(pick, cost, edge)
        best = total(pick, cost, edge)
        for _ in range(_TURNS):
            again = False
            for some in kicked:
                for ink in range(kinds):
                    if (pick[some] == ink).all() or (cost[some, ink] > 0.5 * _HELD).all():  # 不许用的不用试
                        continue
                    trial = pick.copy()
                    trial[some] = ink
                    trial = settle(settle(trial, cost, edge, some), cost, edge)
                    value = total(trial, cost, edge)
                    if value < best - 1e-9:
                        pick, best, again = trial, value, True
            if not again:
                break
        return pick

    pick = hunt(own.argmin(axis=1), own, edge)
    fair = own + _HELD * odd
    fair[every, pick] = own[every, pick]
    firm = edge + _FIRM * (clear >= _CLEAR)[:, None, None] * meet
    return min((hunt(start, fair, firm) for start in (pick, fair.argmin(axis=1))), key=lambda found: total(found, fair, firm))


# ====================== 接进绘制层 ======================


def repaint(designed: dict, source: dict, lab: np.ndarray, params: dict,
            around: tuple[np.ndarray, tuple[np.ndarray, np.ndarray]] | None = None) -> dict:
    """designed：配好色、整理过的分区；source：配色前的分区（是不是两样东西的把握记在它的边界上）；lab：去纹理的工作图。
    around：重点区域的窗口用——(全图在每个像素上用的是第几种墨，-1 = 不知道；全图的明暗对应；全图皮肤的各个色样派的墨)，同一样东西在窗口内外画得一样。
    颜色收拢过、画面里有皮肤的（见 swatches.py）派两遍：先一个色样一种墨，只为定下皮肤的，脸、手、腿还是一套；再让别的东西一块一块地挑
    （抹平过柔光的，同一样东西里同一个色样的算一块）。
    返回每块换成参考图的墨、同墨相邻已经并好的分区；ink_tone 是这张图的明暗对应（照片上的明度 → 该有的明度），ink_of 是皮肤的各个色样派的墨。"""
    from skimage.measure import label as label_parts

    from stage3.focus import palette_shares

    style = parse(params["ink_ref"])
    inks, shares = _lab(style["inks"]), np.asarray(style["shares"], np.float64)
    old = np.asarray(source["labels"])
    labels = label_parts(np.asarray(designed["labels"]), connectivity=1, background=-1) - 1  # 同一个编号可能分在几处，各算各的
    count = int(labels.max()) + 1
    flat = labels.ravel()
    area = np.bincount(flat, minlength=count).astype(np.float64)
    lab = np.asarray(lab, np.float32)
    if lab.shape[:2] != labels.shape:
        lab = cv2.resize(lab, labels.shape[::-1], interpolation=cv2.INTER_AREA)

    def mean(image: np.ndarray) -> np.ndarray:
        return np.bincount(flat, weights=image.ravel(), minlength=count) / area

    color = np.stack([mean(lab[..., k]) for k in range(3)], axis=1)
    pairs, length, records = _borders(labels, old, source)
    if around is None:
        hint, wanted = None, _wanted(color, area / area.sum(), inks, shares)
        order = np.argsort(color[:, 0], kind="stable")
        tone = (color[order, 0], wanted[order])
    else:
        used, tone, *skins = around
        known = used.ravel() >= 0
        hint = np.zeros((count, len(inks)))
        np.add.at(hint, (flat[known], used.ravel()[known]), 1.0)
        hint /= area[:, None]
        wanted = np.interp(color[:, 0], *tone)
    given = (color, wanted, area / area.sum(), mean(np.asarray(source["saliency"], np.float32)[old]), pairs,
             length / math.hypot(*labels.shape), np.array([item["apart"] for item in records]), inks, shares, hint)
    held, unit, ink_of = None, None, dict(skins[0]) if around is not None and skins else {}
    smooth = "own" in designed and bool(designed["book"].get("flat"))  # 抹平过柔光的（见 swatches.py）
    if "own" in designed:
        whole = np.empty(count, np.int64)
        whole[flat] = np.asarray(designed["labels"]).ravel()
        names = np.array([designed["hex"][k] for k in whole])
        skin = np.isin(names, designed["book"]["dear"])
        if around is None and skin.any():
            first = assign(*given, unit=np.unique(names, return_inverse=True)[1].ravel(), dear=skin, deep=smooth)
            ink_of = dict(zip(names[skin].tolist(), first[skin].tolist()))
        held = np.array([ink_of.get(name, -1) for name in names.tolist()])
        if smooth:  # 扁平：同一样东西里同一个色样的，隔开了也是一种墨（椅背和椅座之间的墙）
            whose = np.asarray(designed["thing"])[whole]
            unit = np.unique([f"{k} {name}" for k, name in zip(whose.tolist(), names.tolist())], return_inverse=True)[1].ravel()
    pick = assign(*given, held, unit, deep=smooth)
    # 同墨相邻的并成一块；照草稿画的（见 sketch.py）只在同一样东西里并，一样东西还是一个图层
    thing = None if designed.get("thing") is None else np.asarray(designed["thing"])[np.asarray(designed["labels"])]
    final = label_parts(pick[labels] if thing is None else thing * len(inks) + pick[labels], connectivity=1, background=-1) - 1
    total = int(final.max()) + 1
    home = np.empty(count, np.int64)
    home[flat] = final.ravel()
    ink = np.empty(total, np.int64)
    ink[home] = pick
    size = np.bincount(final.ravel(), minlength=total).astype(np.float64)
    hexes = [style["inks"][k] for k in ink]

    def pooled(values: np.ndarray) -> np.ndarray:
        return np.bincount(home, weights=area * values, minlength=total) / size

    regions = [{"id": k, "kind": "material", "material": k, "shade_level": 0, "layer": "base", "parent": -1, "detail_level": 0,
                "area": float(size[k]), "lab": [round(float(v), 4) for v in inks[ink[k]]], "hex": hexes[k]} for k in range(total)]
    _pairs, _length, records = _borders(final, old, source)
    for item in records:  # 描不描线看是不是两样东西：明暗之间不描
        item["type"] = "material" if item["apart"] >= _OUTER or item["apart"] >= _OUTER_SEEN and item["support"] >= 0.5 else "shadow"
    fill = inks[ink].astype(np.float32)
    if thing is not None:
        whose = np.empty(total, np.int64)
        whose[final.ravel()] = thing.ravel()
        designed = {**designed, "thing": whose}
    return {**designed, "labels": final.astype(np.int32), "fill": fill, "mean": np.stack([pooled(color[:, k]) for k in range(3)], axis=1).astype(np.float32),
            "area": size, "saliency": pooled(mean(np.asarray(source["saliency"], np.float32)[old])).astype(np.float32),
            "chroma": np.hypot(fill[:, 1], fill[:, 2]).astype(np.float32), "hex": hexes, "palette": palette_shares(hexes, size),
            "region_count": total, "ink_tone": tone, "ink_of": ink_of, "extraction": designed.get("extraction") and {**designed["extraction"], "regions": regions, "boundaries": records}}


def _borders(labels: np.ndarray, old: np.ndarray, source: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """相邻的每对块：(编号, 边长, 边界记录)。记录按落在这条边上的旧边界（source 里的）逐像素合起来；重切出来的新边没有旧记录，算同一样东西里的明暗。"""
    known = {(min(int(item["a"]), int(item["b"])), max(int(item["a"]), int(item["b"]))): item 
             for item in (source.get("extraction") or {}).get("boundaries", [])}
    count, span = int(labels.max()) + 1, int(old.max()) + 1
    pair, before = [], []
    for at, to in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        x, y, u, v = labels[at], labels[to], old[at], old[to]
        m = x != y
        pair.append(np.minimum(x[m], y[m]).astype(np.int64) * count + np.maximum(x[m], y[m]))
        before.append(np.minimum(u[m], v[m]).astype(np.int64) * span + np.maximum(u[m], v[m]))
    pair, before = np.concatenate(pair), np.concatenate(before)
    keys, pixels = np.unique(np.stack([pair, before], axis=1), axis=0, return_counts=True)
    out: dict[int, dict] = {}
    for (key, was), n in zip(keys.tolist(), pixels.tolist()):
        item = out.setdefault(key, {"a": key // count, "b": key % count, "type": "shadow", "length": 0.0, "lined": False,
                                    "edge_px": 0.0, "supported_px": 0.0, "apart_px": 0.0})
        p, q = divmod(was, span)
        note = known.get((p, q)) if p != q else None
        item["length"] += n
        item["edge_px"] += n
        item["supported_px"] += n * float((note or {}).get("support", 0.0))
        item["apart_px"] += n * (float(note.get("apart", 0.3)) if note else 0.1 if p == q else 0.3)
        if note is not None and note["type"] == "material":
            item["type"] = "material"
        item["lined"] |= note is not None and bool(note.get("lined")) and n > 8
    records = []
    for item in out.values():
        item["support"] = round(item["supported_px"] / item["edge_px"], 4)
        item["apart"] = round(item["apart_px"] / item["edge_px"], 4)
        records.append(item)
    pairs = np.array([[item["a"], item["b"]] for item in records], np.int64).reshape(-1, 2)
    return pairs, np.array([item["length"] for item in records]) * math.pi / 4.0, records

"""配色（S-15，绘制层，纯算法）：分好块之后、画轮廓之前，把整幅画的颜色和明暗重新设计一遍。块怎么分的不动，所以不会丢东西。

为什么要有这一步：把上一版的成品和好的扁平插画并排量，轮廓的总长几乎一样（0.080 对 0.085），差的是颜色——最亮处的明度 0.82 对 0.95，
彩度 0.10 对 0.15，挨着的两块拉得开的 40% 对 57%。照片取平均的颜色又灰又闷，这是拍照的光，不是插画的颜色。
只换颜色、不换形状，就补上了大半差距（见 docs/research/scheme.md）。

照画插画的人配色的次序来：
1. 认料（_stuffs）。一样东西里只差受光的两块，亮的是底色，暗的是它的影子；颜色一样的几样东西、画面里的皮肤各用一套。下面只给底色挑颜色，
   影子一律比底色深一档，偏冷一点。
2. 拉开明暗（_tone）。最亮的接近纸白，最暗的接近墨黑，中间的顺着排：很多照片从头到尾只占中间一截。
3. 定色系和浓淡（_ink）。每个色系在每个明度上有一种事先定好的墨：浅的淡、中间的浓、深的偏冷。说不清是什么颜色的灰背景给一种环境色，
   和主体对着来；主体上灰的仍是灰的；发黄发橄榄的淡色当米白，不提成土黄。本来就鲜艳的不动它的明暗，也不许变灰。
4. 主体从背景里站出来。看主体贴着背景的那一圈是深是浅，背景就往反方向让。
5. 一起挑档位（_choose）。每种底料十档明度挑一档：离它该在的明度越近越好，照片上分得清、又挨着的两样要拉得开，谁亮谁暗不许颠倒。
   几十种料一起定：从六个起点出发，每次换省得最多的那一个，直到换谁都不更好。
6. 收成几种墨（_inks）。差不多的并成一种，总数不超过上限；同一样东西里同色又挨着的并成一块（repaint）。

皮肤另有规矩：明度跟着照片，只许动一点点，深色皮肤不会被画浅。"""

from __future__ import annotations

import re

import cv2
import numpy as np

from color_space import srgb_to_oklab
from stage3 import swatches
from stage3.grade import _hex, _lab, _polar, _shown, _step, _turn

# scheme 重新配色的程度：0 关闭（逐位不变），1 全用新配的，中间按比例掺
SCHEME_DEFAULTS = {"scheme": 0.0}
SCHEME_RANGES = {"scheme": (0.0, 1.0)}

_SIDE = 640  # 数面积、看谁挨着谁时的长边
_FEATURE = re.compile(r"(?:^|-)脸-(?!\d+$)")  # 五官：脸-眼睛、脸-嘴唇……
_FAR, _RIM = (0.32, 0.02), 0.10  # 背景：不显眼（显著度低于前者），又占了画布两条边，或者占一条边、面积过画面的后者；占到一条边的 _RIM 才算
_LEAD = 0.4  # 一样东西里哪块算皮肤的样板：不小于最大那块的这么多倍，取最亮的
_SHARED = 0.10  # 和认出来的皮肤同一个颜色的也是皮肤（没写名字的手、脖子），只要认出来的占到这种颜色的这么多
_EVEN, _WIDE = 0.05, 0.25  # 整张图的明暗差不到前者的不拉，到后者的全拉
# 每个色系最好看的那一档（色相、明度、彩度）：红在明度 0.61 最浓，黄要亮得多。往浅往深怎么变见 _ink
_FAMILY = np.array([[-5, 0.63, 0.19], [10, 0.62, 0.20], [27, 0.61, 0.215], [40, 0.67, 0.20], [55, 0.74, 0.17], [72, 0.80, 0.155], [92, 0.87, 0.16],
                    [115, 0.76, 0.155], [140, 0.63, 0.15], [160, 0.62, 0.13], [185, 0.66, 0.11], [215, 0.68, 0.115], [240, 0.62, 0.15],
                    [262, 0.53, 0.20], [280, 0.46, 0.19], [305, 0.52, 0.17], [335, 0.60, 0.19], [355, 0.63, 0.19]])
_LEVELS = np.array([0.18, 0.27, 0.36, 0.45, 0.54, 0.63, 0.72, 0.81, 0.90, 0.965])  # 十档明度
_COOL, _WARM = 12.0, 12.0  # 深的往冷转、浅的往暖转，最多这么多度
_FLESH = 0.115  # 皮肤最浓到这么多

# ---- 认料 ----
_PAIR, _PAIR_TINT, _PAIR_GREY = 0.27, 0.065, 0.05  # 底色和影子：明度最多差这么多，色味除以明度之后最多差这么多（后者是灰的）
_GLINT, _BIT = 0.40, 0.10  # 亮的一块不到暗的这么大：是高光、浪花，不是底色；暗的一块不到亮的这么大：不值得另算一档
_ALIKE, _ALIKE_OWN, _VERY = 0.05, 0.03, 0.012  # 隔开的两样东西、同一样东西里、挨着的两样东西，颜色差不到这么多就是同一种料
_TOUCHING = 0.08  # 共有的边占到小的那块周长的这么多，才算挨着
_FLESH_ALIKE, _FLESH_SHADE = 0.09, 0.06  # 两处皮肤差不到前者是一套；暗过后者的一处是影子
_TOE = 0.30  # 暗处的深浅差压小：黑衣服上的反光不算另一种料

# ---- 明暗、色系 ----
_WHITE, _BLACK, _MIDDLE, _TO_MIDDLE, _STRETCH = 0.965, 0.17, 0.56, 0.45, 2.0  # 最亮、最暗、中间拉到哪；中间拉几成；最多拉长几倍
_FULL, _FULL_BACK = 0.42, 1.6  # 彩度有色系墨的这么多，就画成最浓的；背景更容易画浓
_ENV, _ENV_CHROMA, _GREY = 0.45, 0.07, 0.028  # 灰背景（彩度不到 _GREY）的环境色：浓到几成、彩度上限
_AIR = 0.006  # 灰背景平均的色味有这么多，才信它自己偏什么颜色；不然和主体对着来
_VIVID = (0.35, 0.75)  # 彩度占色系墨的几成算鲜艳（前者以下不算，后者以上全算）
_BROAD = (0.45, 0.12)  # 大块的不那么浓：背景、主体各减这么多（占画面三成以上时）
_PLAIN = (1.9, 0.022, 0.10)  # 主体的彩度最多到原来的几倍加多少；本来就有颜色的（彩度过 0.045）再放宽这么多
_CUSP = 0.45  # 往色系最好看的明度靠几成
_BEHIND = 0.26  # 背景和主体的轮廓至少差这么多明度

# ---- 挑档位 ----
_OWN, _DENSE, _GAIN = 1.0, 0.7, 1.25  # 离该在的明度、浓淡多远的分量；浓淡（彩度除以明度）比照片高这么多倍
_APART, _WANT, _WANT_OWN = 9.0, 0.27, 0.18  # 拉开的分量；两样东西、一样东西里的两种料，颜色想差这么多
_LEAST = 0.10  # 挨着的两样东西至少差这么多
_ORDER = 2.0  # 明暗颠倒的代价
_STARTS = 6
_SAME_INK = 0.055  # 差不到这么多的两种颜色，用同一种墨
_DROP = 0.15  # 影子比底色深这么多


def active(params: dict) -> bool:
    """开了，又没有照参考图来（那时颜色听参考图的）。"""
    return float(params.get("scheme", 0.0)) > 0 and not params.get("ink_ref") and not params.get("grade_ref")


# ====================== 墨 ======================


def _family(hue: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """这个色系最好看的明度和彩度。"""
    turn = np.asarray(hue, np.float64) % 360.0
    turn = np.where(turn > 355.0, turn - 360.0, turn)
    return np.interp(turn, _FAMILY[:, 0], _FAMILY[:, 1]), np.interp(turn, _FAMILY[:, 0], _FAMILY[:, 2])


def _ink(light, hue: np.ndarray, strength: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """色系 hue 在明度 light 上的墨（OKLab）。strength：多浓，1 是这一档定好的彩度，0 是灰（亮的带一点暖，暗的带一点冷）。"""
    hue = np.asarray(hue, np.float64)
    light = np.broadcast_to(np.asarray(light, np.float64), hue.shape)
    best, chroma = _family(hue)
    chroma = np.where(skin, np.minimum(chroma, _FLESH), chroma)
    up, down = np.clip((light - best) / (0.985 - best), 0.0, 1.0), np.clip((best - light) / (best - 0.10), 0.0, 1.0)
    chroma = chroma * np.where(light >= best, (1.0 - up) ** 0.85, 1.0 - 0.72 * down**1.5) * strength
    off = np.clip((light - best) / 0.3, -1.0, 1.0)
    red = (hue % 360.0 < 60.0) | (hue % 360.0 > 330.0)  # 红的深了是酒红，不是紫
    turned = np.radians(hue + _COOL * np.maximum(-off, 0.0) * np.sin(np.radians(275.0 - hue)) * np.where(red, 0.4, 1.0)
                        + _WARM * np.maximum(off, 0.0) * np.sin(np.radians(88.0 - hue)))
    grey = np.clip(1.0 - 4.0 * strength, 0.0, 1.0) * (0.014 * np.clip((light - 0.7) / 0.2, 0.0, 1.0) - 0.022 * np.clip((0.42 - light) / 0.2, 0.0, 1.0))
    return np.stack([light, chroma * np.cos(turned), chroma * np.sin(turned) + grey], axis=-1)


def _bound(lab: np.ndarray, least: np.ndarray, most: np.ndarray) -> np.ndarray:
    """彩度收在 least 和 most 之间，明度、色相不动。"""
    chroma = np.maximum(np.hypot(lab[..., 1], lab[..., 2]), 1e-4)
    scale = np.clip(chroma, np.minimum(least, most), most) / chroma
    return np.concatenate([lab[..., :1], lab[..., 1:] * scale[..., None]], axis=-1)


def _toe(lab: np.ndarray) -> np.ndarray:
    out = np.array(lab, np.float64)
    out[..., 0] = np.cbrt(np.maximum(out[..., 0], 0.0) ** 3 + _TOE**3)
    return out


def _tone(light: np.ndarray, area: np.ndarray) -> np.ndarray:
    """明暗整体拉开：一条单调的曲线，两头拉到纸白和墨黑，中间往中间靠一点。"""
    order = np.argsort(light, kind="stable")
    share = np.cumsum(area[order]) / area.sum()
    low, middle, high = (float(light[order][min(int(np.searchsorted(share, at)), len(light) - 1)]) for at in (0.03, 0.5, 0.97))
    span = max(high - low, 0.05)
    top = min(max(_WHITE, high), low + (high - low) * _STRETCH + 0.05)
    bottom = min(_BLACK, low) if low < 0.30 else low - 0.06  # 本来就没有暗部的，不硬造
    x = np.clip((light - low) / span, -0.3, 1.3)
    here = float(np.clip((middle - low) / span, 0.08, 0.92))
    goal = float(np.clip((_MIDDLE - bottom) / (top - bottom), 0.1, 0.9))
    bend = float(np.clip(np.log(here + _TO_MIDDLE * (goal - here)) / np.log(here), 0.6, 1.5))
    whole = float(np.clip((high - low - _EVEN) / (_WIDE - _EVEN), 0.0, 1.0))  # 一片雾、一面墙：没有明暗可拉
    return light + whole * (bottom + (top - bottom) * np.sign(x) * np.abs(x) ** bend - light)


# ====================== 认料 ======================


def _stuffs(color: np.ndarray, area: np.ndarray, own: np.ndarray, back: np.ndarray, skin: np.ndarray, alone: np.ndarray, meet: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每块用哪一块的底色、是不是影子。own：属于哪样东西；back：是不是背景；alone：五官，不和别的并；meet：两两挨着的边长。"""
    count = len(color)
    base, dark = np.arange(count), np.zeros(count, bool)
    light, chroma, _hue = _polar(color)
    tint = color[:, 1:] / np.maximum(light, 0.15)[:, None]
    for thing in np.unique(own):
        mine = sorted(np.flatnonzero((own == thing) & ~alone).tolist(), key=lambda k: -light[k])
        for at, k in enumerate(mine):
            if dark[k] or base[k] != k:
                continue
            for j in mine[at + 1 :]:
                if dark[j] or base[j] != j:
                    continue
                loose = _PAIR_TINT if max(chroma[k], chroma[j]) > 0.03 else _PAIR_GREY
                if light[k] - light[j] >= _PAIR or np.hypot(*(tint[k] - tint[j])) >= loose:
                    continue
                if area[k] < _GLINT * area[j]:  # 高光：归到底色
                    base[k] = j
                    break
                base[j], dark[j] = k, area[j] > _BIT * area[k]
    for k in range(count):  # 归到的那一块自己又归了别人
        while base[base[k]] != base[k]:
            dark[k] |= dark[base[k]]
            base[k] = base[base[k]]
    order = np.argsort(-area, kind="stable").tolist()
    seen, plain = _toe(color) * [0.9, 1.9, 1.9], [k for k in order if base[k] == k and not alone[k] and not skin[k]]
    around = np.maximum(meet.sum(axis=1), 1.0)
    for at, k in enumerate(plain):
        for j in plain[:at]:
            if base[j] != j or back[j] != back[k]:
                continue
            touching = meet[np.ix_(base == k, base == j)].sum() > _TOUCHING * min(around[base == k].sum(), around[base == j].sum())
            if np.linalg.norm(seen[k] - seen[j]) < (_ALIKE_OWN if own[k] == own[j] else _VERY if touching else _ALIKE):
                base[base == k] = j
                break
    flesh = [k for k in order if skin[k] and base[k] == k and not alone[k]]
    for at, k in enumerate(flesh):
        for j in flesh[:at]:
            if base[j] == j and np.linalg.norm((color[k] - color[j]) * [0.4, 1.4, 1.4]) < _FLESH_ALIKE:
                dark[base == k] |= light[j] - light[k] > _FLESH_SHADE
                base[base == k] = j
                break
    return base, dark


# ====================== 挑颜色 ======================


def _choose(color, area, meet, clear, own, back, skin) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """给每种底料挑颜色。meet、clear：两两挨着的边长、其中照片上分得清的。返回 (明度, 色相, 浓淡, 彩度下限, 彩度上限)。"""
    count, lines = len(color), np.arange(len(color))
    light, chroma, hue = _polar(color)
    share = area / area.sum()
    grey_picture = float(area[chroma < 0.04].sum()) > 0.97 * area.sum()  # 黑白照片：不染色
    best, full = _family(hue)
    vivid = _step(chroma / np.maximum(full, 0.05), *_VIVID)
    want = _tone(light, area)
    want = want + 0.7 * vivid * (light - want)
    here = _ink(light, hue, np.ones(count), skin)
    strength = np.clip(np.where(back, _FULL_BACK, 1.0) * chroma / np.maximum(_FULL * np.hypot(here[:, 1], here[:, 2]), 1e-3), 0.0, 1.0)
    muddy = np.exp(-((_turn(96.0, hue) / 26.0) ** 2))
    strength = strength * (1.0 - 0.75 * muddy * np.clip((0.075 - chroma) / 0.04, 0.0, 1.0))
    hue = hue - np.where(light < 0.62, 22.0, 6.0) * np.exp(-((_turn(92.0, hue) / 16.0) ** 2))  # 暗的黄会发绿发橄榄：往棕里转
    strength = np.zeros(count) if grey_picture else np.where(strength < 0.15, 0.0, strength)
    front, plain = ~back, back & (chroma < _GREY)
    dull = (1.0 - float((vivid * area)[back].sum() / area[back].sum())) ** 2 if back.any() else 1.0  # 背景本来就鲜艳：下面两步不动它
    if plain.any() and not grey_picture:
        air = _air(color, chroma, area, plain, front)
        if air is not None:
            hue = np.where(plain, air, hue)
            strength = np.where(plain, np.maximum(strength, _ENV * np.clip((0.90 - light) / 0.12, 0.0, 1.0) * dull), strength)
    if back.any() and front.any():
        rim = clear[np.ix_(back, front)].sum(axis=0)
        if rim.sum() > 0:
            edge, behind = float((rim * want[front]).sum() / rim.sum()), float(np.average(want[back], weights=area[back]))
            gap = behind - edge
            if abs(gap) < _BEHIND:
                lighter, darker = edge + _BEHIND, edge - _BEHIND
                goal = lighter if (gap > -0.04 and lighter < 0.97) or darker < 0.16 else darker
                want = np.where(back, want + np.clip(goal - behind, -0.35, 0.35) * np.clip(1.0 - np.abs(want - behind) / 0.45, 0.3, 1.0) * (1.0 - vivid) * dull, want)
    want = want + _CUSP * (1.0 - 0.8 * vivid) * strength * np.clip(1.0 - np.abs(want - best) / 0.28, 0.0, 1.0) * (best - want)
    want = np.where(skin, np.clip(light + np.clip(want - light, -0.05, 0.07), 0.16, 0.86), want)
    strength = strength * (1.0 - np.where(back, *_BROAD) * np.clip((share - 0.04) / 0.30, 0.0, 1.0) * (1.0 - vivid))
    near = np.clip(1.0 - np.abs(_LEVELS[None] - light[:, None]) / 0.5, 0.4, 1.0)
    least = np.minimum(chroma[:, None] * near, 0.24) * vivid[:, None]
    most = np.where(plain, _ENV_CHROMA, _PLAIN[0] * chroma + _PLAIN[1] + _PLAIN[2] * _step(chroma, 0.045, 0.075))
    inks = _bound(np.stack([_ink(level, hue, strength, skin) for level in _LEVELS], axis=1), least, np.broadcast_to(most[:, None], least.shape))
    dense = np.where(strength > 0, np.minimum(chroma / np.maximum(light, 0.12) * _GAIN, 0.42), 0.0)
    ease = np.where(back, 0.35 + 1.25 * np.maximum(vivid, 1.0 - dull), 1.0 + 0.8 * vivid) * np.where(skin, 5.0, 1.0)  # 越大越不肯动
    price = _OWN * (ease * (0.5 * np.sqrt(share) + 3.0 * share))[:, None] * (
        ((_LEVELS[None] - want[:, None]) / 0.13) ** 2 + _DENSE * ((np.hypot(inks[..., 1], inks[..., 2]) / _LEVELS[None] - dense[:, None]) / 0.10) ** 2)
    pair = _between(inks, color, want, share, meet, clear, own, back, skin)
    best_cost, chosen = np.inf, None
    dice = np.random.default_rng(0)
    for start in range(_STARTS):
        pick = np.abs(_LEVELS[None] - (want + (dice.normal(0.0, 0.1, count) if start else 0.0))[:, None]).argmin(axis=1)
        for _ in range(4 * count + 40):
            cost = price + pair[lines[:, None], lines[None], :, pick[None]].sum(axis=1)
            gain = cost[lines, pick] - cost.min(axis=1)
            at = int(gain.argmax())
            if gain[at] < 1e-9:
                break
            pick[at] = int(cost[at].argmin())
        total = price[lines, pick].sum() + pair[lines[:, None], lines[None], pick[:, None], pick[None]].sum() / 2.0
        if total < best_cost - 1e-9:
            best_cost, chosen = total, pick.copy()
    return _LEVELS[chosen], hue, strength, least.max(axis=1), most


def _air(color, chroma, area, plain, front) -> float | None:
    """灰背景用什么环境色：它自己偏什么颜色就用什么；看不出来就用主体的对面色，主体冷则暖、主体暖则冷。"""
    a, b = np.average(color[plain][:, 1:], axis=0, weights=area[plain])
    if np.hypot(a, b) > _AIR:
        return float(np.degrees(np.arctan2(b, a)) % 360.0)
    lively = front & (chroma > 0.04)
    if not lively.any():
        return None
    a, b = np.average(color[lively][:, 1:], axis=0, weights=area[lively])
    facing = float((np.degrees(np.arctan2(b, a)) + 180.0) % 360.0)
    return float(np.clip(facing, 190.0, 265.0)) if 90.0 < facing < 330.0 else 70.0


def _between(inks, color, want, share, meet, clear, own, back, skin) -> np.ndarray:
    """[料, 料, 档, 档] 两种料各用哪一档时的代价：该拉开的没拉开，加上明暗颠倒。"""
    apart = np.sqrt((((inks[:, :, None, None] - inks[None, None]) ** 2) * [1.0, 0.6, 0.6]).sum(axis=-1)).transpose(0, 2, 1, 3)
    across = back[:, None] != back[None]
    goal = np.where(own[:, None] == own[None], _WANT_OWN, _WANT) * np.where(back[:, None] & back[None], 0.55, 1.0) * np.where(across, 1.15, 1.0)
    goal = goal * np.where(skin[:, None] & skin[None], 0.4, 1.0)
    # 照片里颜色就一样的，不硬造反差；主体和背景之间除外。两样东西再像，也留一档看得出是两样
    seen = np.linalg.norm((_toe(color)[:, None] - _toe(color)[None]) * [1.0, 1.9, 1.9], axis=2)
    goal = goal * np.where(across, np.clip(seen / 0.05, 0.75, 1.0), np.clip(seen / 0.13, 0.15, 1.0))
    goal = np.where((own[:, None] != own[None]) & ~(skin[:, None] & skin[None]), np.maximum(goal, _LEAST), goal)
    total = max(float(clear.sum()) / 2.0, 1e-9)
    cost = _APART * (clear / total)[:, :, None, None] * np.maximum(goal[:, :, None, None] - apart, 0.0) ** 2 / 0.02
    step = want[:, None] - want[None]
    flipped = np.sign(step)[:, :, None, None] * (_LEVELS[:, None] - _LEVELS[None])[None, None] < -0.01
    worth = np.clip(np.abs(step) / 0.1, 0.0, 2.0) * np.sqrt(np.minimum(share[:, None], share[None])) * ((meet > 0) & (np.abs(step) > 0.05))
    cost = cost + _ORDER * flipped * (worth * np.where(back[:, None] | back[None], 0.35, 1.0))[:, :, None, None]
    cost[np.arange(len(want)), np.arange(len(want))] = 0.0
    return cost


def _inks(lab: np.ndarray, area: np.ndarray, most: int) -> np.ndarray:
    """差不多的并成一种墨，大块的说了算；还多于 most 种就再放宽。返回每块用第几块的颜色。"""
    order = np.argsort(-area, kind="stable").tolist()
    limit = _SAME_INK
    while True:
        kept: list[int] = []
        use = np.zeros(len(lab), np.int64)
        for k in order:
            near = [j for j in kept if np.linalg.norm((lab[k] - lab[j]) * [1.0, 0.9, 0.9]) < limit]
            use[k] = near[0] if near else k
            if not near:
                kept.append(k)
        if len(kept) <= most:
            return use
        limit *= 1.12


# ====================== 量画面、写回去 ======================


def _edges(board: np.ndarray, count: int, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """两两挨着的边长；同一段边长，按照片上分得清的程度打折（看不出分界的算三成五）。"""
    height, width = board.shape
    look, reach = cv2.GaussianBlur(np.asarray(lab, np.float32), (0, 0), 1.2), 3
    wide = cv2.copyMakeBorder(look, reach, reach, reach, reach, cv2.BORDER_REPLICATE)
    meet, clear = np.zeros((count, count)), np.zeros((count, count))
    across = (wide[:height, reach:-reach] - wide[2 * reach - 1 : 2 * reach - 1 + height, reach:-reach],
              wide[reach:-reach, :width] - wide[reach:-reach, 2 * reach - 1 : 2 * reach - 1 + width])
    for step, at, to in ((across[0][:-1], np.s_[:-1], np.s_[1:]), (across[1][:, :-1], np.s_[:, :-1], np.s_[:, 1:])):
        a, b = board[at], board[to]
        edge = a != b
        sharp = 0.35 + 0.65 * np.clip((np.linalg.norm(step[edge], axis=1) - 0.02) / 0.06, 0.0, 1.0)
        np.add.at(meet, (a[edge], b[edge]), 1.0)
        np.add.at(clear, (a[edge], b[edge]), sharp)
    return meet + meet.T, clear + clear.T


def _flesh(names: list[str], own: np.ndarray, fills: list[str], color: np.ndarray, area: np.ndarray, alone: np.ndarray) -> np.ndarray:
    """哪几块是皮肤：名字里写着的（嘴唇、牙、眼睛除外），和它同一个颜色的。"""
    named = np.array([swatches.skinny(name) for name in names], bool)[own] & ~alone
    for thing in np.unique(own[named]):
        mine = np.flatnonzero(named & (own == thing))
        big = mine[area[mine] >= _LEAD * area[mine].max()]  # 拿受光的那块作准：影子占了一大半的脸，受光的那块不是「牙」
        lead = big[color[big, 0].argmax()]
        for k in mine:
            named[k] = k == lead or not swatches._other(color[lead], color[k], area[k] / area[lead])
    skin = named.copy()
    for fill in {fills[k] for k in np.flatnonzero(named)}:
        same = np.array([value == fill for value in fills]) & ~alone
        if area[same & named].sum() > _SHARED * area[same].sum():
            skin |= same
    return skin


def design(board: np.ndarray, who: np.ndarray, names: list[str], fills: list[str], lab: np.ndarray, saliency: np.ndarray, most: int, amount: float = 1.0) -> np.ndarray:
    """给每个区域定新的颜色（OKLab，[区域数, 3]）；同一样东西里颜色一样的区域，新的也一样。
    board：每个像素是第几个区域；who：区域属于第几样东西；names：每样东西叫什么（认皮肤用，不知道就给空的）；fills：区域现在的颜色；
    lab、saliency：照片的颜色和显著度，和 board 同一构图，尺寸不限；most：最多几种颜色；amount：新配的占几成。"""
    fills = [value.lower() for value in fills]
    scale = min(1.0, _SIDE / max(board.shape))
    height, width = max(1, round(board.shape[0] * scale)), max(1, round(board.shape[1] * scale))
    small = cv2.resize(np.asarray(board, np.float32), (width, height), interpolation=cv2.INTER_NEAREST).astype(np.int64)
    shown = np.unique(small)
    pairs = sorted({(int(who[k]), fills[k]) for k in shown.tolist()})
    place = {pair: k for k, pair in enumerate(pairs)}
    node = np.array([place.get((int(thing), fill), -1) for thing, fill in zip(who, fills)], np.int64)
    tiles, count = node[small], len(pairs)
    area = np.bincount(tiles.ravel(), minlength=count).astype(np.float64)
    look = cv2.resize(np.asarray(lab, np.float32), (width, height), interpolation=cv2.INTER_AREA)
    eye = cv2.resize(np.asarray(saliency, np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    things, own = np.unique([thing for thing, _fill in pairs], return_inverse=True)
    own, called = own.ravel(), [names[thing] for thing in things.tolist()]
    color = _lab([fill for _thing, fill in pairs])
    alone = np.array([bool(_FEATURE.search(name)) for name in called])[own]
    skin = _flesh(called, own, [fill for _thing, fill in pairs], color, area, alone)
    whole = np.bincount(own, area)
    seen = np.bincount(own[tiles].ravel(), eye.ravel(), len(things)) / whole
    sides = sum((np.bincount(own[line], minlength=len(things)) > _RIM * len(line)).astype(int) for line in (tiles[0], tiles[-1], tiles[:, 0], tiles[:, -1]))
    fleshy = np.bincount(own, area * skin) > 0.5 * whole
    back = ((seen < _FAR[0]) & ~fleshy & ((sides >= 2) | (sides >= 1) & (whole > _FAR[1] * area.sum())))[own]
    meet, clear = _edges(tiles, count, look)
    base, dark = _stuffs(color, area, own, back, skin, alone, meet)
    leads, use = np.unique(base, return_inverse=True)
    use = use.ravel()
    group = (use[:, None] == np.arange(len(leads))[None]).astype(np.float64)
    meet, clear = (group.T @ side @ group * (1.0 - np.eye(len(leads))) for side in (meet, clear))
    # 底料的明度听受光的那块，色味听大块的：一小块泛白的浪花定不了一池水的颜色
    tint = (group.T @ (area[:, None] * color[:, 1:] / np.maximum(color[:, :1], 0.12))) / (group.T @ area)[:, None]
    stuff = np.concatenate([color[leads][:, :1], tint * np.maximum(color[leads][:, :1], 0.12)], axis=1)
    light, hue, strength, least, full = _choose(stuff, np.bincount(use, area), meet, clear, own[leads], back[leads], skin[leads])
    # 影子：比底色深一档，照片里差得多的多深一点；底色本来就深的少深一点
    gap = np.clip(stuff[use, 0] - color[:, 0], 0.0, 0.4)
    drop = _DROP * np.where(light[use] > 0.45, 1.0, 0.55) * np.where(skin[leads][use], 0.8, 1.0) * np.clip(gap / 0.10, 0.7, 1.5)
    level = np.where(dark, np.maximum(light[use] - drop, 0.13), light[use])
    near = np.clip(1.0 - np.abs(level - stuff[use, 0]) / 0.5, 0.4, 1.0)
    fresh = _bound(_ink(level, hue[use], strength[use], skin[leads][use]), np.where(dark, 0.85, 1.0) * least[use] * near, full[use])
    mixed = color + amount * (fresh - color)
    mixed = mixed[_inks(mixed, area, max(1, most))]
    if (node >= 0).all():
        return mixed[node]
    # 缩小之后一个像素都不剩的：用同一样东西里（没有就全画面）颜色最近的那块的
    was = _lab(fills)
    gaps = np.linalg.norm(was[:, None] - color[None], axis=2) + np.where(np.asarray(who)[:, None] == things[own][None], 0.0, 1.0)
    return mixed[np.where(node >= 0, node, gaps.argmin(axis=1))]


def repaint(partition: dict, color: np.ndarray) -> dict:
    """换上新的颜色；同一样东西里同色又挨着的并成一块（不并的话，两块之间会留下一根头发丝似的缝，编辑时也多一块）。
    color：每个区域的新颜色（OKLab）。传进来的不改。"""
    from skimage.measure import label as label_parts

    from stage3.focus import palette_shares
    from stage3.inks import _borders

    old = np.asarray(partition["labels"])
    hexes = _hex(_shown(np.asarray(color, np.float64)))
    thing = np.zeros(len(hexes), np.int64) if partition.get("thing") is None else np.asarray(partition["thing"], np.int64)
    kind = np.unique([f"{k} {value}" for k, value in zip(thing.tolist(), hexes)], return_inverse=True)[1].ravel()
    labels = label_parts(kind[old], connectivity=1, background=-1) - 1
    count, flat = int(labels.max()) + 1, labels.ravel()
    area = np.bincount(flat, minlength=count).astype(np.float64)
    # 每个新区域的来历：里面占得最多的那个旧区域
    pieces, pixels = np.unique(flat.astype(np.int64) * len(hexes) + old.ravel(), return_counts=True)
    order = np.argsort(pixels, kind="stable")
    lead = np.empty(count, np.int64)
    lead[pieces[order] // len(hexes)] = pieces[order] % len(hexes)

    def pooled(values: np.ndarray) -> np.ndarray:
        return np.bincount(flat, weights=np.asarray(values, np.float64)[old].ravel(), minlength=count) / area

    fill = _lab(hexes)[lead].astype(np.float32)
    names = [hexes[k] for k in lead.tolist()]
    out = {**partition, "labels": labels.astype(np.int32), "fill": fill, "area": area, "hex": names, "palette": palette_shares(names, area), "region_count": count,
           "mean": np.stack([pooled(np.asarray(partition["mean"])[:, k]) for k in range(3)], axis=1).astype(np.float32),
           "saliency": pooled(partition["saliency"]).astype(np.float32), "chroma": np.hypot(fill[:, 1], fill[:, 2]).astype(np.float32)}
    if partition.get("thing") is not None:
        out["thing"] = thing[lead]
    if partition.get("pinned") is not None:
        out["pinned"] = np.asarray(partition["pinned"], bool)[lead]
    if partition.get("book") is not None:  # 皮肤的颜色改叫什么了
        dear = set(partition["book"]["dear"])
        out["book"] = {**partition["book"], "dear": list(dict.fromkeys(new for was, new in zip(partition["hex"], hexes) if was in dear))}
    if partition.get("extraction") is not None:
        known = {int(item["id"]): item for item in partition["extraction"]["regions"]}
        regions = [{**known.get(k, {"kind": "material", "shade_level": 0, "layer": "base", "detail_level": 0}), "id": at, "material": at, "parent": -1, "area": float(area[at]),
                    "lab": [round(float(v), 4) for v in fill[at]], "hex": names[at]} for at, k in enumerate(lead.tolist())]
        out["extraction"] = {**partition["extraction"], "regions": regions, "boundaries": _borders(labels, old, partition)[2]}
    return out

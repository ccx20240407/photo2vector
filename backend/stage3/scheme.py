"""重新配色（S-18，绘制层，纯算法）：分好块之后、画轮廓之前，把整幅画的颜色和明暗重新设计一遍。块怎么分的不动，所以不会丢东西。

为什么要有这一步：把无线平涂的成品和好的扁平插画并排量，轮廓的总长几乎一样，差的是颜色——最亮处的明度 0.82 对 0.95，彩度 0.10 对 0.15，
挨着的两块拉得开的 40% 对 57%。照片取平均的颜色又灰又闷，这是拍照的光，不是插画的颜色。只换颜色、不换形状，就补上了大半差距。

照画插画的人配色的次序来：
1. 认料（_stuffs）。一样东西里只差受光的两块，亮的是底色，暗的是它的影子；颜色一样的几样东西共用一种料。下面只给底色挑颜色，
   影子一律比底色深一档，偏冷一点。
2. 拉开明暗（_tone）。最亮的接近纸白，最暗的接近墨黑，中间的顺着排：很多照片从头到尾只占中间一截。
3. 定色系和浓淡（_ink）。每个色系在每个明度上有一种事先定好的墨：浅的淡、中间的浓、深的偏冷。说不清是什么颜色的灰背景给一种环境色，
   和主体对着来；主体上灰的仍是灰的；发黄发橄榄的淡色当米白，不提成土黄。本来就鲜艳的不动它的明暗，也不许变灰。
4. 主体从背景里站出来。看主体贴着背景的那一圈是深是浅，背景就往反方向让。哪些是背景，有剪影就听剪影的（figure.py）。
   夜景例外：背景本来就暗、主体亮的，留着暗。
5. 一起挑档位（_choose）。每种底料十档明度挑一档：离它该在的明度越近越好，照片上分得清、又挨着的两样要拉得开，谁亮谁暗不许颠倒。
   几十种料一起定：从六个起点出发，每次换省得最多的那一个，直到换谁都不更好。
6. 收成几种墨（_inks）。差不多的并成一种，总数不超过上限；同一样东西里同色又挨着的并成一块（repaint）。

黑的就画黑，白的就画白：黑头发上那一点绿是环境光，放大了就成了墨绿的头发。棕的不提成橙：木头、皮革，还有暗处的脸，都在这一段。
皮肤不会被画浅、画深，也不会被画成橙色（_tan）：这里认不出哪里是脸（那要用模型，只在研究分支上），所以主体上凡是落在肤色那一段的颜色，
明度一律跟着照片，浓淡也只许提一点。木头、皮毛也在这一段，跟着稳当一点；代价是画作里的红褐色也淡一点。"""

from __future__ import annotations

import cv2
import numpy as np

from color_space import srgb_to_oklab
from stage3.grade import _hex, _lab, _polar, _shown, _step, _turn

# scheme 重新配色的程度：0 关闭（逐位不变），1 全用新配的，中间按比例掺
SCHEME_DEFAULTS = {"scheme": 0.0}
SCHEME_RANGES = {"scheme": (0.0, 1.0)}

_SIDE = 640  # 数面积、看谁挨着谁时的长边
_FAR, _RIM = (0.32, 0.02), 0.10  # 背景：不显眼（显著度低于前者），又占了画布两条边，或者占一条边、面积过画面的后者；占到一条边的 _RIM 才算
_EVEN, _WIDE = 0.05, 0.25  # 整张图的明暗差不到前者的不拉，到后者的全拉
# 每个色系最好看的那一档（色相、明度、彩度）：红在明度 0.61 最浓，黄要亮得多。往浅往深怎么变见 _ink
_FAMILY = np.array([[-5, 0.63, 0.19], [10, 0.62, 0.20], [27, 0.61, 0.215], [40, 0.67, 0.20], [55, 0.74, 0.17], [72, 0.80, 0.155], [92, 0.87, 0.16],
                    [115, 0.76, 0.155], [140, 0.63, 0.15], [160, 0.62, 0.13], [185, 0.66, 0.11], [215, 0.68, 0.115], [240, 0.62, 0.15],
                    [262, 0.53, 0.20], [280, 0.46, 0.19], [305, 0.52, 0.17], [335, 0.60, 0.19], [355, 0.63, 0.19]])
_LEVELS = np.array([0.18, 0.27, 0.36, 0.45, 0.54, 0.63, 0.72, 0.81, 0.90, 0.965])  # 十档明度
_COOL, _WARM = 12.0, 12.0  # 深的往冷转、浅的往暖转，最多这么多度
# ---- 认料 ----
_PAIR, _PAIR_TINT, _PAIR_GREY = 0.27, 0.065, 0.05  # 底色和影子：明度最多差这么多，色味除以明度之后最多差这么多（后者是灰的）
_MUD, _MUD_HUE, _MUDDY = (0.015, 0.06), (75.0, 135.0), 2.2  # 脏灰绿的暗部多半是旁边的光照上去的：彩度、色相在这两段里的，放宽这么多倍，归给底色
_SHADED = 0.035  # 比底色暗不到这么多的看不出是影子，用底色：窗口里外同一面墙，量出来总会差一点
_GLINT, _GLEAM = 0.40, 0.05  # 亮的一块不到暗的第一个那么大、也不到画面的第二个：是高光、浪花，不是底色
_BIT, _SPECK = 0.10, 0.004  # 暗的几块加起来不到亮的第一个那么大、也不到画面的第二个：不值得另算一档
_ALIKE, _ALIKE_OWN, _VERY = 0.05, 0.03, 0.012  # 隔开的两样东西、同一样东西里、挨着的两样东西，颜色差不到这么多就是同一种料
_TOUCHING = 0.08  # 共有的边占到小的那块周长的这么多，才算挨着
_TOE = 0.30  # 暗处的深浅差压小：黑衣服上的反光不算另一种料

# ---- 明暗、色系 ----
_WHITE, _BLACK, _MIDDLE, _TO_MIDDLE, _STRETCH = 0.965, 0.17, 0.56, 0.45, 2.0  # 最亮、最暗、中间拉到哪；中间拉几成；最多拉长几倍
_FULL, _FULL_BACK = 0.42, 1.6  # 彩度有色系墨的这么多，就画成最浓的；背景更容易画浓
_ENV, _ENV_CHROMA, _GREY = 0.45, 0.07, 0.028  # 灰背景（彩度不到 _GREY）的环境色：浓到几成、彩度上限
_AIR = 0.006  # 灰背景平均的色味有这么多，才信它自己偏什么颜色；不然和主体对着来
_VIVID = (0.35, 0.75)  # 彩度占色系墨的几成算鲜艳（前者以下不算，后者以上全算）
_BROAD = (0.45, 0.12)  # 大块的不那么浓：背景、主体各减这么多（占画面三成以上时）
_INKY, _CHALK = (0.30, 0.03), (0.80, 0.02)  # 暗过（亮过）前者、彩度不到后者的主体：黑的画黑，白的画白，不染色，也不大挪明暗
_SMALL = 0.06  # 背景里不到画面这么多的一块，黑白也照上面来
_PAPER = (0.90, 0.045)  # 背景本来就亮过前者、彩度不到后者：白墙、画纸，颜色照旧
_BROWN = (52.0, 24.0, 0.11, 1.4, 0.02)  # 棕色（色相在第一个左右第二个之内、彩度不到第三个的）：木头、皮革、暗处的脸，最多浓到原来的第四个倍加第五个，不提成橙色
_TAN = ((26.0, 34.0), (76.0, 86.0), (0.035, 0.05), (0.21, 0.26))  # 肤色那一段：色相、彩度除以明度，各从哪里算起、到哪里为止（两个数之间渐变）；各种肤色都在里面
_TAN_MOVE, _TAN_FIRM = (0.05, 0.07), 60.0  # 这一段的明度最多比照片深、浅这么多；再远（半档以外）的代价，大到别的理由压不过
_TAN_RICH = (1.45, 0.015)  # 这一段的彩度最多到照片的几倍加多少：放开了提，脸上的影子会成橙色
_KHAKI = (0.065, 0.90)  # 背景发黄发橄榄、彩度不到前者的：土黄显脏，往后者（米白）提
_PLAIN = (1.9, 0.022, 0.10)  # 主体的彩度最多到原来的几倍加多少；本来就有颜色的（彩度过 0.045）再放宽这么多
_CUSP = 0.45  # 往色系最好看的明度靠几成
_BEHIND, _AWAY, _FADED = 0.26, 0.25, 0.32  # 背景和主体的轮廓至少差这么多明度；为这个最多让开第二个，连同整张图拉开的，离照片最多第三个：再多砖墙就褪成白的了
_LIGHTER = 0.15  # 背景比主体的轮廓深不到这么多：往亮处让。扁平插画多是浅底，往暗处让容易闷成一团黑
_NIGHT = ((0.32, 0.42), 0.04, 0.10)  # 夜景：背景平均不到第一对的前者算夜，到后者就不算，中间渐变；最多提亮第二个；主体要比它亮出 _BEHIND，差第三个以上不算
_DIRTY = (0.70, 0.78)  # 暗的暖灰背景最多能提到的明度，不到前者就不提，到后者放开

# ---- 挑档位 ----
_OWN, _DENSE, _GAIN = 1.0, 1.0, 1.25  # 离该在的明度、浓淡多远的分量；浓淡（彩度除以明度）比照片高这么多倍
_APART, _WANT, _WANT_OWN = 9.0, 0.27, 0.18  # 拉开的分量；两样东西、一样东西里的两种料，颜色想差这么多
_LEAST = 0.10  # 挨着的两样东西至少差这么多
_FRONT = 1.6  # 主体和背景之间拉不开的，代价再加到这么多倍
_FADE = 6.0  # 有颜色的东西画成纸白的代价；画成浅得快没颜色的，算一半
_LIFT = (0.14, 0.93)  # 主体最多提亮前者；照片最亮的地方不到后者的（拍暗了），差多少再多提多少。拍得够亮的照片里，灰猫就是灰的
_MOVED = 0.16  # 主体的明度离它该在的地方这么远以上，代价加倍地涨：灰猫不能为了和沙发拉开变成白猫
_ORDER = 2.0  # 明暗颠倒的代价
_STARTS = 6
_SAME_INK, _TINTED, _APART_INK = 0.055, 1.25, 0.03  # 差不到第一个的两种颜色，用同一种墨；比的时候色味的差加到第二个倍；照片上差到第三个才算分得出来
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


def _ink(light, hue: np.ndarray, strength: np.ndarray) -> np.ndarray:
    """色系 hue 在明度 light 上的墨（OKLab）。strength：多浓，1 是这一档定好的彩度，0 是灰（亮的带一点暖，暗的带一点冷）。"""
    hue = np.asarray(hue, np.float64)
    light = np.broadcast_to(np.asarray(light, np.float64), hue.shape)
    best, chroma = _family(hue)
    up, down = np.clip((light - best) / (0.985 - best), 0.0, 1.0), np.clip((best - light) / (best - 0.10), 0.0, 1.0)
    chroma = chroma * np.where(light >= best, (1.0 - up) ** 0.85, 1.0 - 0.72 * down**1.5) * strength
    off = np.clip((light - best) / 0.3, -1.0, 1.0)
    red = (hue % 360.0 < 60.0) | (hue % 360.0 > 330.0)  # 红的深了是酒红，不是紫
    turned = np.radians(hue + (_COOL * np.maximum(-off, 0.0) * np.sin(np.radians(275.0 - hue)) * np.where(red, 0.4, 1.0)
                               + _WARM * np.maximum(off, 0.0) * np.sin(np.radians(88.0 - hue))))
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


def _stuffs(color: np.ndarray, area: np.ndarray, own: np.ndarray, back: np.ndarray, meet: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每块用哪一块的底色、是不是影子。own：属于哪样东西；back：是不是背景；meet：两两挨着的边长。"""
    count = len(color)
    base, dark = np.arange(count), np.zeros(count, bool)
    light, chroma, hue = _polar(color)
    tint = color[:, 1:] / np.maximum(light, 0.15)[:, None]
    mud = (chroma > _MUD[0]) & (chroma < _MUD[1]) & (hue > _MUD_HUE[0]) & (hue < _MUD_HUE[1])
    for thing in np.unique(own):
        mine = sorted(np.flatnonzero(own == thing).tolist(), key=lambda k: -light[k])
        for at, k in enumerate(mine):
            if dark[k] or base[k] != k:
                continue
            for j in mine[at + 1 :]:
                if dark[j] or base[j] != j:
                    continue
                loose = (_PAIR_TINT if max(chroma[k], chroma[j]) > 0.03 else _PAIR_GREY) * (_MUDDY if mud[j] else 1.0)
                if light[k] - light[j] >= _PAIR or np.hypot(*(tint[k] - tint[j])) >= loose:
                    continue
                if area[k] < min(_GLINT * area[j], _GLEAM * area.sum()):  # 高光：归到底色
                    base[k] = j
                    break
                base[j], dark[j] = k, area[j] > min(_BIT * area[k], _SPECK * area.sum()) and light[k] - light[j] > _SHADED
    for k in range(count):  # 归到的那一块自己又归了别人
        while base[base[k]] != base[k]:
            dark[k] |= dark[base[k]]
            base[k] = base[base[k]]
    order = np.argsort(-area, kind="stable").tolist()
    seen, plain = _toe(color) * [0.9, 1.9, 1.9], [k for k in order if base[k] == k]
    around = np.maximum(meet.sum(axis=1), 1.0)
    for at, k in enumerate(plain):
        for j in plain[:at]:
            if base[j] != j or back[j] != back[k]:
                continue
            touching = meet[np.ix_(base == k, base == j)].sum() > _TOUCHING * min(around[base == k].sum(), around[base == j].sum())
            if np.linalg.norm(seen[k] - seen[j]) < (_ALIKE_OWN if own[k] == own[j] else _VERY if touching else _ALIKE):
                base[base == k] = j
                break
    return base, dark


# ====================== 挑颜色 ======================


def _tan(color: np.ndarray) -> np.ndarray:
    """像不像肤色（0–1）。只看色相和浓淡，不看深浅：深色、浅色的皮肤一视同仁。"""
    light, chroma, hue = _polar(color)
    rich = chroma / np.maximum(light, 0.12)
    low, high, pale, strong = _TAN
    return np.minimum(np.minimum(_step(hue, *low), 1.0 - _step(hue, *high)), np.minimum(_step(rich, *pale), 1.0 - _step(rich, *strong)))


def _choose(color, area, meet, clear, own, back, bright: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """给每种底料挑颜色。meet、clear：两两挨着的边长、其中照片上分得清的；bright：照片最亮的地方有多亮。返回 (明度, 色相, 浓淡, 彩度下限, 彩度上限)。"""
    count, lines = len(color), np.arange(len(color))
    light, chroma, hue = _polar(color)
    share = area / area.sum()
    grey_picture = float(area[chroma < 0.04].sum()) > 0.97 * area.sum()  # 黑白照片：不染色
    best, full = _family(hue)
    vivid = _step(chroma / np.maximum(full, 0.05), *_VIVID)
    want = _tone(light, area)
    want = want + 0.7 * vivid * (light - want)
    here = _ink(light, hue, np.ones(count))
    strength = np.clip(np.where(back, _FULL_BACK, 1.0) * chroma / np.maximum(_FULL * np.hypot(here[:, 1], here[:, 2]), 1e-3), 0.0, 1.0)
    muddy = np.exp(-((_turn(96.0, hue) / 26.0) ** 2))
    strength = strength * (1.0 - 0.75 * muddy * np.clip((0.075 - chroma) / 0.04, 0.0, 1.0))
    hue = hue - np.where(light < 0.62, 22.0, 6.0) * np.exp(-((_turn(92.0, hue) / 16.0) ** 2))  # 暗的黄会发绿发橄榄：往棕里转
    front = ~back
    want = np.where(front, np.minimum(want, light + _LIFT[0] + max(0.0, _LIFT[1] - bright)), want)
    sure = front | (share < _SMALL)
    inky, chalk = sure & (light < _INKY[0]) & (chroma < _INKY[1]), sure & (light > _CHALK[0]) & (chroma < _CHALK[1])
    paper = back & (light > _PAPER[0]) & (chroma < _PAPER[1])
    plain = back & (chroma < _GREY) & ~inky & ~chalk & ~paper
    strength = np.where((strength < 0.15) | inky | chalk, 0.0, strength)
    if grey_picture:
        strength = np.zeros(count)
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
            gap, was = behind - edge, float(np.average(light[back], weights=area[back]))
            # 黑夜里的一盏灯：背景本来就暗、主体又亮，留着暗，不跟着整张图提亮
            night = (1.0 - float(_step(was, *_NIGHT[0]))) * float(_step(edge - was - _NIGHT[1], _BEHIND - _NIGHT[2], _BEHIND))
            lighter, darker = edge + _BEHIND, edge - _BEHIND
            goal = behind if abs(gap) >= _BEHIND else lighter if (gap > -_LIGHTER and lighter < 0.97) or darker < 0.16 else darker
            tan = float(np.average(np.exp(-((_turn(78.0, hue) / 40.0) ** 2))[back], weights=area[back]))
            if goal > behind and tan > 0.5:  # 暗的暖灰提到半亮是脏土黄：够不着米白的，也留着暗
                night = max(night, 1.0 - float(_step(was + _FADED, *_DIRTY)))
            aside = want + np.clip(goal - behind, -_AWAY, _AWAY) * np.clip(1.0 - np.abs(want - behind) / 0.45, 0.3, 1.0) * (1.0 - vivid) * dull
            want = np.where(back, night * np.minimum(want, light + _NIGHT[1]) + (1.0 - night) * aside, want)
    cream = np.exp(-((_turn(78.0, _polar(color)[2]) / 28.0) ** 2)) * np.clip((0.085 - chroma) / 0.02, 0.0, 1.0)  # 米色的画成白的不算错：白杯子、白裙子在暖光下就是米色
    khaki = back * (1.0 - vivid) * np.exp(-((_turn(88.0, _polar(color)[2]) / 24.0) ** 2)) * np.clip((_KHAKI[0] - chroma) / 0.03, 0.0, 1.0) * np.clip((want - 0.5) / 0.1, 0.0, 1.0)
    want = want + (0.0 if grey_picture else khaki) * np.maximum(_KHAKI[1] - want, 0.0)
    want = want + _CUSP * (1.0 - 0.8 * vivid) * strength * np.clip(1.0 - np.abs(want - best) / 0.28, 0.0, 1.0) * (best - want)
    want = np.where(back, np.clip(want, light - _FADED, light + _FADED), want)
    tan = np.where(front, _tan(color), 0.0)
    want = np.clip(want, light - _TAN_MOVE[0] - (1.0 - tan), light + _TAN_MOVE[1] + (1.0 - tan))
    want = np.where(chalk, np.maximum(want, _WHITE - 0.03), np.where(paper, np.maximum(light, _KHAKI[1]), want))
    strength = strength * (1.0 - np.where(back, *_BROAD) * np.clip((share - 0.04) / 0.30, 0.0, 1.0) * (1.0 - vivid))
    near = np.clip(1.0 - np.abs(_LEVELS[None] - light[:, None]) / 0.5, 0.4, 1.0)
    least = np.minimum(chroma[:, None] * near, 0.24) * np.where(paper, 1.0, vivid)[:, None]
    most = _PLAIN[0] * chroma + _PLAIN[1] + _PLAIN[2] * _step(chroma, 0.045, 0.075) * _step(light, 0.2, 0.4)  # 又暗又闷的不提：暗褐会变成大红
    brown = np.exp(-((_turn(_BROWN[0], _polar(color)[2]) / _BROWN[1]) ** 2)) * np.clip((_BROWN[2] - chroma) / 0.04, 0.0, 1.0)
    most = np.where(plain, _ENV_CHROMA, most - brown * np.maximum(most - _BROWN[3] * chroma - _BROWN[4], 0.0))
    most = most - tan * np.maximum(most - _TAN_RICH[0] * chroma - _TAN_RICH[1], 0.0)
    inks = _bound(np.stack([_ink(level, hue, strength) for level in _LEVELS], axis=1), least, np.broadcast_to(most[:, None], least.shape))
    dense = np.where(strength > 0, np.minimum(chroma / np.maximum(light, 0.12) * _GAIN, 0.42), 0.0)
    ease = np.where(back, 0.35 + 1.25 * np.maximum(vivid, 1.0 - dull), 1.0 + 0.8 * vivid) * np.where(chalk | paper, 5.0, np.where(inky, 2.0, 1.0))  # 越大越不肯动
    price = _OWN * (ease * (0.5 * np.sqrt(share) + 3.0 * share))[:, None] * (
        ((_LEVELS[None] - want[:, None]) / 0.13) ** 2 + _DENSE * ((np.hypot(inks[..., 1], inks[..., 2]) / _LEVELS[None] - dense[:, None]) / 0.10) ** 2
        + _FADE * ((_LEVELS[None] > 0.95) * _step(chroma, 0.03, 0.05)[:, None] + 0.5 * (_LEVELS[None] > 0.85) * _step(chroma, 0.045, 0.07)[:, None]) * (1.0 - cream)[:, None]
        + 2.0 * front[:, None] * (np.maximum(np.abs(_LEVELS[None] - want[:, None]) - _MOVED, 0.0) / 0.08) ** 2
        + _TAN_FIRM * tan[:, None] * (np.maximum(np.abs(_LEVELS[None] - want[:, None]) - 0.05, 0.0) / 0.05) ** 2)
    pair = _between(inks, color, want, share, meet, clear, own, back)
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
    """灰背景用什么环境色：它自己偏冷就用灰蓝，偏暖就用米色（照着它偏的那点红、那点紫画，墙会成脏粉）；看不出来就用主体的对面色，主体冷则暖、主体暖则冷。"""
    a, b = np.average(color[plain][:, 1:], axis=0, weights=area[plain])
    if np.hypot(a, b) > _AIR:
        hue = float(np.degrees(np.arctan2(b, a)) % 360.0)
        return float(np.clip(hue, 160.0, 275.0)) if 130.0 < hue < 320.0 else 72.0
    lively = front & (chroma > 0.04)
    if not lively.any():
        return None
    a, b = np.average(color[lively][:, 1:], axis=0, weights=area[lively])
    facing = float((np.degrees(np.arctan2(b, a)) + 180.0) % 360.0)
    return float(np.clip(facing, 190.0, 265.0)) if 90.0 < facing < 330.0 else 70.0


def _between(inks, color, want, share, meet, clear, own, back) -> np.ndarray:
    """[料, 料, 档, 档] 两种料各用哪一档时的代价：该拉开的没拉开，加上明暗颠倒。"""
    apart = np.sqrt((((inks[:, :, None, None] - inks[None, None]) ** 2) * [1.0, 0.6, 0.6]).sum(axis=-1)).transpose(0, 2, 1, 3)
    across = back[:, None] != back[None]
    goal = np.where(own[:, None] == own[None], _WANT_OWN, _WANT) * np.where(back[:, None] & back[None], 0.55, 1.0) * np.where(across, 1.15, 1.0)
    # 照片里颜色就一样的，不硬造反差；主体和背景之间除外。两样东西再像，也留一档看得出是两样
    seen = np.linalg.norm((_toe(color)[:, None] - _toe(color)[None]) * [1.0, 1.9, 1.9], axis=2)
    goal = goal * np.where(across, np.clip(seen / 0.05, 0.75, 1.0), np.clip(seen / 0.13, 0.15, 1.0))
    goal = np.where(own[:, None] != own[None], np.maximum(goal, _LEAST), goal)
    total = max(float(clear.sum()) / 2.0, 1e-9)
    cost = _APART * (np.where(across, _FRONT, 1.0) * clear / total)[:, :, None, None] * np.maximum(goal[:, :, None, None] - apart, 0.0) ** 2 / 0.02
    step = want[:, None] - want[None]
    flipped = np.sign(step)[:, :, None, None] * (_LEVELS[:, None] - _LEVELS[None])[None, None] < -0.01
    worth = np.clip(np.abs(step) / 0.1, 0.0, 2.0) * np.sqrt(np.minimum(share[:, None], share[None])) * ((meet > 0) & (np.abs(step) > 0.05))
    cost = cost + _ORDER * flipped * (worth * np.where(back[:, None] | back[None], 0.35, 1.0))[:, :, None, None]
    cost[np.arange(len(want)), np.arange(len(want))] = 0.0
    return cost


def _split(color: np.ndarray, area: np.ndarray, own: np.ndarray, meet: np.ndarray) -> np.ndarray:
    """[块, 块] 哪两块不能用同一种墨：两样东西、挨着一大段、照片上又分得出来的。并了，猫就化进地上的影子里。"""
    around = np.maximum(meet.sum(axis=1), 1.0)
    touching = meet > _TOUCHING * np.minimum(around[:, None], around[None])
    return touching & (own[:, None] != own[None]) & (np.linalg.norm((color[:, None] - color[None]) * [1.0, 1.9, 1.9], axis=2) > _APART_INK)


def _inks(lab: np.ndarray, area: np.ndarray, most: int, split: np.ndarray) -> np.ndarray:
    """差不多的并成一种墨；还多于 most 种，就一次并一对，挑并了最看不出来的（色差的平方 × 小的那种的面积）。大块的说了算，返回每块用第几块的颜色。
    split：不能同墨的（见 _split），墨实在太多时才破例。"""
    count = len(lab)
    share = area / area.sum()
    share = share + 1e-5
    seen = lab * [1.0, _TINTED, _TINTED]
    far = np.linalg.norm(seen[:, None] - seen[None], axis=2)
    bar = split.copy()
    use, alive, weight = np.arange(count), np.ones(count, bool), share.copy()
    while alive.sum() > 1:
        cost = far**2 * np.minimum(weight[:, None], weight[None]) + bar * 1e3
        close = (far < _SAME_INK) & ~bar
        # 看不出差别的先并，再看多不多
        cost = np.where(close, cost - 1e3, cost)
        cost[~alive] = np.inf
        cost[:, ~alive] = np.inf
        np.fill_diagonal(cost, np.inf)
        i, j = divmod(int(cost.argmin()), count)
        if not close[i, j] and alive.sum() <= most:
            break
        keep, gone = (i, j) if (weight[i], -i) >= (weight[j], -j) else (j, i)
        use[use == gone] = keep
        weight[keep] += weight[gone]
        bar[keep] |= bar[gone]
        bar[:, keep] |= bar[:, gone]
        alive[gone] = False
    return use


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


def design(board: np.ndarray, who: np.ndarray, fills: list[str], lab: np.ndarray, saliency: np.ndarray, most: int, amount: float = 1.0,
           behind: np.ndarray | None = None) -> np.ndarray:
    """给每个区域定新的颜色（OKLab，[区域数, 3]）；同一样东西里颜色一样的区域，新的也一样。
    board：每个像素是第几个区域；who：区域属于第几样东西；fills：区域现在的颜色；lab、saliency：照片的颜色和显著度，和 board 同一构图，
    尺寸不限；most：最多几种颜色；amount：新配的占几成；behind：每样东西是不是背景，不给就猜（不显眼又贴着画边的）。"""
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
    things, own = np.unique([thing for thing, _fill in pairs], return_inverse=True)
    own = own.ravel()
    color = _lab([fill for _thing, fill in pairs])
    if behind is None:
        eye = cv2.resize(np.asarray(saliency, np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        whole = np.bincount(own, area)
        seen = np.bincount(own[tiles].ravel(), eye.ravel(), len(things)) / whole
        sides = sum((np.bincount(own[line], minlength=len(things)) > _RIM * len(line)).astype(int) for line in (tiles[0], tiles[-1], tiles[:, 0], tiles[:, -1]))
        back = ((seen < _FAR[0]) & ((sides >= 2) | (sides >= 1) & (whole > _FAR[1] * area.sum())))[own]
    else:
        back = np.asarray(behind, bool)[things][own]
    meet, clear = _edges(tiles, count, look)
    base, dark = _stuffs(color, area, own, back, meet)
    split = _split(color, area, own, meet)
    leads, use = np.unique(base, return_inverse=True)
    use = use.ravel()
    group = (use[:, None] == np.arange(len(leads))[None]).astype(np.float64)
    meet, clear = (group.T @ side @ group * (1.0 - np.eye(len(leads))) for side in (meet, clear))
    # 底料的明度听受光的那块，色味听大块的：一小块泛白的浪花定不了一池水的颜色
    tint = (group.T @ (area[:, None] * color[:, 1:] / np.maximum(color[:, :1], 0.12))) / (group.T @ area)[:, None]
    stuff = np.concatenate([color[leads][:, :1], tint * np.maximum(color[leads][:, :1], 0.12)], axis=1)
    light, hue, strength, least, full = _choose(stuff, np.bincount(use, area), meet, clear, own[leads], back[leads], float(np.percentile(look[..., 0], 99.0)))
    # 影子：比底色深一档，照片里差得多的多深一点；底色本来就深的少深一点
    gap = np.clip(stuff[use, 0] - color[:, 0], 0.0, 0.4)
    drop = _DROP * np.where(light[use] > 0.45, 1.0, 0.55) * np.where(back, 0.6, 1.0) * np.clip(gap / 0.10, 0.7, 1.25)
    level = np.where(dark, np.maximum(light[use] - drop, 0.13), light[use])
    near = np.clip(1.0 - np.abs(level - stuff[use, 0]) / 0.5, 0.4, 1.0)
    fresh = _bound(_ink(level, hue[use], strength[use]), np.where(dark, 0.85, 1.0) * least[use] * near, full[use])
    mixed = color + amount * (fresh - color)
    mixed = mixed[_inks(mixed, area, max(1, most), split)]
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
    for name in ("thing", "behind"):
        if partition.get(name) is not None:
            out[name] = np.asarray(partition[name])[lead]
    if partition.get("extraction") is not None:
        known = {int(item["id"]): item for item in partition["extraction"]["regions"]}
        regions = [{**known.get(k, {"kind": "material", "shade_level": 0, "layer": "base", "detail_level": 0}), "id": at, "material": at, "parent": -1, "area": float(area[at]),
                    "lab": [round(float(v), 4) for v in fill[at]], "hex": names[at]} for at, k in enumerate(lead.tolist())]
        out["extraction"] = {**partition["extraction"], "regions": regions, "boundaries": _borders(labels, old, partition)[2]}
    return out

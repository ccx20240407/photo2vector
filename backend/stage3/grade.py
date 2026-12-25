"""调色（S-3b，绘制层的最后一步）：分块、轮廓、谁和谁同色都定好之后，把画面里那二十来种颜色整体换一套。

只改颜色，不改形状，所以不会丢东西。两件事，都默认关闭（关闭时原样返回，输出逐位不变）：

- 提纯（grade_vivid）：照片取平均的颜色又灰又闷。发闷的提一点彩，暗部往冷偏、亮部往暖偏，压得太黑的彩色抬亮一点
  （看得出是酒红，不是黑）。本来就鲜艳的不动，灰的仍是灰的。
- 跟参考图的用色（grade_ref + grade_mix）：给几种颜色（通常由 read_palette 从一张喜欢的插画里取），画面里的颜色往离得最近的
  那几种靠；黑白灰走参考色里「最暗到最亮」这条线。参考里没有相近色相的（绿叶对一张红蓝插画）少动，画面本来鲜艳的也少动。

三条保证（见 _hold_apart 和 tests/test_grade.py）：
1. 映射是连续的：几乎一样的两种颜色，调完仍几乎一样，不会一个变红一个变橙。
2. 原来分得开的两种颜色，调完仍分得开；原来差不多的两种，也不会被拉得很开（背景里一团没有意义的暗绿不会因此跳出来）。
   做不到时这两种少调一点。
3. 明度的先后大体不变，亮部不会变成暗部。
"""

from __future__ import annotations

import math
import re

import numpy as np

from color_space import oklab_to_srgb, srgb_to_oklab

# grade_vivid 提纯的力度；grade_ref 参考色，逗号隔开的十六进制（空 = 不用）；grade_mix 往参考色靠多少
GRADE_DEFAULTS = {"grade_vivid": 0.0, "grade_ref": "", "grade_mix": 0.8}
GRADE_RANGES = {"grade_vivid": (0.0, 1.0), "grade_mix": (0.0, 1.0)}

_MOST = 10  # 参考色最多用几种
_GREY = (0.012, 0.055)  # 彩度低于前者算灰，高于后者算有颜色，中间渐变（太陡的话，灰脸上带一点红的小块会变成橙斑）
_MONO = 0.04  # 几乎整张（97%）的彩度都低于这个，就是黑白照片：提纯不染色
# 下面几个量都是力度为 1 时的；预设用 0.7，滑杆往上还有余地
_LIFT = 1.05  # 发闷的颜色离「插画常用的彩度」的差距补上这么多
_OPEN = 0.78  # 很暗的彩色抬亮的比例
_DARK = 0.30  # 低于这个明度才算很暗
_COOL, _WARM = 14.0, 8.5  # 暗部往冷、亮部往暖最多转多少度
_COLD_HUE, _WARM_HUE = 275.0, 85.0
_EARTH = 14.0  # 黄褐色往暖里最多转多少度
_GREY_TINT = 0.017  # 灰的亮部染暖、暗部染冷，最多染这么多
_NEAR_HUE = 38.0  # 色相差这么多度、明度差 _NEAR_LIGHT，算「一档」远
_NEAR_LIGHT = 0.22
_LEVEL = 0.25  # 往参考色靠时，明度只让这么多：谁亮谁暗是画面自己的
_KEEP_APART = 0.6  # 原来差 d 的两种颜色，调完至少还差 0.6 d
_PULL_APART = (1.5, 0.012)  # 只提纯时，也不能超过 1.5 d + 0.012
_PULL_APART_REF = (3.0, 0.03)  # 跟参考图时放宽：灰白的石台变桃色、淡蓝的天空变蓝，这样拉开正是想要的
_NOTICE = (0.02, 0.16)  # 只管原来的差在这个范围里的：再小本来就看不出，再大怎么调都分得开


def parse_palette(value) -> list[str]:
    """参考色：「#7a2a28,#f0a077」这样的字符串或列表 → 规整的十六进制列表；认不出的、重复的去掉，最多 _MOST 种。"""
    if isinstance(value, str):
        value = re.split(r"[\s,;]+", value)
    out: list[str] = []
    for item in value if isinstance(value, (list, tuple)) else []:
        found = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(item).strip())
        if found and "#" + found[1].lower() not in out:
            out.append("#" + found[1].lower())
    return out[:_MOST]


def active(params: dict) -> bool:
    return float(params.get("grade_vivid", 0.0)) > 0 or (bool(params.get("grade_ref")) and float(params.get("grade_mix", 0.0)) > 0)


def _lab(colors: list[str]) -> np.ndarray:
    rgb = np.array([[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in colors], np.float32)
    return srgb_to_oklab(rgb.reshape(1, -1, 3) / 255.0)[0].astype(np.float64)


def _shown(lab: np.ndarray) -> np.ndarray:
    """收到 sRGB 能显示的范围里：只收彩度，明度和色相不动（逐通道截断会偏色）。返回 0–255 的整数颜色。"""
    lab = np.asarray(lab, np.float64)
    keep = np.linspace(1.0, 0.0, 41)
    tries = np.repeat(lab[:, None], len(keep), axis=1)
    tries[:, :, 1:] *= keep[None, :, None]
    rgb = oklab_to_srgb(tries.astype(np.float32))
    fits = (rgb.min(axis=2) > -0.003) & (rgb.max(axis=2) < 1.003)
    fits[:, -1] = True
    return np.clip(np.round(rgb[np.arange(len(lab)), fits.argmax(axis=1)] * 255.0), 0, 255).astype(np.uint8)


def _hex(rgb: np.ndarray) -> list[str]:
    return ["#" + "".join(f"{int(v):02x}" for v in row) for row in rgb]


def _step(x, low: float, high: float):
    t = np.clip((np.asarray(x, np.float64) - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _turn(target, hue):
    """从 hue 到 target 的有向角差（度），−180…180。"""
    return (np.asarray(target) - hue + 180.0) % 360.0 - 180.0


def _polar(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return lab[:, 0], np.hypot(lab[:, 1], lab[:, 2]), np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0


def _full(light, hue):
    """这个明度、色相上插画常用的彩度：中间明度最高，两头低；黄、橄榄色少一些（提多了发脏），浅的蓝紫也少一些（天空会变成淡紫）。"""
    olive = np.exp(-((_turn(98.0, hue) / 32.0) ** 2))
    lilac = np.exp(-((_turn(288.0, hue) / 26.0) ** 2)) * _step(light, 0.55, 0.8)
    return (0.115 - 0.035 * olive - 0.05 * lilac) * np.clip(1.0 - np.abs(light - 0.55) / 0.62, 0.0, 1.0) ** 0.6


def _vivid(lab: np.ndarray, strength, tint_greys: bool) -> np.ndarray:
    """提纯。strength：每种颜色各自的力度（数组）或一个数。"""
    light, chroma, hue = _polar(lab)
    s = np.broadcast_to(np.asarray(strength, np.float64), light.shape)
    colored = _step(chroma, *_GREY)
    full = np.maximum(_full(light, hue), 0.02)
    more = chroma + s * _LIFT * colored * np.maximum(full - chroma, 0.0)
    lifted = light + s * _OPEN * _step(chroma / full, 0.3, 0.8) * np.maximum(_DARK - light, 0.0)
    shade, shine = _step(0.5 - lifted, 0.0, 0.3), _step(lifted - 0.6, 0.0, 0.3)
    # 用正弦：正对面的色相不转，两侧不会一个往左一个往右跳开
    turned = hue + s * colored * (_COOL * shade * np.sin(np.radians(_COLD_HUE - hue)) + _WARM * shine * np.sin(np.radians(_WARM_HUE - hue)))
    # 不亮不绿的黄褐色（木头、皮毛、泥土）往暖里转一点，不然一提彩就发绿
    turned = turned - s * colored * _EARTH * np.exp(-((_turn(90.0, hue) / 14.0) ** 2)) * _step(0.75 - light, 0.0, 0.2)
    a, b = more * np.cos(np.radians(turned)), more * np.sin(np.radians(turned))
    if tint_greys:  # 灰的暗部带一点冷、亮部带一点暖；整张都是黑白的照片不染
        b = b + s * (1.0 - colored) * _GREY_TINT * (_step(lifted - 0.7, 0.0, 0.2) - _step(0.4 - lifted, 0.0, 0.2))
    return np.stack([lifted, a, b], axis=1)


def _toward(lab: np.ndarray, palette: np.ndarray, strength) -> np.ndarray:
    """往参考色靠。strength 同 _vivid。"""
    light, chroma, hue = _polar(lab)
    s = np.broadcast_to(np.asarray(strength, np.float64), light.shape)[:, None]
    p_light, p_chroma, p_hue = _polar(palette)
    dark, bright = palette[p_light.argmin()], palette[p_light.argmax()]
    along = np.clip((light - dark[0]) / max(bright[0] - dark[0], 0.05), 0.0, 1.0)[:, None]
    # 比参考色里最暗的还暗：染得按比例少，黑毛衣不会变成刺眼的蓝
    depth = np.clip(light / max(dark[0], 0.05), 0.0, 1.0)[:, None]
    grey = np.concatenate([light[:, None], dark[1:] * depth * (1.0 - along) + bright[1:] * along], axis=1)
    vivid = p_chroma > 0.035
    out = grey
    if vivid.any():
        p, p_hue, level = palette[vivid], p_hue[vivid], float(np.percentile(p_chroma[vivid], 80))
        # 越灰的颜色，色相越不算数
        off = _turn(p_hue[None, :], hue[:, None]) * np.minimum(chroma / 0.05, 1.0)[:, None]
        far = ((light[:, None] - p[None, :, 0]) / _NEAR_LIGHT) ** 2 + (off / _NEAR_HUE) ** 2
        near = far.min(axis=1)
        share = np.exp(-(far - near[:, None]) / 0.3)
        goal = (share[:, :, None] * p[None]).sum(axis=1) / share.sum(axis=1)[:, None]
        pull = np.exp(-np.maximum(near - 1.4, 0.0) / 2.2)[:, None]
        moved = lab + pull * (goal - lab)
        # 鲜艳的不压灰；参考图本身就是淡雅的，才跟着淡下来
        own = max(float(np.percentile(chroma, 90)), 1e-3)
        muted = min(level / own, 1.0)
        floor = chroma * (muted + (0.9 - muted) * _step(level, 0.06, 0.10) if muted < 0.9 else muted)
        size = np.hypot(moved[:, 1], moved[:, 2])
        grow = np.maximum(floor / np.maximum(size, 1e-3), 1.0)
        moved[:, 1:] *= np.minimum(grow, 4.0)[:, None]
        moved[:, 0] = light + _LEVEL * pull[:, 0] * (goal[:, 0] - light)
        colored = _step(chroma, 0.02, 0.05)[:, None]
        out = colored * moved + (1.0 - colored) * grey
    return lab + s * (out - lab)


def _hold_apart(lab: np.ndarray, run, most: tuple[float, float]) -> np.ndarray:
    """run(每种颜色的力度) → 调好的颜色。原来分得开的两种，调完差得不到原来的 _KEEP_APART，或者拉开得超过 most：
    各减一点力度再来。按真正显示出来的颜色（收过彩度、取过整）算。返回 0–255 的整数颜色。"""
    gap = np.linalg.norm(lab[:, None] - lab[None], axis=2)
    watch = (gap >= _NOTICE[0]) & (gap <= _NOTICE[1])
    limit = np.where(gap <= _NOTICE[1], most[0] * gap + most[1], np.inf)
    force = np.ones(len(lab))
    for _ in range(32):
        out = _shown(run(force))
        seen = srgb_to_oklab(out[None].astype(np.float32) / 255.0)[0].astype(np.float64)
        now = np.linalg.norm(seen[:, None] - seen[None], axis=2)
        wrong = (watch & (now < _KEEP_APART * gap)) | (now > limit)
        if not wrong.any():
            break
        force = np.where(wrong.any(axis=1), force * 0.85, force)
    return out


def grade(colors: list[str], shares: list[float], params: dict, extra: list[str] | None = None) -> dict[str, str]:
    """画面里的颜色（十六进制）和各占多少 → {原来的颜色: 调好的颜色}。extra：线条、渐变端点这些不占面积的颜色，跟着同一套映射走。"""
    colors = list(dict.fromkeys(c.lower() for c in colors))
    others = [c for c in dict.fromkeys(c.lower() for c in extra or []) if c not in colors]
    if not active(params) or not colors:
        return {c: c for c in colors + others}
    vivid = float(params.get("grade_vivid", 0.0))
    palette = parse_palette(params.get("grade_ref", ""))
    mix = float(params.get("grade_mix", 0.0)) if palette else 0.0
    palette_lab = _lab(palette) if palette else None
    lab = _lab(colors)
    weight = np.asarray(shares, np.float64)[: len(colors)]
    weight = weight / max(float(weight.sum()), 1e-9) if len(weight) == len(colors) else np.full(len(colors), 1.0 / len(colors))
    tint = float(weight[np.hypot(lab[:, 1], lab[:, 2]) < _MONO].sum()) < 0.97

    def run(part: np.ndarray, force) -> np.ndarray:
        out = _vivid(part, vivid * force, tint) if vivid > 0 else part
        return _toward(out, palette_lab, mix * force) if mix > 0 else out

    done = dict(zip(colors, _hex(_hold_apart(lab, lambda force: run(lab, force), _PULL_APART_REF if mix > 0 else _PULL_APART))))
    if others:
        # 参考色的「淡雅」是对整幅画的颜色算的：线条和色块一起映射，只取线条那几行
        both = np.concatenate([lab, _lab(others)])
        done.update(zip(others, _hex(_shown(run(both, np.ones(len(both))))[len(lab) :])))
    return done


def read_palette(rgb: np.ndarray, most: int = 6) -> list[str]:
    """从一张图里取出主要的几种颜色，从多到少。先抹掉纸纹、噪点，再在 OKLab 里聚类；没有随机数，同一张图每次一样。"""
    import cv2

    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    scale = 240.0 / max(rgb.shape[:2])
    if scale < 1.0:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = srgb_to_oklab(cv2.medianBlur(rgb[..., :3], 5).astype(np.float32) / 255.0).reshape(-1, 3).astype(np.float64)
    # 起点：先数格子（边长 0.05），每次取最多的一格，再把离它不到 0.1 的都划掉
    cell, index, count = np.unique(np.floor(lab / 0.05).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    middle = np.stack([np.bincount(index.ravel(), lab[:, k]) for k in range(3)], axis=1) / count[:, None]
    left = count.astype(np.float64)
    seeds = []
    while len(seeds) < most and left.max() > 0:
        # 小而鲜艳的点缀色也要，按彩度多算一些
        best = int((left * (1.0 + 8.0 * np.hypot(middle[:, 1], middle[:, 2]))).argmax())
        near = np.linalg.norm(middle - middle[best], axis=1) < 0.1
        if left[near].sum() < 0.004 * len(lab):
            left[near] = 0.0
            continue
        seeds.append(middle[best])
        left[near] = 0.0
    center = np.array(seeds)
    for _ in range(12):
        own = np.linalg.norm(middle[:, None] - center[None], axis=2).argmin(axis=1)
        total = np.bincount(own, count, len(center))
        moved = np.stack([np.bincount(own, count * middle[:, k], len(center)) for k in range(3)], axis=1)
        center = np.where(total[:, None] > 0, moved / np.maximum(total, 1)[:, None], center)
    order = np.argsort(-total)
    return parse_palette(_hex(_shown(center[order])))


def contrast(first: str, second: str) -> float:
    """两种颜色的差（OKLab 欧氏距离），测试和统计用。"""
    a, b = _lab([first, second])
    return float(math.dist(a, b))

"""画脸（可选，研究分支，默认关闭）：知道眉、眼、唇在哪里之后，用几块干净的形状把它们画出来，底下的皮肤理成一块底色加至多一块阴影。

输入是每张脸的 478 个关键点（来自 backend/find_faces.py 的小模型）。这里不碰模型，全部是传统图像处理。
没有脸、或开关没开（faces=0）时，整条管线与没有这个模块时逐字节相同。

- 量（study，提取时，看原图）：把脸摆正、放大到统一大小，逐样问「看得见吗」：太小、失焦的脸整张不管；全侧脸只放大、不画；
  两只眼睛周围都不是皮肤的颜色，就是戴着墨镜；嘴的颜色不像嘴唇，就是口罩；从外面伸到嘴上的东西（棒棒糖、吸管），嘴让开它的轮廓；
  绕着两只眼各有一圈细线，才是透明镜片的眼镜。看得见的，形状由关键点定：眼皮、唇线各一两段曲线，眉毛是中间粗两头尖的一笔，
  鼻子是背光的一侧加两小笔鼻孔。颜色取自原图。
- 理顺皮肤（calm，绘制时，配色之后）：脸上像皮肤的碎块、以及被新画的五官替换掉的碎块，合在一起重新分成两档明暗，交界是一条
  理顺了的长曲线。头发、眼镜、胡子、手和脸以外的地方不动。
- 画（shapes，绘制时，几何之后、调色之前）：五官自成一组可编辑的路径，叠在脸上。颜色优先用画面里已有的，不够才另开，
  整幅画（连五官）仍不超过 pal_colors + pal_detail_colors 种。
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage

from color_space import srgb_to_oklab

FACE_DEFAULTS = {"faces": 0}
FACE_RANGES = {"faces": (0, 1)}
FACE_INTS = {"faces"}

# ---------- 关键点编号（MediaPipe 478 点）；左右按画面上的左右 ----------

_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132,
         93, 234, 127, 162, 21, 54, 103, 67, 109]
# 每只眼：上眼皮、下眼皮（都从外眼角到内眼角）、双眼皮的褶（同向）、眼珠中心、眼珠一圈、眼睛周围一圈皮肤
_EYES = (
    {"up": [33, 246, 161, 160, 159, 158, 157, 173, 133], "low": [33, 7, 163, 144, 145, 153, 154, 155, 133], "fold": [247, 30, 29, 27, 28, 56, 190],
     "iris": 468, "rim": [469, 470, 471, 472],
     "ring": [113, 225, 224, 223, 222, 221, 189, 244, 233, 232, 231, 230, 229, 228, 31, 226]},
    {"up": [263, 466, 388, 387, 386, 385, 384, 398, 362], "low": [263, 249, 390, 373, 374, 380, 381, 382, 362], "fold": [467, 260, 259, 257, 258, 286, 414],
     "iris": 473, "rim": [474, 475, 476, 477],
     "ring": [342, 445, 444, 443, 442, 441, 413, 464, 453, 452, 451, 450, 449, 448, 261, 446]},
)
# 每条眉：上沿、下沿，都从眉头（靠鼻子）到眉尾
_BROWS = (([107, 66, 105, 63, 70], [55, 65, 52, 53, 46]), ([336, 296, 334, 293, 300], [285, 295, 282, 283, 276]))
# 嘴：外上、外下、内上、内下，都从画面左到右
_LIP_UP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
_LIP_LOW = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
_GAP_UP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
_GAP_LOW = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
# 本来就是皮肤的几处：额头、两颊、鼻梁、下巴
_BARE = ([109, 10, 338, 337, 9, 108], [116, 117, 118, 101, 205, 50, 123], [345, 346, 347, 330, 425, 280, 352], [193, 417, 351, 6, 122],
         [201, 200, 421, 428, 199, 208])
# 鼻翼底：左、右，都从外到内
_WINGS = ([64, 98, 97], [294, 327, 326])
# 鼻梁的棱线（从上到下）；鼻子左、右两侧的边（从上到鼻翼）；鼻底（从左到右）
_RIDGE = [6, 197, 195, 5, 4, 1, 94]
_FLANKS = ([6, 196, 236, 131, 48, 64], [6, 419, 456, 360, 278, 294])
_TEMPLES = (127, 356)  # 太阳穴：画面左、右
# 鼻子和上唇之间的一条线，从画面左到右；它中间五个点往上对着的鼻底
_ABOVE_LIP = [186, 92, 165, 167, 164, 393, 391, 322, 410]
_NOSE_BASE = [98, 97, 2, 326, 327]

# ---------- 量 ----------

_TINY, _TINY_PX = 36.0, 40.0  # 脸小于这么多就不管：画面长边 1024 时的宽度；原图里的像素
_SURE, _YAW = 6.0, 50.0  # 关键点模型的把握到前者（同 find_faces.SURE）、转过去不到后者（度）才画五官
_BLUR = 0.040  # 细部反差 ÷ 整体反差低于它：失焦的脸（倒影、背景里的人），放大也没有东西
_FINE = 400  # 摆正的脸：每单位多少像素
_HALF = 0.80  # 取到中心两侧各这么多单位
_COVER_TINT, _COVER_DARK, _COVER = 0.04, 0.40, 0.45  # 眼睛周围：色味差过第一个、或比皮肤暗过第二个的像素超过第三个，算被遮住
_COVER_ONE = 0.70  # 另一只眼露着时，超过它才算
_SHUT = 0.13  # 眼睛张开的高 ÷ 宽低于它，画成闭着的
_WAVES = 3  # 镜框的形状留几个谐波：近乎椭圆，方框也画得圆一些
_RAYS, _RIM, _RIM_LOW, _RIM_LINE = 72, 0.80, 0.75, 0.08  # 镜框：绕眼睛一圈看多少个方向；线至少绕满一圈的、下半圈的这么多，中位反差至少这么大
_HAIRY = 0.20  # 比皮肤暗这么多的像素当作胡子
_DIM = 0.87  # 平光的脸上，鼻子背光的一侧、眼皮的明度是皮肤的这么多倍
_HOLLOW = 0.09  # 鼻孔比鼻子底下整块的中位明度至少暗这么多
_BROW_SEEN = 0.045  # 眉毛比两边的皮肤暗这么多（OKLab 明度）才算看得清，再淡就画得淡
_LIP_SEEN, _LIP_SHOWN = 0.030, 0.06  # 唇色与皮肤差到前者才画唇；画的时候至少拉开到后者
_LIP_GREENER, _LIP_LIGHTER = 0.015, 0.06  # 嘴唇总比皮肤红、不比受光的皮肤亮；差过这么多就不是嘴唇（量过 74 张人脸：至多 0.010、0.038）
_BRIGHTEST = 0.87  # 受光的皮肤最亮到这里
_GAP = 0.045  # 嘴张开的高 ÷ 宽低于它，画一条嘴缝
_ALL_TEETH = 0.62  # 牙占到嘴里的这么深，就整个画成牙
_BLOCK_IN, _BLOCK_OUT = 0.030, 0.015  # 嘴前面有东西：同一块异色占嘴唇的、占嘴边皮肤的比例都超过
_BLOCK_MOST = 0.35  # 挡住整张嘴的这么多以上，就不画嘴
_GROW = 0.25  # 放大的框比脸的框每边宽这么多：带上头发、下巴
LEVEL = 0.35  # 脸的窗口里至少概括这么多（gen_level）：放大之后头发、衣服会分出一丝一缕


class _Frame:
    """摆正的坐标系：两眼连线水平、向右，原点在脸廓中心，单位是脸廓外接框宽、高的几何平均。"""

    def __init__(self, points: np.ndarray):
        eye = points[263] - points[33]
        angle = math.atan2(eye[1], eye[0])
        self.turn = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
        flat = points[_OVAL] @ self.turn.T
        low, high = flat.min(axis=0), flat.max(axis=0)
        self.unit = max(math.sqrt(float(np.prod(high - low))), 1e-6)
        self.origin = ((low + high) / 2.0) @ self.turn

    def to(self, points) -> np.ndarray:
        return (np.asarray(points, np.float64) - self.origin) @ self.turn.T / self.unit

    def back(self, points) -> np.ndarray:
        return np.asarray(points, np.float64) * self.unit @ self.turn + self.origin


class _Look:
    """摆正、放大到统一大小的脸（OKLab），量颜色和深浅用。坐标是 _Frame 的单位。"""

    def __init__(self, rgb: np.ndarray, frame: _Frame):
        side = int(2 * _HALF * _FINE)
        corners = frame.back(np.array([[-_HALF, -_HALF], [_HALF, -_HALF], [-_HALF, _HALF]]))
        source, step = rgb, frame.unit / _FINE
        if step > 1.5:
            source = cv2.resize(rgb, None, fx=1.2 / step, fy=1.2 / step, interpolation=cv2.INTER_AREA)
            corners = corners * [source.shape[1] / rgb.shape[1], source.shape[0] / rgb.shape[0]]
        matrix = cv2.getAffineTransform(np.array([[0, 0], [side, 0], [0, side]], np.float32), corners.astype(np.float32))
        crop = cv2.warpAffine(source, matrix, (side, side), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        self.raw = srgb_to_oklab(crop.astype(np.float32) / 255.0)
        self.lab = cv2.GaussianBlur(self.raw, (0, 0), 1.2)
        self.side = side

    def pixel(self, points) -> np.ndarray:
        return (np.asarray(points, np.float64) + _HALF) * _FINE

    def mask(self, *polygons, grow: float = 0.0) -> np.ndarray:
        out = np.zeros((self.side, self.side), np.uint8)
        for polygon in polygons:
            cv2.fillPoly(out, [np.round(self.pixel(polygon) * 16.0).astype(np.int32)], 1, cv2.LINE_8, 4)
        reach = int(round(abs(grow) * _FINE))
        if reach:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
            out = cv2.dilate(out, kernel) if grow > 0 else cv2.erode(out, kernel)
        return out > 0

    def light(self, points: np.ndarray) -> np.ndarray:
        at = self.pixel(points).astype(np.float32) - 0.5
        return cv2.remap(self.lab[..., 0], at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def color(self, where: np.ndarray, low: float = 0.0, high: float = 1.0) -> np.ndarray | None:
        """where 里明度排在 [low, high] 之间的像素的中位色；像素太少时为 None。"""
        values = self.lab[where].astype(np.float64)
        if len(values) < 12:
            return None
        if low > 0.0 or high < 1.0:
            first, last = np.quantile(values[:, 0], [low, high])
            values = values[(values[:, 0] >= first) & (values[:, 0] <= last)]
        return np.median(values, axis=0)


# ---------- 曲线：一段三次曲线是 4×2 的数组（起点、两个手柄、终点），一条曲线是若干段 ----------


def _fit(points, start=None, stop=None) -> np.ndarray:
    """一段三次曲线，最小二乘贴着一串点，两端固定。start、stop：两端的切线方向（可选，都指向前进方向）。"""
    pts = np.asarray(points, np.float64)
    first, last = pts[0], pts[-1]
    span = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    t = span / max(span[-1], 1e-12)
    out = np.stack([first, first + (last - first) / 3.0, last - (last - first) / 3.0, last])
    if len(pts) < 3:
        return out
    ways = [np.eye(2) if way is None else np.asarray(way, np.float64)[None] / max(float(np.hypot(*way)), 1e-12) for way in (start, stop)]
    signs = (1.0, -1.0)
    for _ in range(5):
        base = _weights(t)
        rest = pts - base[:, :1] * first - base[:, 3:] * last - (base[:, 1:2] * first + base[:, 2:3] * last)
        columns = [(sign * base[:, 1 + k, None] * way[None]).reshape(-1) for k, (rows, sign) in enumerate(zip(ways, signs)) for way in rows]
        system = np.stack(columns, axis=1)
        # 很弱的约束：没有把握的方向上手柄长取弦长的三分之一
        soft = 1e-3 * np.eye(system.shape[1])
        wish = np.concatenate([(1.0 if k == 0 else -1.0) * rows @ (last - first) / 3.0 if len(rows) == 2 else np.array([np.hypot(*(last - first)) / 3.0])
                               for k, rows in enumerate(ways)])
        found = np.linalg.solve(system.T @ system + soft, system.T @ rest.reshape(-1) + soft @ wish)
        cut = len(ways[0])
        reach = np.hypot(*(last - first))
        arms = [found[:cut], found[cut:]]
        arms = [np.clip(arm, 0.08 * reach, 0.9 * reach) if len(arm) == 1 else arm for arm in arms]
        out = np.stack([first, first + arms[0] @ ways[0], last - arms[1] @ ways[1], last])
        dense = _along(out, 60)
        near = ((pts[:, None] - dense[None]) ** 2).sum(axis=2).argmin(axis=1) / 59.0
        near[0], near[-1] = 0.0, 1.0
        t = np.maximum.accumulate(near)
    return out


def _weights(t: np.ndarray) -> np.ndarray:
    u = 1.0 - t
    return np.stack([u**3, 3 * u * u * t, 3 * u * t * t, t**3], axis=1)


def _along(seg: np.ndarray, count: int) -> np.ndarray:
    return _weights(np.linspace(0.0, 1.0, count)) @ seg


def _dense(curve: list, count: int = 24) -> np.ndarray:
    """一条曲线展成折线。"""
    return np.concatenate([_along(seg, count)[0 if k == 0 else 1 :] for k, seg in enumerate(curve)])


def _flip(curve: list) -> list:
    return [seg[::-1] for seg in reversed(curve)]


def _through(points, keys: list[int]) -> list:
    """经过一串点里的几个（keys，含首尾），中间接得顺滑；每段贴着它两头之间的那几个点。"""
    pts = np.asarray(points, np.float64)
    ways: list = [None] * len(keys)
    for k in range(1, len(keys) - 1):
        ways[k] = pts[min(keys[k] + 1, len(pts) - 1)] - pts[max(keys[k] - 1, 0)]
    return [_fit(pts[a : b + 1], ways[k], ways[k + 1]) for k, (a, b) in enumerate(zip(keys[:-1], keys[1:]))]


def _taper(line: np.ndarray, thick, above: float = 1.0, below: float = 0.0) -> list:
    """中间粗两头尖的一笔：line 是一串点，thick 是每个点处的粗细；above、below 是往左手边、右手边各占多少。返回闭合的曲线。"""
    way = np.gradient(line, axis=0)
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-12)[:, None]
    side = np.stack([way[:, 1], -way[:, 0]], axis=1)  # y 朝下：前进方向的左手边是上面
    thick = np.asarray(thick, np.float64)[:, None]
    return [_fit(line + side * thick * above), _fit((line - side * thick * below)[::-1])]


def _band(line: np.ndarray, thick: float, parts: int) -> list:
    """一样粗细的一条带子，两头是平的；每一边分 parts 段。返回闭合的曲线。"""
    way = np.gradient(line, axis=0)
    side = np.stack([way[:, 1], -way[:, 0]], axis=1) / np.maximum(np.linalg.norm(way, axis=1), 1e-12)[:, None] * 0.5 * thick
    keys = np.linspace(0, len(line) - 1, parts + 1).round().astype(int).tolist()
    over, under = _through(line + side, keys), _through((line - side)[::-1], keys)
    return over + [_fit(np.stack([over[-1][3], under[0][0]]))] + under + [_fit(np.stack([under[-1][3], over[0][0]]))]


def _circle(center, radius: float) -> list:
    k = 0.5522847498 * radius
    x, y = float(center[0]), float(center[1])
    turns = [(radius, 0.0), (0.0, radius), (-radius, 0.0), (0.0, -radius)]
    out = []
    for (ax, ay), (bx, by) in zip(turns, turns[1:] + turns[:1]):
        out.append(np.array([[x + ax, y + ay], [x + ax + bx * k / radius, y + ay + by * k / radius],
                             [x + bx + ax * k / radius, y + by + ay * k / radius], [x + bx, y + by]]))
    return out


def _clipped(curve: list, window: np.ndarray) -> list | None:
    """闭合曲线只留落在 window（多边形）里的部分，重新描成几段。整个在里面时原样返回，整个在外面时为 None。"""
    from shapely.geometry import Polygon

    whole, hole = Polygon(_dense(curve)), Polygon(window)
    if not whole.is_valid or not hole.is_valid:
        whole, hole = whole.buffer(0), hole.buffer(0)
    kept = whole.intersection(hole)
    if kept.is_empty:
        return None
    if kept.geom_type != "Polygon":
        kept = max((part for part in getattr(kept, "geoms", []) if part.geom_type == "Polygon"), key=lambda part: part.area, default=None)
        if kept is None:
            return None
    if kept.area >= 0.999 * whole.area:
        return curve
    return _traced(np.asarray(kept.exterior.coords)[:-1])


def _traced(ring: np.ndarray, corner: float = 28.0) -> list:
    """一圈密的点 → 几段曲线：尖角处断开，长的弧再分段。"""
    size = math.sqrt(float(np.prod(np.ptp(ring, axis=0))) + 1e-18)
    ring = ring[np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1) > 1e-3 * size]
    count = len(ring)
    before, after = ring - np.roll(ring, 1, axis=0), np.roll(ring, -1, axis=0) - ring
    turn = np.abs((np.degrees(np.arctan2(after[:, 1], after[:, 0]) - np.arctan2(before[:, 1], before[:, 0])) + 180.0) % 360.0 - 180.0)
    marks = np.flatnonzero(turn >= corner).tolist()
    if len(marks) < 2:
        marks = [marks[0] if marks else 0, (marks[0] if marks else 0) + count // 2]
        marks = sorted(m % count for m in marks)
    out = []
    for a, b in zip(marks, marks[1:] + [marks[0] + count]):
        piece = ring[np.arange(a, b + 1) % count]
        if len(piece) < 2:
            continue
        bend = float(turn[np.arange(a + 1, b) % count].sum()) if b - a > 1 else 0.0
        parts = max(1, math.ceil(bend / 100.0))
        keys = np.unique(np.linspace(0, len(piece) - 1, parts + 1).round().astype(int)).tolist()
        out += _through(piece, keys)
    return out


# ---------- 一张脸：看得见什么，画成什么 ----------


def study(rgb: np.ndarray, found: list[dict], size: tuple[int, int]) -> list[dict]:
    """rgb：原图（uint8）；found：find_faces.find 的结果；size：全图的显示尺寸。返回能存进场景的列表，每张脸：
    box 脸的框、oval 脸廓、sure 有多大把握是人脸（见 find_faces.find）、skin 皮肤的几种颜色（_skin）、masked 眼睛是不是被墨镜遮住、parts 五官的形状（[{"name", "curve", "color"}]）、
    zones 被五官替换的地方、soft 鼻子（碎块照样并掉，但深浅仍算数：脸的阴影常沿着鼻梁走）、guards 看不清所以没有重画的五官
    （原来的碎块不许动）。坐标都是相对画面的（0–1）。
    太小、失焦的不在里面；不能画五官的（全侧脸）skin 为 None、parts 为空，只用来放大。"""
    rgb = np.asarray(rgb)[..., :3]
    scale = np.array([rgb.shape[1], rgb.shape[0]], np.float64)
    out = []
    for item in found:
        points = np.asarray(item["points"], np.float64) * scale
        box = item["box"]
        if (box[2] - box[0]) * size[0] * 1024.0 / max(size) < _TINY or item["px"] < _TINY_PX:
            continue
        frame = _Frame(points)
        look = _Look(rgb, frame)
        q = frame.to(points)
        oval = look.mask(q[_OVAL])
        if not oval.any() or _softness(look, oval) < _BLUR:
            continue
        depth = np.asarray(item["depth"], np.float64) * scale[0]
        yaw = math.degrees(math.atan2(depth[454] - depth[234], float(np.hypot(*(points[454] - points[234])))))
        parts, zones, guards, soft, skin, masked = [], [], [], [], None, False
        if item["sure"] >= _SURE and abs(yaw) <= _YAW:
            parts, zones, guards, soft, skin, masked = _features(look, q)
            parts = _within_canvas(parts, frame.to(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * scale))

        def place(points):
            return (frame.back(points) / scale).astype(np.float64)

        out.append({
            "box": tuple(float(v) for v in box), "oval": place(q[_OVAL]), "skin": skin, "masked": masked, "sure": float(item["sure"]),
            "zones": [place(zone) for zone in zones], "guards": [place(guard) for guard in guards], "soft": [place(zone) for zone in soft],
            "parts": [{"name": name, "curve": [place(seg) for seg in curve], "color": [float(v) for v in color]} for name, curve, color in parts],
        })
    return out


def _softness(look: _Look, oval: np.ndarray) -> float:
    fine, coarse = (cv2.GaussianBlur(look.raw[..., 0], (0, 0), s * _FINE / 100.0) for s in (0.5, 1.0))
    return float((fine - coarse)[oval].std() / max(float(coarse[oval].std()), 1e-6))


def _features(look: _Look, q: np.ndarray) -> tuple[list, list, list, list, dict | None, bool]:
    """返回 (形状 [(名字, 闭合曲线, 颜色)], 被替换的地方, 没有重画的地方, 鼻子的地方（都是 [多边形]）, 皮肤, 眼睛有没有被遮住)。
    q：摆正坐标里的关键点。"""
    busy = [q[eye["ring"]] for eye in _EYES] + [np.concatenate([q[up], q[low][::-1]]) for up, low in _BROWS] + [q[_LIP_UP + _LIP_LOW[::-1]]]
    skin = _skin(look, look.mask(q[_OVAL], grow=-0.02) & ~look.mask(*busy, grow=0.02), [_hull(q[patch]) for patch in _BARE])
    if skin is None:
        return [], [], [], [], None, False
    middle = np.array(skin["middle"])
    # 比底色暗一档的皮肤：有阴影的脸就用阴影色，平光的脸另定一种，画鼻子背光的一侧和眼皮
    shade = np.array([middle[0] * _DIM, *(1.08 * middle[1:])]) if skin["shade"] is None else np.array(skin["shade"])
    parts, zones, guards, soft = [], [], [], []
    open_eyes = [eye for eye, hidden in zip(_EYES, _covered(look, q, middle)) if not hidden]
    seen = [_brow(look, q[up], q[low]) if eye in open_eyes else None for eye, (up, low) in zip(_EYES, _BROWS)]
    mouth, things = _mouth(look, q, skin)
    guards += [_hull(thing) for thing in things]
    if mouth:
        parts += mouth
        zones.append(_hull(np.concatenate([q[_LIP_UP + _LIP_LOW], *[_dense(curve) for _name, curve, _color in mouth]])))
        hair = _moustache(look, q, middle)
        if hair is not None:
            parts.append(hair)
            zones.append(_hull(_dense(hair[1])))
    else:
        guards.append(_hull(q[_LIP_UP + _LIP_LOW]))
    nose = _nose(look, q, skin, shade)
    if any(name == "moustache" for name, _curve, _color in parts):
        nose = [part for part in nose if part[0] != "nose"]  # 胡子盖住鼻孔
    parts = nose + parts
    if nose:
        soft.append(_hull(np.concatenate([q[_FLANKS[0] + _FLANKS[1] + _WINGS[0] + _WINGS[1]], *[_dense(curve) for _name, curve, _color in nose]])))
    paint = _eye_colors(look, q, open_eyes, skin)
    for eye, (up, low) in zip(_EYES, _BROWS):
        if eye not in open_eyes or paint is None:
            guards.append(_hull(np.concatenate([q[eye["ring"]], q[up], q[low]])))
            continue
        drawn = _eye(q, eye, paint)
        parts += _lid(q, eye, shade) + drawn if drawn else []
        zones.append(_hull(np.concatenate([q[eye["ring"]], *[_dense(curve) for _name, curve, _color in drawn]])))
    for (up, low), curve, color in zip(_BROWS, *_brow_pair(seen, skin)):
        if curve is not None:
            parts.append(("brow", curve, color))
            zones.append(_hull(np.concatenate([q[up], q[low], _dense(curve)])))
    if len(open_eyes) == 2:
        frame = _spectacles(look, q, middle)
        parts += frame
        zones += [_hull(np.concatenate([_dense(curve) for _name, curve, _color in frame[k : k + 2]])) for k in (0, 2) if frame]
    return parts, zones, guards, soft, skin, len(open_eyes) < 2


def _hull(points: np.ndarray) -> np.ndarray:
    return cv2.convexHull(points.astype(np.float32))[:, 0].astype(np.float64)


def _skin(look: _Look, where: np.ndarray, patches: list) -> dict | None:
    """皮肤的颜色：middle 中间色、lit 受光的底色、shade 阴影（明暗差得不多时为 None）、cut 两档的分界明度。
    patches：额头、脸颊这些本来就是皮肤的地方。口罩、墨镜、头发会盖住其中几处：先挑出颜色像皮肤的，再取彼此最接近的一群。"""
    seeds = [color for color in (look.color(look.mask(patch)) for patch in patches) if color is not None]
    fleshy = [color for color in seeds if _fleshy(color)]
    seeds = np.array(fleshy or [color for color in seeds if 0.2 < color[0] < 0.95 and math.hypot(*color[1:]) < 0.02])
    if not len(seeds):
        return None
    alike = (np.linalg.norm(seeds[:, None, 1:] - seeds[None, :, 1:], axis=2) < 0.045) & (np.abs(seeds[:, None, 0] - seeds[None, :, 0]) < 0.3)
    middle = np.median(seeds[alike[int(alike.sum(axis=1).argmax())]], axis=0)
    values = look.lab[where].astype(np.float64)
    for _ in range(3):  # 去掉头发、眼镜、胡子
        keep = (np.hypot(values[:, 1] - middle[1], values[:, 2] - middle[2]) < 0.05) & (np.abs(values[:, 0] - middle[0]) < 0.3)
        if keep.sum() < 200:
            return None
        middle = np.median(values[keep], axis=0)
    values = values[keep]
    low, high = _two(values[:, 0])
    out = {"middle": middle.tolist(), "lit": middle.tolist(), "shade": None, "cut": 0.5 * (low + high)}
    dark = values[:, 0] < out["cut"]
    if high - low >= _STEP * middle[0] and _PATCH <= dark.mean() <= 1.0 - _PATCH:
        lit, shade = np.median(values[~dark], axis=0), np.median(values[dark], axis=0)
        # 阴影的色味往受光的皮肤靠一半：照片里的阴影常发绿、发灰，画出来像病容
        shade[1:] = 0.5 * shade[1:] + 0.55 * lit[1:]
        # 受光过曝的皮肤会发白：色味至少留中间色的八成，也不亮过 _BRIGHTEST
        lit[1:] *= max(1.0, 0.8 * math.hypot(*middle[1:]) / max(math.hypot(*lit[1:]), 1e-6))
        lit[0] = min(lit[0], max(_BRIGHTEST, middle[0]))
        out.update({"lit": lit.tolist(), "shade": shade.tolist()})
    return out


def _fleshy(color: np.ndarray) -> bool:
    """色相在皮肤的范围里（粉、橙、黄），不是灰的，也不是黑的。"""
    chroma, hue = math.hypot(*color[1:]), math.degrees(math.atan2(color[2], color[1]))
    return color[0] > 0.18 and chroma > 0.018 and -10.0 < hue < 105.0


def _covered(look: _Look, q: np.ndarray, skin: np.ndarray) -> list[bool]:
    """两只眼各有没有被遮住：周围那一圈不是皮肤的颜色，就是墨镜、头发、手。墨镜总是两只一起遮；一只明明露着时，
    另一只多半只是落在暗处，放宽一些——只剩一只眼的脸很怪。"""
    odd = [_odd(look, look.mask(q[eye["ring"]]) & ~look.mask(q[eye["up"] + eye["low"][::-1]], grow=0.02), skin) for eye in _EYES]
    limit = _COVER if min(odd) > _COVER else _COVER_ONE
    return [part > limit for part in odd]


def _foreign(look: _Look, where: np.ndarray, skin: np.ndarray) -> bool:
    """这一片里不是皮肤颜色的像素太多。"""
    return _odd(look, where, skin) > _COVER


def _odd(look: _Look, where: np.ndarray, skin: np.ndarray) -> float:
    """这一片里不是皮肤颜色的像素占多少；看不到什么像素时为 1。"""
    values = look.lab[where]
    if len(values) < 30:
        return 1.0
    odd = (np.hypot(values[:, 1] - skin[1], values[:, 2] - skin[2]) > _COVER_TINT) | (values[:, 0] < skin[0] - _COVER_DARK)
    return float(odd.mean())


def _eye_colors(look: _Look, q: np.ndarray, eyes: list[dict], skin: dict) -> dict | None:
    """两只眼一起量：睫毛、眼白、眼珠各一种颜色。"""
    opening, disc, core = (np.zeros((look.side, look.side), bool) for _ in range(3))
    for eye in eyes:
        opening |= look.mask(q[eye["up"] + eye["low"][::-1]])
        center, radius = q[eye["iris"]], float(np.linalg.norm(q[eye["rim"]] - q[eye["iris"]], axis=1).mean())
        disc |= look.mask(_dense(_circle(center, 1.12 * radius)))
        core |= look.mask(_dense(_circle(center, 0.5 * radius)))
    around = cv2.dilate(opening.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    lash = look.color(around, 0.0, 0.12)
    if lash is None:
        return None
    middle, lit = np.array(skin["middle"]), np.array(skin["lit"])
    lash[0] = max(min(lash[0], middle[0] - 0.15, 0.32), 0.14)
    white = look.color(opening & ~disc, 0.7, 0.98)
    iris = look.color(opening & disc & ~core, 0.2, 0.75)
    white = lit.copy() if white is None else white
    iris = lash.copy() if iris is None else iris
    iris[0] = max(iris[0], lash[0] + 0.05)
    white = _whitened(white, skin)
    white[0] = min(max(white[0], iris[0] + 0.16), 0.97)
    return {"lash": lash, "white": white, "iris": iris}


def _whitened(color: np.ndarray, skin: dict) -> np.ndarray:
    """眼白、牙：比皮肤亮一点、淡得多。照片里它们常罩着影子，照实画出来是脏的。"""
    lit = np.array(skin["lit"])
    faint = 0.45 * math.hypot(*lit[1:]) + 0.004
    # 越暗的脸，眼白和牙越要亮出来
    out = np.array([min(max(color[0], lit[0] + 0.05 + 0.4 * max(0.0, 0.75 - lit[0])), 0.97), color[1], color[2]])
    out[1:] *= min(1.0, faint / max(math.hypot(*out[1:]), 1e-6))
    return out


def _lid(q: np.ndarray, eye: dict, shade: np.ndarray) -> list:
    """上眼皮：从睫毛到褶的一片，用脸的阴影色。没有它，眼睛像贴上去的。"""
    up = q[eye["up"]]
    fold = np.concatenate([up[:1], q[eye["fold"]], up[-1:]])
    return [("lid", _through(fold, [0, 4, 8]) + [_fit(up)[::-1]], shade)]


def _eye(q: np.ndarray, eye: dict, paint: dict) -> list:
    up, low = _fit(q[eye["up"]]), _fit(q[eye["low"]])
    width = float(np.hypot(*(up[3] - up[0])))
    if width < 0.06:
        return []
    top, bottom = _along(up, 41), _along(low, 41)
    s = np.linspace(0.0, 1.0, 40)  # 从外眼角到内眼角
    if float((bottom - top)[:, 1].max()) < _SHUT * width:
        line = _reach(0.5 * (top + bottom), width, 0.04)
        return [("lash", _taper(line, _swell(s, 0.115 * width, 0.42), 0.25, 0.75), paint["lash"])]
    opening = np.concatenate([top, bottom[::-1]])
    center, radius = q[eye["iris"]], float(np.linalg.norm(q[eye["rim"]] - q[eye["iris"]], axis=1).mean())
    radius = min(radius, 0.30 * width)
    out = [("white", [up, low[::-1]], paint["white"])]
    for name, size, color in (("iris", radius, paint["iris"]), ("pupil", 0.46 * radius, paint["lash"])):
        piece = _clipped(_circle(center, size), opening)
        if piece is not None:
            out.append((name, piece, color))
    # 上眼皮的一笔：外侧略粗，往外带出一点，到内眼角收尖
    return out + [("lash", _taper(_reach(top, width, 0.08), _swell(s, 0.115 * width, 0.34), 1.0, 0.0), paint["lash"])]


def _reach(line: np.ndarray, width: float, more: float) -> np.ndarray:
    """眼皮的线从外眼角往外带出一点。line 从外到内。"""
    way = line[0] - line[4]
    way = way / max(float(np.hypot(*way)), 1e-9) + np.array([0.0, -0.25])
    return np.concatenate([[line[0] + way / np.hypot(*way) * more * width], line[2:]])


def _swell(s: np.ndarray, thick: float, peak: float) -> np.ndarray:
    """粗细：两头是尖的，最粗在 peak 处。"""
    return thick * np.sin(np.pi * s ** (math.log(0.5) / math.log(peak))) ** 0.75


def _brow(look: _Look, upper: np.ndarray, lower: np.ndarray) -> dict | None:
    """沿着眉毛走，每一处上下取一条深浅：两头皮肤的连线当底，比底暗的就是眉毛。返回位置、粗细、有多明显、颜色。"""
    line = _along(_fit(0.5 * (upper + lower)), 25)
    way = np.gradient(line, axis=0)
    side = np.stack([way[:, 1], -way[:, 0]], axis=1) / np.maximum(np.linalg.norm(way, axis=1), 1e-12)[:, None]
    side *= np.where(side[:, 1:] > 0, -1.0, 1.0)  # 一律朝上
    band = float(np.median(np.linalg.norm(upper - lower, axis=1)))
    if band < 1e-4:
        return None
    reach = np.linspace(-1.5, 1.5, 31) * band
    light = look.light(line[:, None] + side[:, None] * reach[None, :, None])
    ends = np.stack([light[:, :4].mean(axis=1), light[:, -4:].mean(axis=1)], axis=1)
    base = ends[:, :1] + (ends[:, 1:] - ends[:, :1]) * np.linspace(0.0, 1.0, len(reach))[None]
    dark = np.maximum(base - light - 0.015, 0.0) * np.cos(0.5 * np.pi * reach / (1.6 * band))[None]
    peak, mass = dark.max(axis=1), dark.sum(axis=1)
    if mass.sum() <= 0:
        return None
    shift = float(np.average((dark * reach[None]).sum(axis=1) / np.maximum(mass, 1e-9), weights=mass))
    thick = float(np.median((mass * (reach[1] - reach[0]) / np.maximum(peak, 1e-9))[4:20])) / band
    core = line + side * shift
    color = look.color(look.mask(np.concatenate([core + side * 0.3 * band, (core - side * 0.3 * band)[::-1]])), 0.03, 0.4)
    return None if color is None else {"line": line, "side": side, "band": band, "shift": shift, "thick": thick, "seen": float(np.median(peak)), "color": color}


def _brow_pair(seen: list[dict | None], skin: dict) -> tuple[list, list]:
    """两条眉毛一起定：粗细、颜色相同。看不清的眉毛（金色的、稀疏的）也画，只是画得淡。返回 (每条的曲线或 None, 每条的颜色)。"""
    here = [item for item in seen if item is not None]
    if not here:
        return [None, None], [None, None]
    weight = [item["seen"] + 1e-3 for item in here]
    clear = min(1.0, float(np.mean(weight)) / _BROW_SEEN)
    thick = clear * float(np.average([item["thick"] for item in here], weights=weight)) + (1.0 - clear) * 0.62
    thick = min(max(thick, 0.62), 1.15)
    under = np.array(skin["shade"] or skin["lit"])
    color = here[int(np.argmax(weight))]["color"].copy()
    color[0] = min(color[0], under[0] - 0.12)
    faint = np.array([0.80 * under[0], *(0.9 * under[1:])])
    color = np.array([max(value, 0.16) if k == 0 else value for k, value in enumerate(clear * color + (1.0 - clear) * faint)])
    curves = []
    for item in seen:
        if item is None:
            curves.append(None)
            continue
        # 眉头圆而略窄，前三分之一最粗，到眉尾收尖；看不清时位置听关键点的
        line = item["line"] + item["side"] * item["shift"] * clear
        half = 0.5 * thick * item["band"] * np.interp(np.linspace(0.0, 1.0, 25), [0.0, 0.12, 0.35, 0.7, 1.0], [0.6, 0.88, 1.0, 0.72, 0.05])[:, None]
        top, bottom = _fit(line + item["side"] * half), _fit((line - item["side"] * half)[::-1])
        curves.append([top, _fit(np.stack([top[3], bottom[0]])), bottom, _fit(np.stack([bottom[3], top[0]]))])
    return curves, [color, color]


def _spectacles(look: _Look, q: np.ndarray, skin: np.ndarray) -> list:
    """透明镜片的眼镜：绕着每只眼找一圈细线（比里外都暗，或都亮，又不是皮肤的颜色），几乎绕满一圈才是镜框；眉毛、眼袋只占一段。
    镜框画成上、下两道，上下的粗细、颜色各量各的（眉线框上粗下细），再加鼻梁架和两条镜腿。没有戴时为空。"""
    way = np.linspace(0.0, 2.0 * np.pi, _RAYS, endpoint=False)
    ray = np.stack([np.cos(way), np.sin(way)], axis=1) / np.sqrt(np.cos(way) ** 2 + (np.sin(way) / 0.74) ** 2)[:, None]
    reach = np.arange(0.085, 0.235, 0.004)
    lower = np.sin(way) > 0.48
    rings = []
    for eye in _EYES:
        center = q[eye["up"] + eye["low"]].mean(axis=0) + [0.0, 0.015]

        def sample(shift: float) -> np.ndarray:
            at = look.pixel(center + ray[:, None] * (reach[None, :, None] + shift)).astype(np.float32) - 0.5
            return cv2.remap(look.lab, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        here, line, thick = sample(0.0), np.zeros((_RAYS, len(reach))), np.zeros((_RAYS, len(reach)))
        # 眼皮和镜框之间露出来的一条皮肤也比两边亮：不算
        bare = np.clip((0.11 - np.linalg.norm((here - skin) * [1.0, 1.6, 1.6], axis=2)) / 0.06, 0.0, 1.0)
        for half in (0.014, 0.024, 0.038):
            inner, outer = ((here - sample(shift)) * [1.0, 1.6, 1.6] for shift in (-half, half))
            both = np.minimum(np.linalg.norm(inner, axis=2), np.linalg.norm(outer, axis=2)) * ((inner * outer).sum(axis=2) > 0)
            both = np.where(inner[..., 0] + outer[..., 0] > 0, both * (1.0 - bare), both)
            thick = np.where(both > 1.15 * line, half, thick)  # 差不多清楚时取细的
            line = np.maximum(line, both)
        path = _closed_path(line)
        clear = line[np.arange(_RAYS), path]
        if (clear >= 0.05).mean() < _RIM or (clear[lower] >= 0.05).mean() < _RIM_LOW or np.median(clear) < _RIM_LINE:
            return []
        # 只留低频：镜框是规整的
        wave = np.fft.rfft(reach[path])
        wave[_WAVES:] = 0.0
        ring = center + ray * np.fft.irfft(wave, _RAYS)[:, None]
        rings.append((ring, here[np.arange(_RAYS), path], thick[np.arange(_RAYS), path], clear))
    out, corners = [], []
    for ring, color, thick, clear in rings:
        for part in (np.arange(_RAYS // 2, _RAYS + 1) % _RAYS, np.arange(0, _RAYS // 2 + 1)):  # 上一道（从左到右），下一道（从右到左）
            good = part[clear[part] >= 0.05]
            tone = np.median(color[good], axis=0).astype(np.float64)
            wide = min(max(0.8 * float(np.median(thick[good])), 0.012), 0.034)
            out.append(("frame", _band(ring[part], wide, 3), tone))
        corners.append((ring[_RAYS // 2 + 3], ring[-3]))  # 画面左、右两头，比中线高一点
    tone, wide = out[0][2], 0.018
    s = np.linspace(0.0, 1.0, 21)
    bridge = corners[0][1] + (corners[1][0] - corners[0][1]) * s[:, None] - [0.0, 1.0] * (0.02 * np.sin(np.pi * s))[:, None]
    lines = [bridge]
    for corner, temple in ((corners[0][0], _TEMPLES[0]), (corners[1][1], _TEMPLES[1])):  # 镜腿：大致水平地伸到太阳穴；侧过去看不见的不画
        end = np.array([q[temple][0], corner[1] + 0.25 * (q[temple][1] - corner[1])])
        if (end[0] - corner[0]) * (1.0 if temple == _TEMPLES[1] else -1.0) > 0.03:
            lines.append(np.linspace(corner, end, 21))
    return out + [("frame", _band(line, wide, 1), tone) for line in lines]


def _closed_path(line: np.ndarray) -> np.ndarray:
    """极坐标里绕一圈、每一步半径只差一点、经过的线最清楚的一条路（动态规划，头尾相接）。返回每个方向上的半径序号。"""
    count = line.shape[1]
    hop = np.abs(np.arange(count)[:, None] - np.arange(count)[None])
    move = np.where(hop > 2, -np.inf, -0.006 * hop)
    best = None
    for start in range(0, count, 3):
        value = np.full(count, -np.inf)
        value[start] = line[0, start]
        back = []
        for row in line[1:]:
            way = value[None] + move
            back.append(way.argmax(axis=1))
            value = way.max(axis=1) + row
        value = value + move[start]
        if best is None or value.max() > best[0]:
            path = [int(value.argmax())]
            for step in reversed(back):
                path.append(int(step[path[-1]]))
            best = (float(value.max()), np.array(path[::-1]))
    return best[1]


def _nose(look: _Look, q: np.ndarray, skin: dict, shade: np.ndarray) -> list:
    """鼻子：背光的那一侧画一块从鼻梁到鼻底的影子（那里已经在脸的阴影里时，画的时候会略去，见 visible）；照片里鼻翼底下
    看得见暗处，再各画一小笔鼻孔（两边一起定）。侧过去的那一边太窄时只画近的。鼻子周围不是皮肤（口罩）时不画。"""
    lit, middle = np.array(skin["lit"]), np.array(skin["middle"])
    base = look.mask(_hull(q[_WINGS[0] + _WINGS[1]]), grow=0.05)
    level = look.color(base)
    if level is None or _foreign(look, base, middle):
        return []
    out = []
    flanks = []
    for flank, wing in zip(_FLANKS, _WINGS):
        edge = [_fit(q[flank]), _fit(q[[flank[-1], *wing[1:], 2]]), _fit(q[[2, *_RIDGE[::-1]]])]
        found = look.color(look.mask(_dense(edge)))
        if found is not None and float(np.hypot(*(q[wing[0]] - q[2]))) > 0.05:
            flanks.append((float(found[0]), edge))
    if flanks:
        out.append(("nose-side", min(flanks, key=lambda item: item[0])[1], shade))
    spans = [float(np.hypot(*(q[wing[-1]] - q[wing[0]]))) for wing in _WINGS]
    near = [(q[wing], span) for wing, span in zip(_WINGS, spans) if span >= max(0.45 * max(spans), 0.02)]
    hollow = []
    for wing, span in near:
        line = _along(_fit(wing), 31)
        found = look.color(look.mask(np.concatenate([line, line[::-1] - [0.0, 0.5 * span]]), grow=0.1 * span), 0.0, 0.3)
        hollow.append(level[0] - found[0] if found is not None else 0.0)
    if near and float(np.mean(hollow)) >= _HOLLOW * min(1.0, lit[0] / 0.75):
        color = np.array([max(lit[0] - 0.27, 0.42 * lit[0]), 1.1 * lit[1], 1.0 * lit[2]])
        out += [("nose", _taper(_along(_fit(wing), 31), _swell(np.linspace(0.0, 1.0, 31), 0.26 * span, 0.6), 0.75, 0.25), color) for wing, span in near]
    return out


def _mouth(look: _Look, q: np.ndarray, skin: dict) -> tuple[list, list]:
    """嘴：看得出唇色就画两片唇，再画嘴缝，或者张开的嘴里和牙。嘴前面有东西（棒棒糖、吸管）时让出它的轮廓；挡住太多就不画。
    返回 (形状, 嘴前面的东西的轮廓)；看不清时形状为空。"""
    up, low, gap_up, gap_low = q[_LIP_UP], q[_LIP_LOW], q[_GAP_UP], q[_GAP_LOW]
    width = float(np.hypot(*(up[-1] - up[0])))
    if width < 0.12:
        return [], []
    whole, inner = np.concatenate([up, low[::-1]]), np.concatenate([gap_up, gap_low[::-1]])
    ring = look.mask(whole) & ~look.mask(inner)
    lips = look.color(ring)
    if lips is None or lips[1] < skin["middle"][1] - _LIP_GREENER or lips[0] > skin["lit"][0] + _LIP_LIGHTER:
        return [], []  # 不是嘴唇：整张嘴被口罩、杯子挡住，或者是狗的黑嘴
    things = _in_front(look, whole, ring, look.mask(q[_OVAL]), np.array(skin["middle"]), width)
    hidden = look.mask(*things) if things else np.zeros_like(ring)
    if (hidden & look.mask(whole)).sum() > _BLOCK_MOST * look.mask(whole).sum():
        return [], things
    beside = look.mask(whole, grow=0.18 * width) & ~look.mask(whole, grow=0.06 * width)
    rows = np.arange(look.side)[:, None] < look.pixel(0.5 * (up[0] + up[-1]))[1]
    colors = [look.color(look.mask(np.concatenate([a, b[::-1]])), 0.1, 0.9) for a, b in ((up, gap_up), (gap_low, low))]
    around = [look.color(beside & rows), look.color(beside & ~rows)]
    dark = look.color(look.mask(inner, grow=0.012), 0.0, 0.15)
    if dark is None or any(color is None for color in colors + around):
        return [], things
    dark[0] = max(dark[0], 0.16)
    seen = max(float(np.linalg.norm(color - other)) for color, other in zip(colors, around))
    if seen < 2.0 * _LIP_SEEN and _foreign(look, beside & look.mask(q[_OVAL]), np.array(skin["middle"])):
        return [], things  # 嘴边不是皮肤，又看不出唇色：口罩、围巾、手
    line = 0.5 * (gap_up + gap_low)
    out = []
    if seen >= _LIP_SEEN:
        upper, under = (_away(color, other) for color, other in zip(colors, around))
        if upper[0] > under[0] - 0.04:  # 上唇背光，画得比下唇暗一点
            upper = np.array([under[0] - 0.05, *(0.5 * (upper + under))[1:]])
        for color in (upper, under):  # 总比皮肤红一点：很暗的脸上量出来的唇色常发灰、发绿
            color[1] = max(color[1], skin["lit"][1] + 0.02)
        above = _through(up, [0, 4, 5, 6, 10])
        out.append(("lip", above + _flip(_through(low, [0, 5, 10])), under))
        out.append(("upper-lip", above + [_fit(np.concatenate([up[:1], line[1:-1], up[-1:]]))[::-1]], upper))
    if float((gap_low - gap_up)[:, 1].max()) >= _GAP * width:
        top, bottom = _fit(gap_up), _fit(gap_low)
        hole = [top, bottom[::-1]]
        depth = _teeth(look, _along(top, 21), _along(bottom, 21))
        light = None if depth is None else look.color(look.mask(inner), 0.6, 0.97)
        if light is not None:
            light = _whitened(light, skin)
        if depth is None or light is None:
            out.append(("mouth", hole, dark))
        elif depth > _ALL_TEETH:
            out.append(("teeth", hole, light))
        else:
            a, b = _along(top, 21)[1:-1], _along(bottom, 21)[1:-1]
            s = np.linspace(0.0, 1.0, len(a))[:, None]
            edge = a + (b - a) * depth * np.minimum(1.0, 6.0 * np.minimum(s, 1.0 - s))
            out += [("mouth", hole, dark), ("teeth", [_fit(a), _fit(edge[::-1])], light)]
    else:
        line = _along(_fit(_seam(look, line, width)), 41)
        out.append(("mouth", _taper(line, 0.045 * width * np.sin(np.pi * np.linspace(0.0, 1.0, 41)) ** 0.7, 0.5, 0.5), dark))
    return (_without(out, things) if things else out), things


def _moustache(look: _Look, q: np.ndarray, skin: np.ndarray) -> tuple | None:
    """小胡子：鼻子和上唇之间大半是暗的毛发，就画成一整笔，两头比嘴角宽一点、垂下来。"""
    lip, low = q[_LIP_UP], q[_ABOVE_LIP]
    width = float(np.hypot(*(lip[-1] - lip[0])))

    def hairy(polygon: np.ndarray) -> float:
        values = look.lab[look.mask(polygon)]
        return float((values[:, 0] < skin[0] - _HAIRY).mean()) if len(values) > 20 else 0.0

    if hairy(np.concatenate([low, lip[::-1]])) < 0.55:
        return None
    # 上沿往鼻底抬，抬到不再是毛发为止
    rise = np.zeros_like(low)
    rise[2:7] = q[_NOSE_BASE] - low[2:7]
    rise[1], rise[7] = 0.5 * rise[2], 0.5 * rise[6]
    top = low
    for share in (0.25, 0.5, 0.75, 1.0):
        if hairy(np.concatenate([low + share * rise, top[::-1]])) < 0.55:
            break
        top = low + share * rise
    color = look.color(look.mask(np.concatenate([top, lip[::-1]])), 0.05, 0.5)
    if color is None:
        return None
    color[0] = max(color[0], 0.16)
    left, right = lip[0] + [-0.09 * width, 0.05 * width], lip[-1] + [0.09 * width, 0.05 * width]
    above = _through(np.concatenate([[left], top, [right]]), [0, 3, 5, 7, 10])
    below = _through(np.concatenate([[right], lip[-2:0:-1] + [0.0, 0.02 * width], [left]]), [0, 5, 10])
    return "moustache", above + below, color


def _away(color: np.ndarray, other: np.ndarray) -> np.ndarray:
    """唇色和旁边的皮肤太近时拉开到 _LIP_SHOWN。"""
    gap = color - other
    size = float(np.linalg.norm(gap))
    return color if size >= _LIP_SHOWN else other + gap * _LIP_SHOWN / max(size, 1e-6)


def _in_front(look: _Look, whole: np.ndarray, ring: np.ndarray, oval: np.ndarray, skin: np.ndarray, width: float) -> list[np.ndarray]:
    """嘴前面的东西：一块又亮又灰、或色味完全不同的颜色，从嘴唇外面连到嘴唇上。返回它们的轮廓（多边形），没有时为空。"""
    near, wide = look.mask(whole, grow=0.10 * width), look.mask(whole, grow=0.35 * width)
    lips = np.median(look.lab[ring], axis=0) if ring.any() else skin
    tint = np.hypot(look.lab[..., 1], look.lab[..., 2])
    pale = (look.lab[..., 0] > max(float(lips[0]) + 0.12, 0.7)) & (tint < 0.55 * math.hypot(skin[1], skin[2]))
    odd = np.minimum(*(np.hypot(look.lab[..., 1] - c[1], look.lab[..., 2] - c[2]) for c in (skin, lips))) > 0.07
    outside = wide & ~near & oval
    found = []
    for kind in (pale, odd):
        comp, count = ndimage.label(kind & wide)
        if not count:
            continue
        on = np.bincount(comp[ring], minlength=count + 1) / max(int(ring.sum()), 1)
        off = np.bincount(comp[outside], minlength=count + 1) / max(int(outside.sum()), 1)
        for k in np.flatnonzero((on > _BLOCK_IN) & (off > _BLOCK_OUT)).tolist():
            if not k:
                continue
            # 边缘的过渡像素也算它的；牙可能和它连成一片：细的连接断开，只留碰到嘴外面的那一头
            body = cv2.morphologyEx((comp == k).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(0.03 * width * _FINE) + 1,) * 2))
            pieces, number = ndimage.label(body)
            keep = np.bincount(pieces[outside], minlength=number + 1) > 0
            keep[0] = False
            body = cv2.dilate(keep[pieces].astype(np.uint8), np.ones((3, 3), np.uint8))
            contours, _tree = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            found += [contour[:, 0] / _FINE - _HALF for contour in contours if len(contour) > 20]
    return found


def _without(parts: list, things: list[np.ndarray]) -> list:
    """形状里去掉被挡住的部分。"""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    cover = unary_union([Polygon(thing).buffer(0.004) for thing in things])
    return _carved(parts, lambda shape: shape.difference(cover))


def _within_canvas(parts: list, corners: np.ndarray) -> list:
    """伸到画面外面的部分裁掉（脸被画面边切开时）。corners：画面的四角。"""
    from shapely.geometry import Polygon

    return _carved(parts, Polygon(corners).intersection)


def _carved(parts: list, cut) -> list:
    """每个形状换成 cut(形状) 剩下的部分；没动到的保留原来的曲线，剩得太少的去掉。"""
    from shapely.geometry import Polygon

    out = []
    for name, curve, color in parts:
        shape = Polygon(_dense(curve)).buffer(0)
        rest = cut(shape)
        for piece in [rest] if rest.geom_type == "Polygon" else list(getattr(rest, "geoms", [])):
            if piece.geom_type == "Polygon" and piece.area > 0.06 * shape.area:
                out.append((name, curve if piece.area > 0.999 * shape.area else _traced(np.asarray(piece.exterior.coords)[:-1]), color))
    return out


def _teeth(look: _Look, top: np.ndarray, bottom: np.ndarray) -> float | None:
    """张开的嘴里，牙从上往下占到多深（0–1）；看不见牙时为 None。"""
    picks = np.arange(4, len(top) - 4)
    at = top[picks, None] + (bottom - top)[picks, None] * np.linspace(0.0, 1.0, 25)[None, :, None]
    pixel = look.pixel(at).astype(np.float32) - 0.5
    lab = cv2.remap(look.lab, pixel[..., 0], pixel[..., 1], cv2.INTER_LINEAR)
    low, high = np.quantile(lab[..., 0], [0.05, 0.95])
    if high < 0.45 or high - low < 0.15:
        return None if high < 0.6 else 1.0
    bright = (lab[..., 0] > 0.5 * (low + high)) & (np.hypot(lab[..., 1], lab[..., 2]) < 0.09)
    depth = float(np.median(bright.mean(axis=1)))
    return depth if depth > 0.22 else None


def _seam(look: _Look, line: np.ndarray, width: float) -> np.ndarray:
    """闭着的嘴：嘴缝在原图里是一条暗线，在预测的线上下找它，整条一起挪（动态规划，不许跳）。找不到明显的暗线时原样返回。"""
    xs = np.linspace(line[0, 0], line[-1, 0], 41)
    ys = np.interp(xs, line[:, 0], line[:, 1])
    reach = np.linspace(-0.16, 0.16, 41) * width
    light = look.light(np.stack(np.broadcast_arrays(xs[:, None], ys[:, None] + reach[None]), axis=2))
    cost = light - np.median(light, axis=1, keepdims=True) + 2.4 * (reach[None] / width) ** 2
    total, back = cost[0].copy(), []
    hop = np.abs(np.arange(41)[:, None] - np.arange(41)[None])
    jump = np.where(hop > 3, np.inf, 0.012 * hop)
    for row in cost[1:]:
        way = total[None] + jump
        back.append(way.argmin(axis=1))
        total = way.min(axis=1) + row
    path = [int(total.argmin())]
    for step in reversed(back):
        path.append(int(step[path[-1]]))
    path = np.array(path[::-1])
    contrast = np.median(light, axis=1) - light[np.arange(41), path]
    return np.stack([xs, ys + reach[path]], axis=1) if float(np.median(contrast)) >= 0.05 else line


# ---------- 理顺皮肤 ----------

_DARK_TINT, _LIGHT_TINT = 0.042, 0.032  # 像皮肤：比皮肤暗的、亮的块，色味各最多差这么多（白镜框比皮肤亮，色味差得不多）
_LOOSE, _STRICT = 1.6, 0.65  # 脸廓里面的零碎部分，界限放宽第一个倍（戴着眼镜时不放宽：白镜框和皮肤就差这么多）；大半在外面的块收紧第二个倍
_DARKER, _LIGHTER = 0.15, 0.26  # 明度最多比阴影的那一档暗第一个，比中间色亮第二个
_MOSTLY, _LARGE = 0.35, 0.15  # 这么大一部分在脸廓里的块；或者占了脸廓这么多的（脸连着脖子的一整块）
_REPLACED = 0.6  # 大半落在被五官替换的地方的块，不管什么颜色都并进皮肤
_SPOT, _SPECK = 0.03, 0.008  # 皮肤中间的孤岛（反光、发丝、痣）不到脸廓的这么多，并进皮肤；比皮肤暗得多、颜色差得多的（胡子）按后一个
_STRAND = 0.045  # 脸廓外面，比这（脸廓大小的倍数）的两倍还细的突起是发丝
_SPREAD = 0.045  # 分明暗之前把深浅抹匀的尺度（脸廓大小的倍数）
_STEP = 0.19  # 两档明暗至少差皮肤明度的这么多倍，才画阴影：正面的平光分不出整块的影子，硬分出来是一脸斑
_PATCH, _GLOW = 0.07, 0.28  # 阴影至少占看得见的皮肤的第一个；暗脸上的一块光至少占第二个，再小就是反光
_WINDING = 3.2  # 两档明暗的交界最多有多长（看得见的皮肤的边长的倍数）
_ISLAND = 0.14  # 阴影里、或阴影与边之间剩下的一块不到看得见的皮肤的这么多，填上
_BESIDE, _THICK = 0.6, 0.06  # 脸旁边的东西：看脸廓外多远；两张图对不上的地方至少这么厚才作数（都是脸廓大小的倍数），薄的只是边界没对齐


def within(faces: list[dict], window) -> list[dict]:
    """窗口（相对坐标 x0, y0, x1, y1）里的脸，坐标换成相对窗口的。脸廓中心不在窗口里的不算。"""
    x0, y0, x1, y1 = window
    low, size = np.array([x0, y0]), np.array([x1 - x0, y1 - y0])
    out = []
    for face in faces:
        middle = face["oval"].mean(axis=0)
        if np.all(middle > low) and np.all(middle < low + size):
            out.append({**face, "oval": (face["oval"] - low) / size, **{name: [(zone - low) / size for zone in face[name]] for name in ("zones", "soft", "guards")}})
    return out


def beside(base: dict, faces: list[dict]) -> np.ndarray | None:
    """脸旁边和皮肤差不多亮、色味却不是皮肤的东西占的像素（吹起来的泡泡糖），在 base 的网格上；没有脸时为 None。
    全图上它是完整的一块；放大之后分得更细，粉的一半和皮肤颜色相近，会被并进脸里，所以窗口要参考这张图。
    暗的不算：头发、脖子上的影子放大之后分得更准，听窗口自己的。"""
    labels = np.asarray(base["labels"], np.int64)
    out = None
    for face in faces:
        if face["skin"] is None:
            continue
        oval = _cover([face["oval"]], labels.shape)
        whole = np.maximum(np.bincount(labels.ravel(), minlength=len(base["area"])), 1)
        fill = np.asarray(base["fill"], np.float64)
        darkest = (face["skin"]["shade"] or face["skin"]["middle"])[0] - 0.05
        other = ~_like_skin(fill, face["skin"]) & (fill[:, 0] >= darkest) & (np.bincount(labels[oval], minlength=len(whole)) < 0.5 * whole)
        near = _cover([face["oval"]], labels.shape, _BESIDE * math.sqrt(float(oval.sum()))) & ~oval
        found = other[labels] & near
        out = found if out is None else out | found
    return out


def calm(partition: dict, base: dict, lab: np.ndarray, faces: list[dict], others: np.ndarray | None = None) -> dict:
    """脸上的皮肤理成一块底色加至多一块阴影。partition：配好色的分区；base：配色之前的（块更细、颜色还是照片的，靠它认皮肤）；
    lab：分区用的去纹理图（OKLab）。faces：坐标相对这份分区的画面。others：可选，同一网格上不是皮肤的像素（见 beside）。
    配色照旧做完，再把脸上像皮肤的、和被五官替换掉的地方挖出来换成两块，所以脸以外的地方与不画脸时一样。没有可动的时候原样返回。"""
    for face in faces:
        if face["skin"] is not None:
            partition = _calm_one(partition, base, lab, face, others)
    return partition


def _calm_one(partition: dict, base: dict, lab: np.ndarray, face: dict, others: np.ndarray | None) -> dict:
    from stage3.edge_routing import lab_to_hex
    from stage3.focus import palette_shares, regroup

    labels = np.asarray(base["labels"], np.int64)
    height, width = labels.shape
    if lab.shape[:2] != labels.shape:
        lab = cv2.resize(lab, (width, height), interpolation=cv2.INTER_AREA)
    oval = _cover([face["oval"]], labels.shape)
    size = math.sqrt(float(oval.sum()))
    if size < 24.0:
        return partition
    tones = face["skin"]
    zone, soft, guard = (_cover(face[name], labels.shape, 0.02 * size) for name in ("zones", "soft", "guards"))
    skin = np.array(tones["middle"], np.float64)
    ours, alike = _skin_regions(base, labels, tones, oval, zone | soft, guard)
    # 大半在脸廓外面的块（背后的浅色条纹、衣领）伸进脸廓里的那一截，颜色像皮肤就也是脸
    held, tone = _parts_of(labels, oval & ~guard & ~zone, lab, len(ours))
    partly = ~ours & (held >= 0.004 * oval.sum()) & _like_skin(tone, tones, 1.0 if face["masked"] else _LOOSE)
    # 伸进五官那几处的，除了暗的（垂下来的头发）都让给皮肤
    held, tone = _parts_of(labels, zone & ~guard, lab, len(ours))
    pale = ~ours & (held > 0) & (tone[:, 0] >= skin[0] - _HAIRY)
    mild = _like_skin(np.asarray(base["fill"], np.float64), tones, _LOOSE)
    area = ours[labels] | (oval & ~guard & partly[labels]) | (zone & ~guard & pale[labels])
    area = _plugged(area, guard, mild[labels], oval.sum())
    # 连着脸颊、颜色又像皮肤的发丝：脸廓外面细的突起不算脸，给最近的不是皮肤的块
    reach = max(1, int(round(_STRAND * size)))
    thick = cv2.morphologyEx(area.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))) > 0
    strands = area & ~thick & ~_cover([face["oval"]], labels.shape, reach)
    area &= ~strands
    if others is not None:
        # 脸廓外面，全图说是别的东西的：厚的一整块让出去
        apart, count = ndimage.label(area & others & ~oval)
        if count:
            def disc(share: float) -> np.ndarray:
                reach = max(1, int(round(share * size)))
                return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))

            core = cv2.erode((apart > 0).astype(np.uint8), disc(_THICK)) > 0
            thick = np.bincount(apart[core], minlength=count + 1) > 0
            # 全图的边界粗一些：连着周围一圈让出去，免得沿着它的边留下一圈皮肤色的碎屑
            area &= oval | (cv2.dilate(thick[apart].astype(np.uint8), disc(0.5 * _THICK)) == 0)
    known = area & ~zone & (alike | partly)[labels]
    if known.sum() < 0.1 * oval.sum():
        return partition
    split = None
    if tones["shade"] is not None:
        # 深浅抹匀：只用看得见的皮肤，五官那几处由周围补上。分界和两档的颜色是在原图上量的，全图和窗口用同一套
        level = _filled(np.asarray(lab[..., 0], np.float32), known, _SPREAD * size)
        split = _two_tones(area, area & (level < tones["cut"]), oval)
    now = np.asarray(partition["labels"], np.int64)
    new, count = now.copy(), len(partition["area"])
    if strands.any() and not (area | strands).all():
        _far, (iy, ix) = ndimage.distance_transform_edt(area | strands, return_indices=True)
        new[strands] = now[iy, ix][strands]
    source, names = list(range(count)), {}
    for key, where in (("middle", area),) if split is None else (("lit", area & ~split), ("shade", split)):
        comp, pieces = ndimage.label(where)  # 一个编号只能是连着的一块（眼镜把额头和脸颊隔开）
        for k in range(1, pieces + 1):
            here = comp == k
            names[len(source)] = key
            new[here] = len(source)
            source.append(int(np.bincount(now[here]).argmax()))
    out = regroup(partition, new, np.array(source, np.int64))
    out["fill"], out["mean"], out["chroma"] = out["fill"].copy(), out["mean"].copy(), out["chroma"].copy()
    for name, key in names.items():
        color = np.asarray(tones[key], np.float32)
        out["fill"][name] = out["mean"][name] = color
        out["chroma"][name] = float(np.hypot(color[1], color[2]))
        out["hex"][name] = lab_to_hex(color)
    out["palette"] = palette_shares(out["hex"], out["area"])
    pinned = np.zeros(len(source), bool)
    pinned[list(names)] = True
    out["pinned"] = pinned if out.get("pinned") is None else pinned | out["pinned"]
    extraction = out.get("extraction")
    if extraction is not None:
        ours = set(names)
        regions = [item for item in extraction["regions"] if item["id"] not in ours]
        regions += [{"id": name, "kind": "material", "material": name, "layer": "base", "parent": -1, "detail_level": 0, "area": float(out["area"][name])}
                    for name in sorted(ours)]
        # 两档明暗之间是影子的边，不描线
        boundaries = [{**item, "type": "shadow" if {item["a"], item["b"]} <= ours else "material"} if {item["a"], item["b"]} & ours else item
                      for item in extraction["boundaries"]]
        out["extraction"] = {**extraction, "regions": regions, "boundaries": boundaries}
    # 窗口并回全图时，这一片整个归窗口，接缝不从脸上过（见 focus._seam）
    held = oval | (area & _cover([face["oval"]], labels.shape, 0.25 * size))
    before = partition.get("held")
    out["held"] = held if before is None else held | before
    return out


def _cover(polygons: list, shape: tuple[int, int], grow: float = 0.0) -> np.ndarray:
    """几个多边形（相对坐标）盖住的像素，可以往外扩 grow 像素。"""
    out = np.zeros(shape, np.uint8)
    for polygon in polygons:
        cv2.fillPoly(out, [np.round((np.asarray(polygon) * [shape[1], shape[0]] - 0.5) * 16.0).astype(np.int32)], 1, cv2.LINE_8, 4)
    reach = int(round(grow))
    if reach > 0:
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1)))
    return out > 0


def _parts_of(labels: np.ndarray, where: np.ndarray, lab: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """每个区域落在 where 里的那一截：(像素数, 照片里的平均颜色)。"""
    here = labels[where]
    held = np.bincount(here, minlength=count)
    return held, np.stack([np.bincount(here, weights=lab[..., c][where], minlength=count) for c in range(3)], axis=1) / np.maximum(held, 1)[:, None]


def _like_skin(color: np.ndarray, tones: dict, loose: float = 1.0) -> np.ndarray:
    """这些颜色（N×3，OKLab）像不像这张脸的皮肤。皮肤暗下去，色味也跟着按比例变淡。"""
    skin, light = np.array(tones["middle"]), color[:, 0]
    floor = (tones["shade"][0] if tones["shade"] is not None else 0.86 * skin[0]) - _DARKER * min(1.0, skin[0] / 0.6)
    tint = np.linalg.norm(color[:, 1:] - skin[1:] * np.clip(light / max(skin[0], 1e-3), 0.5, 1.15)[:, None], axis=1)
    close = tint <= loose * np.where(light > skin[0], _LIGHT_TINT, _DARK_TINT)
    return close & (light <= skin[0] + _LIGHTER) & (light >= floor)


def _skin_regions(base: dict, labels: np.ndarray, tones: dict, oval: np.ndarray, zone: np.ndarray, guard: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每个区域：(要不要并进脸上的皮肤, 颜色像不像皮肤)。"""
    count = len(base["area"])  # 并掉的区域还占着编号

    def held(where: np.ndarray) -> np.ndarray:
        return np.bincount(labels[where], minlength=count).astype(np.float64)

    whole = np.maximum(np.bincount(labels.ravel(), minlength=count).astype(np.float64), 1e-9)
    fill = np.asarray(base["fill"], np.float64)
    alike = _like_skin(fill, tones)
    # 小半在脸廓里的块（多半是颜色相近的头发）要像得多才算
    face = alike & ((held(oval) >= _MOSTLY * whole) & (_like_skin(fill, tones, _STRICT) | (held(oval) >= 0.6 * whole)) | (held(oval) >= _LARGE * oval.sum()))
    return (face | (held(zone) >= _REPLACED * whole)) & (held(guard) < 0.5 * whole), alike


def _filled(field: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """只看 known 的像素把 field 抹匀；离得远、一个都看不到的地方用更大的尺度补。"""
    out = np.full(field.shape, float(np.median(field[known])), np.float32)
    for step in (6.0 * sigma, 3.0 * sigma, sigma):
        weight = cv2.GaussianBlur(known.astype(np.float32), (0, 0), step)
        mean = cv2.GaussianBlur(field * known, (0, 0), step) / np.maximum(weight, 1e-6)
        trust = np.clip(weight / 0.25, 0.0, 1.0)
        out = mean * trust + out * (1.0 - trust)
    return out


def _two(values: np.ndarray) -> tuple[float, float]:
    """一维分两类，返回两类的中位数。"""
    cut = float(np.median(values))
    for _ in range(12):
        a, b = values[values < cut], values[values >= cut]
        if len(a) < 8 or len(b) < 8:
            return cut, cut
        now = 0.5 * (float(a.mean()) + float(b.mean()))
        if abs(now - cut) < 1e-4:
            break
        cut = now
    return float(np.median(values[values < cut])), float(np.median(values[values >= cut]))


def _two_tones(area: np.ndarray, dark: np.ndarray, oval: np.ndarray) -> np.ndarray | None:
    """皮肤里哪些像素归阴影：整张脸只留一块阴影（或者暗脸上的一块光），别的小块并给旁边。分不出像样的一块时为 None。"""
    comp, count = ndimage.label(area)
    sizes, whole = np.bincount(comp[oval], minlength=count + 1), np.maximum(np.bincount(comp.ravel(), minlength=count + 1), 1)
    sizes[0] = 0
    here = comp == int(sizes.argmax())
    seen = float((here & oval).sum())
    by_shade = 2 * (here & dark & oval).sum() <= seen
    # 被眼镜、头发隔开的小块（额头、耳朵）：几乎整块都暗才算阴影
    out = area & ~here & (np.bincount(comp.ravel(), weights=dark.ravel(), minlength=count + 1) > 0.75 * whole)[comp]
    comp, count = ndimage.label(here & (dark if by_shade else ~dark))
    sizes, whole = np.bincount(comp[oval], minlength=count + 1), np.bincount(comp.ravel(), minlength=count + 1)
    sizes[0] = 0
    best = int(sizes.argmax())
    if sizes[best] < (_PATCH if by_shade else _GLOW) * seen:
        return None
    # 脸廓以外的（脖子）照自己的深浅
    keep = (sizes < 0.5 * whole) & (np.arange(count + 1) > 0)
    keep[best] = True
    piece = keep[comp]
    # 这一块里面、它与边之间剩下的小孤岛填上
    comp, count = ndimage.label(here & ~piece)
    sizes, whole = np.bincount(comp[oval], minlength=count + 1), np.bincount(comp.ravel(), minlength=count + 1)
    piece |= ((sizes >= 0.5 * whole) & (sizes < _ISLAND * seen) & (np.arange(count + 1) > 0))[comp]
    # 交界绕来绕去的，是照片里的起伏，不是一块影子
    inner, outer = piece & oval, here & ~piece & oval
    border = sum(int(np.count_nonzero(a[p] & b[q])) for a, b in ((inner, outer), (outer, inner))
                 for p, q in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[1:], np.s_[:-1])))
    if border / 1.27 > _WINDING * math.sqrt(seen):
        return None
    return out | (piece if by_shade else here & ~piece)


def _plugged(area: np.ndarray, guard: np.ndarray, mild: np.ndarray, size: float) -> np.ndarray:
    """皮肤中间的小孤岛填上；guard（没有重画的五官）里的不填。mild：颜色与皮肤差得不算多的像素。"""
    comp, count = ndimage.label(ndimage.binary_fill_holes(area) & ~area)
    if not count:
        return area
    sizes = np.maximum(np.bincount(comp.ravel(), minlength=count + 1), 1)
    kept = np.bincount(comp[guard], minlength=count + 1) > 0.3 * sizes
    soft = np.bincount(comp[mild], minlength=count + 1) > 0.5 * sizes
    small = (sizes < np.where(soft, _SPOT, _SPECK) * size) & ~kept
    small[0] = False
    return area | small[comp]


# ---------- 画 ----------

# 五官按用途分几类，只在同一类里合用颜色；与画面里已有的颜色差多少以内就用已有的（越小、越暗的地方越看不出）
_KINDS = {"lash": "dark", "pupil": "dark", "mouth": "dark", "white": "light", "teeth": "light", "iris": "iris", "brow": "brow",
          "nose": "brow", "frame": "frame", "nose-side": "shade", "lid": "shade", "moustache": "dark", "lip": "lip", "upper-lip": "upper"}
_REUSE = {"dark": 0.08, "frame": 0.06, "light": 0.045, "iris": 0.08, "brow": 0.08, "lip": 0.04, "upper": 0.045, "shade": 0.03}
_HUE = np.array([1.0, 1.8, 1.8])  # 比颜色时色味的分量：橄榄和棕、粉和米在 OKLab 里差得不多，画在脸上一眼就看得出
_CLEAR = 0.7  # 换成已有的颜色后，与皮肤的反差至少留下这么多
NEW = 8  # 五官最多另开几种颜色
AROUND = 0.4  # 脸的窗口里、脸廓以外（头发、衣领）的要紧程度
ACCENT = 0.004  # 给五官腾颜色时，鲜艳的小块至少按画面的这么大一份算（见 focus.Canvas.limit）


def active(scene: dict, params: dict) -> list[dict]:
    """要画的脸（开关没开、场景里没有时为空）。"""
    return list(scene.get("faces") or []) if int(params.get("faces", 0)) > 0 else []


def skins(faces: list[dict]) -> set[str]:
    """脸上皮肤的颜色（十六进制）：收总色数时不许变。"""
    from stage3.edge_routing import lab_to_hex

    return {lab_to_hex(face["skin"][name]) for face in faces if face["skin"] is not None for name in ("middle", "lit", "shade")
            if face["skin"][name] is not None}


def choose(faces: list[dict], have: dict[str, np.ndarray], room: int) -> tuple[list[list[str]], int]:
    """每张脸每个形状用哪种颜色。have：画面里已有的颜色 {hex: OKLab}；room：最多另开几种。返回 (十六进制，与 parts 同序, 另开了几种)。"""
    from stage3.edge_routing import lab_to_hex

    flat = [(k, part) for k, face in enumerate(faces) for part in face["parts"]]
    if not flat:
        return [[] for _ in faces], 0
    want = np.array([part["color"] for _k, part in flat], np.float64)
    kind = [_KINDS[part["name"]] for _k, part in flat]
    weight = np.array([abs(_area(_dense(part["curve"], 8))) for _k, part in flat]) + 1e-9
    names = list(have)
    old = np.array([have[name] for name in names], np.float64).reshape(-1, 3)
    gap = np.linalg.norm((want[:, None] - old[None]) * _HUE, axis=2)
    usable = gap <= np.array([_REUSE[name] for name in kind])[:, None]
    for i, (k, _part) in enumerate(flat):
        for tone in (faces[k]["skin"]["lit"], faces[k]["skin"]["shade"]):
            if tone is not None:
                usable[i] &= np.linalg.norm(old - tone, axis=1) >= _CLEAR * np.linalg.norm(want[i] - tone)
    # 同一类里相近的先归成一组，再看整组能不能用已有的颜色
    groups = [[i] for i in range(len(flat))]
    color = [want[i].copy() for i in range(len(flat))]

    def unite(limit: float) -> bool:
        """最近的两组并成一组；同一类里差不到 limit（那一类的界限的倍数）才并，limit 为无穷时不分类。没有可并的返回 False。"""
        best = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                same = kind[groups[a][0]] == kind[groups[b][0]]
                far = float(np.linalg.norm((color[a] - color[b]) * _HUE)) / _REUSE[kind[groups[a][0]]]
                if (same and far <= limit) or math.isinf(limit):
                    far += 0.0 if same else 10.0
                    if best is None or far < best[0]:
                        best = (far, a, b)
        if best is None:
            return False
        _far, a, b = best
        wa, wb = weight[groups[a]].sum(), weight[groups[b]].sum()
        color[a] = (wa * color[a] + wb * color[b]) / (wa + wb)
        groups[a] += groups.pop(b)
        color.pop(b)
        return True

    def owned(group: list[int]) -> int:
        """整组都能用、总的偏得最少的已有颜色；没有时为 -1。"""
        fits = usable[group].all(axis=0) if names else np.zeros(0, bool)
        return int(np.where(fits, gap[group].sum(axis=0), np.inf).argmin()) if fits.any() else -1

    while unite(1.0):
        pass
    while sum(owned(group) < 0 for group in groups) > max(room, 0) and len(groups) > 1 and unite(math.inf):
        pass
    out: list = [None] * len(flat)
    fresh = 0
    for group, value in zip(groups, color):
        at = owned(group)
        if at < 0 and fresh >= room and names:
            at = int(gap[group].sum(axis=0).argmin())
        fresh += at < 0
        for i in group:
            out[i] = names[at] if at >= 0 else lab_to_hex(value)
    done: list[list[str]] = [[] for _ in faces]
    for (k, _part), value in zip(flat, out):
        done[k].append(value)
    return done, fresh


def visible(faces: list[dict], picture: np.ndarray) -> list[dict]:
    """去掉画了也看不见的：鼻子的影子、眼皮，底下已经是脸的阴影时。picture：五官以外都画好的画面（RGB）。"""
    from stage3.edge_routing import lab_to_hex
    from stage3.paperstack import _hex_rgb

    out = []
    for face in faces:
        parts = []
        for part in face["parts"]:
            if _KINDS[part["name"]] == "shade" and face["skin"]["shade"] is not None:
                shade = lab_to_hex(face["skin"]["shade"])
                under = picture[_cover([_dense(part["curve"], 8)], picture.shape[:2])]
                if len(under) and float(np.all(under == _hex_rgb(shade), axis=1).mean()) > 0.5:
                    continue
            parts.append(part)
        out.append({**face, "parts": parts})
    return out


def _area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def shapes(faces: list[dict], colors: list[list[str]], size: tuple[int, int], start: int) -> list[dict]:
    """五官的形状（与其余色块同一格式），每张脸一组：face-1、face-2……，编号从 start 起。"""
    from stage3.arcs import _anchors, _round

    scale = np.array(size, np.float64)
    out = []
    for number, (face, fills) in enumerate(zip(faces, colors), start=1):
        for part, fill in zip(face["parts"], fills):
            curve = [np.asarray(seg, np.float64) * scale for seg in part["curve"]]
            commands = [{"op": "M", "p": curve[0][0].tolist()}]
            commands += [{"op": "C", "h1": seg[1].tolist(), "h2": seg[2].tolist(), "p": seg[3].tolist()} for seg in curve]
            commands = _round(commands + [{"op": "Z"}])
            out.append({"id": start + len(out), "region": -1, "group": f"face-{number}", "fill": fill, "z": start + len(out) + 1,
                        "name": part["name"], "commands": commands, "anchors": _anchors(commands)})
    return out


def cover(faces: list[dict], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """标签网格上的两张布尔图：画上去的五官占的地方；理顺过的皮肤（脸廓里除去没有重画的五官）。"""
    calm = [face for face in faces if face["skin"] is not None]
    guards = _cover([guard for face in calm for guard in face["guards"]], shape)
    return _cover([zone for face in calm for zone in face["zones"] + face["soft"]], shape), _cover([face["oval"] for face in calm], shape) & ~guards


def matters(faces: list[dict], item: dict) -> np.ndarray:
    """收总色数时，窗口 item 里各处有多要紧（0–1，全图网格）。你框的窗口整个都要紧；自动放大的脸，画了五官的只有脸廓里面算数，
    别处打折：五官另有颜色，头发、衣领的十来种深浅不该把画面别处的颜色（奶昔上的樱桃）挤掉。"""
    inside = within(faces, item["window"]) if item.get("face") else []
    if not inside or any(face["skin"] is None for face in inside):
        return item["mask"].astype(np.float64)
    oval = _cover([face["oval"] for face in faces if face["skin"] is not None], item["mask"].shape)
    return item["mask"] * np.where(oval, 1.0, AROUND)


def boxes(faces: list[dict], given) -> list[tuple[float, float, float, float]]:
    """要自动放大的脸：框每边放宽 _GROW。用户画的框（given）已经装下脸的中心时不再加。"""
    out = []
    for face in faces:
        x0, y0, x1, y1 = face["box"]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if any(min(b[0], b[2]) <= cx <= max(b[0], b[2]) and min(b[1], b[3]) <= cy <= max(b[1], b[3]) for b in given or []):
            continue
        dx, dy = _GROW * (x1 - x0), _GROW * (y1 - y0)
        out.append((max(0.0, x0 - dx), max(0.0, y0 - dy), min(1.0, x1 + dx), min(1.0, y1 + dy)))
    return out

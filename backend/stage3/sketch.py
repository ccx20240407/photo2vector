"""照草稿画（S-9，绘制层，研究分支，默认关闭）：倒过来画——先有一份草稿说清楚画里有什么、在哪、什么形状，再由算法画。

原来的路是从像素往上猜：先切块，再猜哪几块是一样东西。照片缩到 128 像素再放大，画出来的大形几乎不变，可见缺的不是
看得更细，是不知道看到的是什么：暗处的头盔、手臂、披风粘成一块，边缘上根本没有线索。草稿补的就是这一样。

草稿只是一小段文字（check 说明格式）：从最远到最近，每样东西一个名字、一种主色、几个点的轮廓。它从哪里来都行——
backend/local_sketch.py 用小模型在本地写的、云端模型写的、手写的；这里不碰模型，全部是传统的图像处理：

1. 连线（_trace）：把点连成顺滑的曲线，明显的转角留尖；直边的、椭圆的、细线各按各的画。
2. 对准（_fit）：草稿的坐标是目测的，会偏几个像素到十几个像素。每条轮廓沿法线方向找照片上真正的分界（里外颜色分得开、
   那里又有边），整条一起定（动态规划），只许整段缓缓地挪，不许跟着毛边拐；直边仍是直边，椭圆仍是椭圆。看不出分界的
   地方（暗处、同色的两样东西）不动，听草稿的。
3. 叠放（_stack）：后面的盖住前面的，每个像素归最上面的那样东西；挤剩下的细条归旁边。之后外形整条重画成几段长弧和直线
   （sk_bold，见 silhouette.py），里面的块上完色也这样画一遍。
4. 上色（_pieces、_colors）：shade 的按照片的受光切成亮暗两档（shading.cut），pattern 的里面照原来的分区来，auto 的只留边缘清楚的；颜色从照片里取，
   草稿写的主色只用来认是哪一种（免得取到背景、影子、反光）。之后抹平柔光（sk_flat）：照片里没有真边界的明暗并成一整块；
   再颜色收拢（sk_tones，都见 swatches.py）：每样东西一个底色加一档影子，
   皮肤、头发全画面各用一套；同一档又挨着的先并成大块，再重画里面的轮廓。

出来的是一份普通的分区，之后照常照参考图派墨、定轮廓；配色在颜色收拢打开时由 swatches.py 定，关着时照常。"""

from __future__ import annotations

import json
import math
import re

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter1d

from color_space import srgb_to_oklab
from stage3 import masses, shading, silhouette, swatches, words

# sketch 照场景里带的草稿画（scene["sketch"]；没带就照常画）；sk_fit 轮廓往照片的分界上对准的力度（0 不挪，1 全力）；
# sk_follow 跟边：照片上边缘清楚的地方用照片的边（0 全听草稿的）；sk_zoom 自己找到脸和字、放大了细画（要先提取，见 backend/auto_focus.py）；
# sk_bold 轮廓重画：外形和里面的块整条重画成几段长弧和直线，零碎的小块不留（0 关闭；见 silhouette.py）；
# sk_tones 颜色收拢：每样东西几档颜色（1 只有底色，2 底色加一档影子，3 再多一档；0 关闭，颜色跟着照片走；见 swatches.py）；
# sk_flat 扁平：照片里没有真边界的明暗（天空、墙、脸上的柔光）抹平成一整块（0 关闭，越大抹得越多；见 swatches.calmed）；
# sk_broad 概括乱处：石头、树叶、盔甲、机器这样满是碎块的东西，画成两三种颜色的几大块；干净的不动（0 关闭，越大越容易算作乱；见 masses.py）；
# sk_color 重新配色：整幅画的颜色和明暗重新设计一遍（0 关闭，用照片的颜色提纯一点；1 全用新配的；见 scheme.py）
SKETCH_DEFAULTS = {"sketch": 0, "sk_fit": 1.0, "sk_follow": 1.0, "sk_zoom": 1, "sk_bold": 1.0, "sk_tones": 2, "sk_flat": 0.4, "sk_broad": 1.0, "sk_color": 1.0}
SKETCH_RANGES = {"sketch": (0, 1), "sk_fit": (0.0, 1.0), "sk_follow": (0.0, 1.0), "sk_zoom": (0, 1), "sk_bold": (0.0, 2.0), "sk_tones": (0, 3), "sk_flat": (0.0, 2.0), "sk_broad": (0.0, 2.0), "sk_color": (0.0, 1.0)}
SKETCH_INTS = {"sketch", "sk_zoom", "sk_tones"}

# 照草稿画时别的绘制参数跟着改：草稿的形状已经概括好了，不再概括；同色的两样东西也不并；块大、颜色少，色味一偏就很显眼（同概括平涂）
ADAPT = {"faces": 0, "gen_level": 0.0, "gen_neat": 0, "gen_spots": 0.0, "gen_shade": 0.0,
         "pal_fuse": 0.0, "pal_merge": False, "pal_tint": 0.03, "pal_chroma_floor": 0.02, "gradients": 0,
         # 草稿的曲线本来就顺，只要抹掉跟着照片走的那几段的毛刺：抹得和无线平涂一样重，方口袋、细胡须就磨没了
         "tidy_scale": 2.0, "geo_scale": 4.0, "line_gate": 0.0, "line_form": 0.0, "line_thin": 0.0, "line_thin_light": 0.0}
# 边缘清楚的地方、花样里面照原来的分区来：那份分区照这样整理（同无线平涂）
UNDER = {"gen_neat": 1, "gen_spots": 0.8, "gen_shade": 0.8}

SPARE = 1  # 配色先少用这么多种颜色，留给分色：用在分不开的、并错了色味的地方。总数不变（pal_colors + pal_detail_colors）

FILLS = ("flat", "shade", "pattern", "auto")
KINDS = ("smooth", "straight", "ellipse", "line", "fixed")

_MOST_THINGS, _MOST_POINTS = 120, 8000  # 草稿再大就不是草稿了
_NAME = 24  # 名字最多几个字
_STEP = 2.0  # 轮廓的取样间隔（工作像素）
_CORNER, _CORNER_EVEN = 62.0, 1.3  # 转折过这么多度的点留尖角；点少的形状每个点本来就转得多，要超过平均转折的这么多倍
_BRUSH = 14.0  # 短于线宽这么多倍的线两头收细，像一笔画的；更长的（绳子、树枝）一样粗

# ---- 对准 ----
_REACH = 0.024  # 最多挪多远（长边的倍数）；第二遍减半
_HALF = 0.45  # 也不超过这样东西在这里的半宽的这么多倍
_AREA, _EDGE, _STAY = 1.0, 0.55, 0.22  # 三样的分量：里外颜色分得开、压在边上、留在原处
_SLOPE = 0.22  # 相邻两点挪的距离差：每走一个像素差这么多像素时，代价和 _STAY 一样大
_CLEAR = 0.05  # 里外的色差有这么多，才信「里外分得开」
_SHARP = 0.06  # 边的反差有这么多，才信「这里有边」

# ---- 叠放、上色 ----
_THREAD = 1.6  # 挤剩下的细条：最宽处的半宽不到这么多（长边 1024 时的像素）
_CRUMB = 0.02  # 露出来的零碎：不到这样东西露出来的最大一块的这么多
# ---- 跟边 ----
_UNLIKE = np.array([0.5, 1.3, 1.3])  # 比颜色像不像：同一样东西有明有暗，明度放得宽；色味要紧
_KIND = 0.12  # 一块主要是谁的：按面积数，颜色差到这么多的打折
_BETTER = 0.03  # 颜色更像另一样东西，像得多这么多才算
_VISIBLE = 2.0  # 边缘证据（tidy.arc_evidence）到这么多，就是清楚的边
_SKIN = 2.5  # 偏出去的一截薄得不到这么多（长边 1024 时的像素）：只是没对齐，颜色不冲突就还回去
_SMALL = 0.015  # 占画面不到这么多的算小形状
_KEEP = 0.5  # 露出来的一片最多让出去这么多，再多就一点也不让
_TONES, _FACE_TONES = 3, 2  # 一样东西最多切成几片明暗；放大了细画的脸
_NEAR = 0.07  # 同一种颜色：差不到这么多
_HINT_TINT, _HINT_LIGHT = 0.07, 0.30  # 离草稿写的主色多远还算：色味、明度（照片里有明暗，明度放得宽）
_TRUST = 0.16  # 照片里找不到这么近的颜色：就用草稿写的
_PATTERN = 0.0004  # 花样里的一块至少占画面这么多
_INNER, _INNER_TINT = 1.0, 0.08  # auto：同一样东西里，强度（边缘证据 × 明度差的影响，同 shading.py）不到前者、色味差不到后者的分界不算数
_INSIDE = 0.6  # auto：一样东西里边缘清楚的两处，是两样东西的把握
_BIT, _LOUD = 0.0004, 0.16  # auto：不到画面这么多的一块，和旁边差不到后者的归旁边
_BOLD_INNER, _BOLD_TINT, _WEIGHT = 1.3, 0.09, 0.0045  # 轮廓重画开满时：前面 _INNER、_INNER_TINT 换成这两个；里面一块的分量（_thin_out）至少这么多
_RIM_WORTH, _RIM_SHARE, _RIM_THIN = 0.35, 0.33, 0.012  # 毛边：周长有这么多贴着外形、最宽处不到画面长边的这么多倍，分量打这么多折
_LARGE = 0.012  # 占画面这么多的不算零碎，不排座次
_BLEND = 0.05  # 离里外两种颜色的连线不到这么远，就是掺出来的
_HUED, _HUED_WORTH = 0.07, 1.7  # 和旁边色味不同（嘴唇和皮肤；色味除以明度再比）的，分量加到这么多倍：只差明暗的多半是影子
_MATES, _MATE_WORTH, _MATE_LOUD = 4, 2.5, 0.12  # 花样（条纹、格子、圆点）：颜色、大小差不多的有这么多块，和旁边又差得到 _MATE_LOUD，分量加到这么多倍
_SEEN = 3.0  # 轮廓重画：边缘证据到这么多，边就是十分清楚的
FOCUS_BOLD = 0.6  # 放大的窗口里轮廓重画的力度打这么多折：放大就是为了画细（扁平开满时不打折，见 focus_bold）
_PRY = 0.0045  # 量边界是真是软：看两侧多近的地方（长边的倍数）
HEAVY = 4.0  # 轮廓重画之后分色：大块的颜色更不肯动，见 set_apart
_HAIR = r"头发|hair|afro|\bwig\b"
_GRID, _FACE_LIKE = 240, 2.2  # 放大的窗口里认哪样东西是脸：格子的长边；比脸廓大这么多倍的不是脸
_APART = 0.055  # 分色：挨着的两样东西的颜色至少差这么多（OKLab）
_LIFTS = (0.03, -0.03, 0.05, -0.05, 0.07, -0.07, 0.09, -0.09, 0.12, -0.12)  # 可以调亮、调暗这么多
_MEET, _STRAY = 1.0, 6.0  # 没分开的代价（按共有的边占自己周长的比例算）；调一点的代价（每一份明度）
_ORDER = 0.03  # 同一样东西的亮面和暗面至少差这么多，不许颠倒
_TURNED = 0.02  # 配色之后色味差了这么多：并错了，重新挑一种
_FAR, _SAME_TINT, _TINTED = 0.14, 0.02, 4.0  # 借用现成的颜色：离配好的颜色不过这么远，色味更要相近（藏青的袖子不能借沙发的墨绿）；色味的分量
_WALL, _FIRM, _HUSH = 0.12, 0.45, 0.25  # 对着色样分色时，占画面到前者的大块（墙、天空）：最多挪 _FAR 的 _FIRM 倍、色味最多变 _SAME_TINT 的 _HUSH 倍
_WORTH = 0.12  # 另调一种颜色至少要省下这么多代价


def active(scene: dict, params: dict) -> bool:
    return int(params.get("sketch", 0)) > 0 and bool(scene.get("sketch"))


def unlined(scene: dict) -> dict:
    """照草稿画时用的场景：照片里的笔画不要；放大的窗口各有一份草稿，是全图草稿裁下来的那一块（closer）。"""
    windows = [{**item, "scene": {**item["scene"], "measured": [], "sketch": closer(scene["sketch"], item)}} for item in scene.get("focus") or []]
    return {**scene, "measured": [], **({"focus": windows} if windows else {})}


# ====================== 草稿的格式 ======================


def check(given) -> dict:
    """外面来的草稿 → 规整好的草稿；认不出来的抛 ValueError，说明哪里不对。

    {"w": 宽, "h": 高, "things": [{"name", "color", "fill", "kind", "width", "polys"}, …]}，从最远到最近：
    name 名字；color 主色 #rrggbb（可以没有）；fill：flat 一个颜色、shade 分亮暗两档、pattern 里面照原来的分区、
    auto 里面边缘清楚的块留着，含糊的并起来再分亮暗（不知道里面还有什么的时候用，草稿没写到的东西不会丢）；
    kind：smooth 弯的、straight 直边的、ellipse 椭圆（两条轴的四个端点，绕一圈）、line 细线（中线上的点，width 是线宽）、fixed 已经量准的（点很密，原样画，不对准也不跟边）；
    polys 一个或几个形状，每个是一串 [x, y]，坐标是 w × h 的像素。given 可以是解析好的 JSON，也可以是一段文字
    （模型常在前后加几句话或 ``` 围栏，取其中的 JSON）。当成不可信的数据：名字只留可见的字，数字只要有限的，太大的不收。"""
    if isinstance(given, (bytes, bytearray)):
        given = given.decode("utf-8", "replace")
    if isinstance(given, str):
        given = _parse(given)
    if not isinstance(given, dict) or not isinstance(given.get("things"), list):
        raise ValueError('草稿要有 "w"、"h" 和 "things"（一串东西，从最远到最近）')
    width, height = _number(given.get("w")), _number(given.get("h"))
    if width is None or height is None or not (8 <= width <= 20000 and 8 <= height <= 20000):
        raise ValueError('草稿的 "w"、"h" 要写图的宽和高（像素）')
    if len(given["things"]) > _MOST_THINGS:
        raise ValueError(f"草稿里有 {len(given['things'])} 样东西，最多 {_MOST_THINGS} 样")
    things, total = [], 0
    for index, item in enumerate(given["things"], start=1):
        if not isinstance(item, dict):
            continue
        kind = item.get("kind") if item.get("kind") in KINDS else "smooth"
        shapes = [points for points in map(lambda raw: _points(raw, width, height), _shapes(item.get("polys", item.get("poly"))))
                  if len(points) >= (2 if kind == "line" else 3)]
        if not shapes:
            continue
        total += sum(len(points) for points in shapes)
        if total > _MOST_POINTS:
            raise ValueError(f"草稿里的点太多（超过 {_MOST_POINTS} 个）")
        name = "".join(ch for ch in str(item.get("name") or "") if ch.isprintable()).strip()[:_NAME]
        color = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(item.get("color") or "").strip())
        thing = {"name": name or f"东西 {index}", "color": "#" + color[1].lower() if color else None,
                 "fill": item.get("fill") if item.get("fill") in FILLS else "flat", "kind": kind, "polys": shapes}
        if kind == "line":
            wide = _number(item.get("width"))
            thing["width"] = float(np.clip(wide if wide is not None else 0.004 * max(width, height), 0.5, 0.2 * max(width, height)))
        things.append(thing)
    if not things:
        raise ValueError("草稿里没有认得出的形状")
    return {"w": width, "h": height, "things": things}


def _parse(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("这段文字里没有 JSON")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(f"草稿不是完整的 JSON（第 {error.lineno} 行第 {error.colno} 个字附近）") from error


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _shapes(value) -> list:
    """polys 该是「一串形状，每个是一串点」；只有一个形状时常少写一层括号。"""
    if not isinstance(value, list) or not value:
        return []
    first = value[0]
    return [value] if isinstance(first, list) and first and not isinstance(first[0], list) else value


def _points(raw, width: float, height: float) -> list[list[float]]:
    out: list[list[float]] = []
    for item in raw if isinstance(raw, list) else ():
        pair = [_number(v) for v in item[:2]] if isinstance(item, list) and len(item) >= 2 else [None]
        if None in pair:
            continue
        point = [round(float(np.clip(pair[0], -0.5 * width, 1.5 * width)), 1), round(float(np.clip(pair[1], -0.5 * height, 1.5 * height)), 1)]
        if not out or point != out[-1]:
            out.append(point)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def crop(plan: dict, window) -> dict:
    """草稿里落在窗口（相对坐标 x0, y0, x1, y1）里的部分，坐标换成窗口的。伸出去的形状照旧伸出去：轮廓和全图的是同一条。"""
    low = np.array([window[0] * plan["w"], window[1] * plan["h"]])
    size = np.array([(window[2] - window[0]) * plan["w"], (window[3] - window[1]) * plan["h"]])
    things = []
    for k, thing in enumerate(plan["things"]):
        polys = [np.asarray(points, np.float64) - low for points in thing["polys"]]
        polys = [p for p in polys if np.all(p.max(axis=0) > 0) and np.all(p.min(axis=0) < size)]
        if polys:
            things.append({**thing, "of": k, "polys": [p.round(2).tolist() for p in polys]})
    things = things or [{**plan["things"][0], "kind": "straight", "polys": [[[0.0, 0.0], [size[0], 0.0], size.tolist(), [0.0, size[1]]]]}]
    return {**plan, "w": float(size[0]), "h": float(size[1]), "things": things}


def closer(plan: dict, item: dict) -> dict:
    """放大的窗口用的草稿：全图草稿裁下来，脸和字写细。item：窗口（见 stage3/focus.py 的 attach），坐标都相对窗口：
    faces [{"oval": 脸廓, "features": 五官那几样（和草稿里的一样东西同样写法，polys 相对窗口）}]；texts [字的四个角]。"""
    out = crop(plan, item["window"])
    size, things = np.array([out["w"], out["h"]]), out["things"]
    grid = max(1.0, max(size) / _GRID)
    hw = (max(4, round(size[1] / grid)), max(4, round(size[0] / grid)))

    def area(polygons) -> np.ndarray:
        mask = np.zeros(hw, np.uint8)
        cv2.fillPoly(mask, [np.round(np.asarray(p, np.float64) / grid).astype(np.int32) for p in polygons], 1)
        return mask > 0

    def top() -> np.ndarray:
        """每个格子最上面的是第几样东西。"""
        shapes = _trace({**out, "things": things}, (hw[1], hw[0]))
        cover = _cover(shapes, hw)
        return np.array([shape["thing"] for shape in shapes] + [-1])[cover]

    if item.get("faces"):  # 放大之后头发会分出一丝一缕：照旧两档
        things = [{**thing, "fill": "shade", "tones": _FACE_TONES} if re.search(_HAIR, thing["name"], re.I) and thing["kind"] == "smooth" else thing for thing in things]
    for face in item.get("faces") or []:
        oval = np.asarray(face["oval"], np.float64) * size
        inside = area([oval])
        if not inside.any():
            continue
        # 全图画过的五官不要了，下面重画；别人写的草稿里已经有五官的，照它的
        things = [thing for thing in things if thing["kind"] != "fixed" or not (area(thing["polys"]) & inside).any()]
        small = [thing for thing in things if (m := area(thing["polys"])).sum() < 0.25 * inside.sum() and (m & inside).sum() > 0.7 * m.sum() > 0]
        owner = top()
        ids, count = np.unique(owner[inside], return_counts=True)
        main = int(ids[count.argmax()])
        if (owner == main).sum() > _FACE_LIKE * inside.sum():  # 占得最多的比脸大得多，是整个人、整片头发：上面另放一张脸
            things.insert(main + 1, {"name": "脸", "of": things[main].get("of"), "color": None, "fill": "auto", "kind": "smooth", "width": 0.0, "polys": [oval.round(2).tolist()]})
            main += 1
        if face["features"] and len(small) < 2:
            things[main] = {**things[main], "fill": "shade", "tones": _FACE_TONES}  # 五官重画，照片里的碎块不留；小脸一个底色加一块影子
            things += [{**part, "polys": [(np.asarray(p, np.float64) * size).round(2).tolist() for p in part["polys"]]} for part in face["features"]]
    for quad in item.get("texts") or []:
        inside = area([np.asarray(quad, np.float64) * size])
        ids, count = np.unique(top()[inside], return_counts=True)
        for k in ids[count > 0.1 * max(count.sum(), 1)].tolist():
            if things[k]["fill"] in ("flat", "shade"):
                things[k] = {**things[k], "fill": "auto"}  # 字在它上面：里面边缘清楚的都留着
    return {**out, "things": things}


def layer_names(plan: dict) -> list[str]:
    """每样东西在 SVG 里的图层名：能当 XML 的 id，互不相同（Illustrator、Figma 拿 id 当图层名）。"""
    names: list[str] = []
    for thing in plan["things"]:
        name = re.sub(r"[^\w\-.·]+", "-", thing["name"]).strip("-.·") or "东西"
        if not re.match(r"[^\W\d]|_", name):
            name = "_" + name
        final, number = name, 2
        while final in names:
            final, number = f"{name}-{number}", number + 1
        names.append(final)
    return names


# ====================== 连线 ======================


def _trace(plan: dict, size: tuple[int, int]) -> list[dict]:
    """草稿的形状 → 工作图上的闭合折线，从后到前：{"thing", "kind", "curve": N×2, "span": 草稿的点距, "corners": 直边形状的顶点在 curve 里的位置}。"""
    scale = np.array([size[0] / plan["w"], size[1] / plan["h"]])
    out = []
    for k, thing in enumerate(plan["things"]):
        for points in thing["polys"]:
            p = np.asarray(points, np.float64) * scale - 0.5  # 像素中心在整数上
            kind, corners = thing["kind"], None
            if kind == "ellipse" and len(p) == 4:
                curve = _ellipse(p)
            elif kind == "line":
                curve = _ribbon(_through(p, False), thing["width"] * float(scale.mean()))
            elif kind == "fixed":
                curve = _straight(p)[0]
            elif kind == "straight" or len(p) == 3:
                kind = "straight"
                curve, corners = _straight(p)
            else:
                kind = "smooth"
                curve = _through(p, True)
            if len(curve) >= 3:
                around = float(np.hypot(*(np.roll(p, -1, axis=0) - p).T).sum())
                out.append({"thing": k, "kind": kind, "curve": curve, "span": around / len(p), "corners": corners})
    return out


def _through(p: np.ndarray, closed: bool) -> np.ndarray:
    """顺滑地穿过每个点（Hermite，切线取前后两点的连线）；转得急的点留尖角。"""
    count = len(p)
    if count < 3:
        return _straight(p, closed)[0]
    before, after = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
    turn = np.degrees(np.arccos(np.clip((before * after).sum(axis=1) / np.maximum(np.hypot(*before.T) * np.hypot(*after.T), 1e-9), -1.0, 1.0)))
    corner = turn > max(_CORNER, _CORNER_EVEN * 360.0 / count if closed else 0.0)
    if not closed:
        corner[[0, -1]] = True
    pieces = []
    for i in range(count if closed else count - 1):
        j = (i + 1) % count
        step = p[j] - p[i]
        length = float(np.hypot(*step))
        leave = 0.5 * (step if corner[i] else p[j] - p[i - 1])
        arrive = 0.5 * (step if corner[j] else p[(j + 1) % count] - p[i])
        # 一头近一头远时切线太长会打圈
        leave = leave * min(1.0, 1.2 * length / max(float(np.hypot(*leave)), 1e-9))
        arrive = arrive * min(1.0, 1.2 * length / max(float(np.hypot(*arrive)), 1e-9))
        t = np.linspace(0.0, 1.0, max(2, int(math.ceil(length / _STEP)) + 1))[:-1, None]
        pieces.append((2 * t**3 - 3 * t**2 + 1) * p[i] + (t**3 - 2 * t**2 + t) * leave + (3 * t**2 - 2 * t**3) * p[j] + (t**3 - t**2) * arrive)
    if not closed:
        pieces.append(p[-1:])
    return np.concatenate(pieces)


def _straight(p: np.ndarray, closed: bool = True) -> tuple[np.ndarray, np.ndarray]:
    pieces, corners, total = [], [], 0
    for i in range(len(p) if closed else len(p) - 1):
        q = p[(i + 1) % len(p)]
        t = np.linspace(0.0, 1.0, max(2, int(math.ceil(float(np.hypot(*(q - p[i]))) / _STEP)) + 1))[:-1, None]
        pieces.append((1.0 - t) * p[i] + t * q)
        corners.append(total)
        total += len(t)
    if not closed:
        pieces.append(p[-1:])
    return np.concatenate(pieces), np.array(corners)


def _ellipse(p: np.ndarray) -> np.ndarray:
    """四个点是两条轴的端点，绕一圈：对边的两点连成一条轴。"""
    center, first, second = p.mean(axis=0), 0.5 * (p[0] - p[2]), 0.5 * (p[1] - p[3])
    # 目测的两条轴不会正好垂直：取整后仍是椭圆（仿射像），不用管
    around = math.pi * (np.hypot(*first) + np.hypot(*second))
    t = np.linspace(0.0, 2.0 * math.pi, max(12, int(around / _STEP)), endpoint=False)[:, None]
    return center + np.cos(t) * first + np.sin(t) * second


def _ribbon(middle: np.ndarray, width: float) -> np.ndarray:
    """中线 → 有粗细的一笔。短的两头收细，长的一样粗。"""
    tangent = np.gradient(middle, axis=0)
    tangent /= np.maximum(np.hypot(*tangent.T), 1e-9)[:, None]
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    at = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(middle, axis=0).T))])
    length = max(float(at[-1]), 1e-9)
    half = np.full(len(middle), 0.5 * width)
    if length < _BRUSH * width:
        half *= 0.35 + 0.65 * np.sqrt(np.clip(np.sin(math.pi * at / length), 0.0, 1.0))
    return np.concatenate([middle + half[:, None] * normal, (middle - half[:, None] * normal)[::-1]])


# ====================== 对准 ======================


def _cover(shapes: list[dict], hw: tuple[int, int]) -> np.ndarray:
    """每个像素归第几个形状（最上面的那个）；没盖到的归最远的。"""
    out = np.zeros(hw, np.int32)
    for rank, shape in enumerate(shapes):
        cv2.fillPoly(out, [np.round(shape["curve"] * 16.0).astype(np.int32)], rank, cv2.LINE_8, 4)
    return out


def _fit(shapes: list[dict], lab: np.ndarray, amount: float) -> list[dict]:
    """每条看得见的轮廓挪到照片的分界上。lab：去纹理的工作图。"""
    if amount <= 0:
        return shapes
    height, width = lab.shape[:2]
    look = cv2.GaussianBlur(lab, (0, 0), 1.0)
    for share in (1.0, 0.5):
        reach = max(2, int(round(amount * share * _REACH * max(height, width))))
        rank = _cover(shapes, (height, width))
        thing = np.array([shape["thing"] for shape in shapes])
        shapes = [_fit_one(shape, r, rank, thing, look, reach) for r, shape in enumerate(shapes)]
    return shapes


def _normals(curve: np.ndarray) -> np.ndarray:
    """闭合折线每个点上朝外的单位法线。"""
    tangent = np.roll(curve, -1, axis=0) - np.roll(curve, 1, axis=0)
    tangent = gaussian_filter1d(tangent, 1.0, axis=0, mode="wrap")
    tangent /= np.maximum(np.hypot(*tangent.T), 1e-9)[:, None]
    q = np.roll(curve, -1, axis=0)
    turn = 1.0 if float((curve[:, 0] * q[:, 1] - q[:, 0] * curve[:, 1]).sum()) > 0 else -1.0
    return turn * np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)


def _read(image: np.ndarray, points: np.ndarray, nearest: bool = False) -> np.ndarray:
    """points：(…, 2) 的坐标，返回同样形状的取样。"""
    at = points.astype(np.float32).reshape(len(points), -1, 2)
    out = cv2.remap(image, at[..., 0], at[..., 1], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(*points.shape[:-1], *image.shape[2:])


def _fit_one(shape: dict, me: int, rank: np.ndarray, thing: np.ndarray, look: np.ndarray, reach: int) -> dict:
    curve = shape["curve"]
    height, width = rank.shape
    if len(curve) < 8 or shape["kind"] == "fixed":
        return shape
    normal = _normals(curve)
    inside, outside = (_read(rank.astype(np.float32), curve + side * normal, True).astype(np.int64) for side in (-2.5, 2.5))
    here = np.all((curve > 2.0) & (curve < [width - 3.0, height - 3.0]), axis=1)
    # 看得见的轮廓：里面就是自己，外面是垫在下面的别的东西；外面是盖在上面的，那条边归它管
    seen = here & (thing[inside] == shape["thing"]) & (thing[outside] != shape["thing"]) & (outside < me)
    if np.count_nonzero(seen) < 4:
        return shape
    # 自己这里有多厚：细的东西不能挪过头，挪到自己的另一边去
    mask = np.zeros(rank.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(curve * 16.0).astype(np.int32)], 1, cv2.LINE_8, 4)
    deep = _depth(mask, curve, normal, 3.0 * reach)
    limit = np.clip(np.maximum(_HALF * deep, 1.0), 1.0, reach)
    offsets = np.arange(-2 * reach, 2 * reach + 1)
    ring = curve[:, None] + offsets[None, :, None] * normal[:, None]
    color = _read(look, ring).astype(np.float64)
    owner = _read(rank.astype(np.float32), ring, True).astype(np.int64)
    # 里外各是什么颜色：看离轮廓远一点、确定是自己（是外面那样东西）的地方，沿轮廓抹匀
    near = np.abs(offsets)[None] > np.minimum(limit, 0.8 * deep)[:, None]
    ours = near & (offsets < 0) & (thing[owner] == shape["thing"]) & (-offsets[None] < np.maximum(1.6 * deep, 2.0)[:, None])
    theirs = near & (offsets > 0) & (thing[owner] == thing[outside][:, None])
    span = max(2.0, reach / _STEP)
    within, spread = _along(color, ours, seen, span)
    beyond, loose = _along(color, theirs, seen, span)
    gap = np.linalg.norm(within - beyond, axis=1)
    toward = (((color - within[:, None]) ** 2).sum(axis=2) - ((color - beyond[:, None]) ** 2).sum(axis=2)) / (gap[:, None] ** 2 + 4e-4)
    toward = np.clip(toward, -1.0, 1.0) * (gap / (gap + _CLEAR + 0.5 * (spread + loose)))[:, None]
    zero = 2 * reach
    grown = np.cumsum(toward, axis=1)
    grown = grown - grown[:, zero : zero + 1]  # 轮廓挪到 d：0 到 d 之间的像素换了归属，颜色对得上的省、对不上的贵
    step = np.linalg.norm(np.roll(color, -1, axis=1) - np.roll(color, 1, axis=1), axis=2)
    step[:, [0, -1]] = 0.0
    use = slice(reach, 3 * reach + 1)
    move = offsets[use].astype(np.float64)
    cost = _AREA * grown[:, use] / reach - _EDGE * (step / (step + _SHARP))[:, use]
    cost = np.where(seen[:, None], cost, 0.0) + _STAY * (move / reach)[None] ** 2
    cost = np.where(np.abs(move)[None] <= limit[:, None] + 1e-6, cost, 1e3)
    gaps = np.hypot(*(np.roll(curve, -1, axis=0) - curve).T)
    shift = _settle(cost, move, np.maximum(gaps, 0.5), reach)
    return _moved(shape, normal, shift, seen)


def _depth(mask: np.ndarray, curve: np.ndarray, normal: np.ndarray, most: float) -> np.ndarray:
    """从轮廓往里，走到这个形状的中线有多远（局部的半宽）。"""
    inner = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    steps = np.arange(1.0, max(most, 2.0) + 1.0, 1.0)
    along = _read(inner, curve[:, None] - steps[None, :, None] * normal[:, None])
    return np.maximum.accumulate(along, axis=1)[:, -1].astype(np.float64)


def _along(color: np.ndarray, use: np.ndarray, seen: np.ndarray, span: float) -> tuple[np.ndarray, np.ndarray]:
    """每个轮廓点一侧的颜色（那一侧取样的平均，沿轮廓抹匀）和起伏。"""
    weight = (use & seen[:, None]).astype(np.float64)
    total, first = weight.sum(axis=1), (color * weight[..., None]).sum(axis=1)
    second = ((color**2).sum(axis=2) * weight).sum(axis=1)
    whole = max(float(total.sum()), 1e-9)
    mean = first.sum(axis=0) / whole
    # 掺一点整圈的平均：一整段都没有取样的地方也有值
    total, first, second = (gaussian_filter1d(v, span, axis=0, mode="wrap") for v in (total, first, second))
    blend = 1e-3
    first, second = first + blend * mean, second + blend * float((mean**2).sum())
    total = total + blend
    middle = first / total[:, None]
    return middle, np.sqrt(np.maximum(second / total - (middle**2).sum(axis=1), 0.0))


def _settle(cost: np.ndarray, move: np.ndarray, gaps: np.ndarray, reach: int) -> np.ndarray:
    """整圈一起定：每个点挪多少（动态规划）。首尾相接：绕两圈，取中间的一整圈。"""
    count, kinds = cost.shape
    slope = _STAY * ((move[:, None] - move[None]) / _SLOPE) ** 2
    best = np.zeros(kinds)
    back = np.empty((2 * count, kinds), np.int32)
    lines = np.arange(kinds)
    for k in range(2 * count):
        price = best[None] + slope / (gaps[(k - 1) % count] ** 2) * 0.05
        back[k] = price.argmin(axis=1)
        best = price[lines, back[k]] + cost[k % count]
        best -= best.min()
    at = int(best.argmin())
    pick = np.empty(2 * count, np.int32)
    for k in range(2 * count - 1, -1, -1):
        pick[k] = at
        at = int(back[k, at])
    half = count // 2
    return move[np.roll(pick[half : half + count], half)]


def _moved(shape: dict, normal: np.ndarray, shift: np.ndarray, seen: np.ndarray) -> dict:
    """按各点该挪的距离挪轮廓；挪完还是原来那种形状。"""
    curve, kind = shape["curve"], shape["kind"]
    if kind == "straight":
        return {**shape, "curve": _straight(_moved_corners(shape, shift, seen))[0]}
    if kind in ("ellipse", "line"):
        # 整个挪动、缩放、稍微倾斜：最小二乘，向「不动」收一点
        x = np.column_stack([curve - curve.mean(axis=0), np.full(len(curve), float(np.std(curve)))])
        weight = np.where(seen, 1.0, 0.05)[:, None]
        if kind == "line":  # 太细，两侧各说各的：只整个挪
            return {**shape, "curve": curve + (shift[:, None] * normal * weight).sum(axis=0) / weight.sum()}
        ridge = 0.08 * float((weight * x**2).sum() / 3.0) * np.eye(3)
        turn = np.linalg.solve(x.T @ (weight * x) + ridge, x.T @ (weight * shift[:, None] * normal))
        return {**shape, "curve": curve + x @ turn}
    # 弯的：挪动的箭头沿轮廓抹匀，只剩缓缓的起伏；草稿的点越稀，抹得越宽
    sigma = float(np.clip(0.22 * shape["span"] / _STEP, 2.0, 14.0))
    push = gaussian_filter1d(shift[:, None] * normal, sigma, axis=0, mode="wrap")
    return {**shape, "curve": curve + push}


def _moved_corners(shape: dict, shift: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """直边的形状：每条边整条平移、稍转，新的顶点是相邻两条边的交点。"""
    curve, corners = shape["curve"], shape["corners"]
    count = len(corners)
    old = curve[corners]
    ends = np.empty((count, 2, 2))
    for i in range(count):
        start, stop = int(corners[i]), int(corners[i + 1]) if i + 1 < count else len(curve)
        a, b = old[i], old[(i + 1) % count]
        way = (b - a) / max(float(np.hypot(*(b - a))), 1e-9)
        side = _side(old, way)
        u = np.linspace(-1.0, 1.0, stop - start)
        weight = seen[start:stop] * (np.abs(u) < 0.92)
        lift = tilt = 0.0
        if weight.sum() >= 2:
            x = np.stack([np.ones(len(u)), u], axis=1)
            solved = np.linalg.solve((x * weight[:, None]).T @ x + np.diag([0.05, 0.6]) * weight.sum(), (x * weight[:, None]).T @ shift[start:stop])
            share = float(weight.sum() / len(u))
            lift, tilt = solved * min(1.0, 2.0 * share)
        ends[i] = a + (lift - tilt) * side, b + (lift + tilt) * side
    out = np.empty((count, 2))
    for i in range(count):
        (a, b), (c, d) = ends[i - 1], ends[i]
        r, s = b - a, d - c
        cross = r[0] * s[1] - r[1] * s[0]
        middle = 0.5 * (b + c)
        if abs(cross) > 0.4 * float(np.hypot(*r) * np.hypot(*s)):
            t = ((c - a)[0] * s[1] - (c - a)[1] * s[0]) / cross
            meet = a + t * r
            if np.hypot(*(meet - middle)) < 3.0 * max(float(np.hypot(*(b - old[i]))), float(np.hypot(*(c - old[i]))), 1.0):
                middle = meet
        out[i] = middle
    return out


def _side(polygon: np.ndarray, way: np.ndarray) -> np.ndarray:
    """这条边朝外的方向（与 _normals 同向）。"""
    q = np.roll(polygon, -1, axis=0)
    turn = 1.0 if float((polygon[:, 0] * q[:, 1] - q[:, 0] * polygon[:, 1]).sum()) > 0 else -1.0
    return turn * np.array([way[1], -way[0]])


# ====================== 叠放 ======================


def _stack(shapes: list[dict], hw: tuple[int, int]) -> np.ndarray:
    """每个像素归哪样东西。"""
    return _swept(np.array([shape["thing"] for shape in shapes])[_cover(shapes, hw)])


def _swept(owner: np.ndarray) -> np.ndarray:
    """被挤剩下的细条、零碎归旁边的：它们是两份轮廓对不齐留下的，不是画面里的形状。"""
    from skimage.measure import label as label_parts

    hw = owner.shape
    parts = label_parts(owner, connectivity=1, background=-1) - 1
    count = int(parts.max()) + 1
    area = np.bincount(parts.ravel(), minlength=count)
    whose = np.empty(count, np.int64)
    whose[parts.ravel()] = owner.ravel()
    biggest = np.zeros(int(owner.max()) + 1, np.int64)
    np.maximum.at(biggest, whose, area)
    unit = max(hw) / 1024.0
    drop = np.zeros(count, bool)
    for k, box in enumerate(find_objects(parts + 1, max_label=count)):
        if area[k] == biggest[whose[k]]:
            continue
        inner = cv2.distanceTransform(np.pad((parts[box] == k).astype(np.uint8), 1), cv2.DIST_L2, 5)
        drop[k] = area[k] < _CRUMB * biggest[whose[k]] or float(inner.max()) < _THREAD * unit
    gone = drop[parts]
    if gone.any() and not gone.all():
        at = distance_transform_edt(gone, return_distances=False, return_indices=True)
        owner = owner[tuple(at)]
    return owner


def _clearness(cells: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """原来那些块的边界清不清楚（tidy.arc_evidence），落在边界两侧的像素上。"""
    from stage3.redraw import _edge_map

    return np.minimum(_edge_map(cells, lab, lambda item: item), 6.0)


def _follow(owner: np.ndarray, cells: np.ndarray, lab: np.ndarray, plan: dict, amount: float, evidence: np.ndarray | None = None) -> np.ndarray:
    """跟边：边缘清楚的地方听照片的，看不清的地方才听草稿的。

    cells 是原来从照片上切出来的块：一块里面颜色是匀的，没有边；块与块之间才有边。草稿的轮廓从一块中间穿过去，这一刀照片上
    没有依据。这一块颜色明明是甲的，却有一截划给了乙，而且这一截和乙的其余部分之间照片上有清楚的边——那就是草稿画偏了
    （白色的爆炸星少画了几个尖），整截还给甲。边不清楚的（同色的头发和脸、暗处粘在一起的手臂和披风）照旧听草稿的。"""
    from skimage.measure import label as label_parts

    if amount <= 0:
        return owner
    count = len(plan["things"])
    parts = label_parts(cells.astype(np.int64) * count + owner, connectivity=1, background=-1) - 1
    flat = parts.ravel()
    total = int(parts.max()) + 1
    area = np.bincount(flat, minlength=total).astype(np.float64)
    whose, cell = np.empty(total, np.int64), np.empty(total, np.int64)
    whose[flat], cell[flat] = owner.ravel(), cells.ravel()
    color = np.stack([np.bincount(flat, lab[..., k].ravel(), total) for k in range(3)], axis=1) / area[:, None]
    hints = [_hint(thing["color"]) for thing in plan["things"]]
    seen = np.stack([np.bincount(owner.ravel(), lab[..., k].ravel(), count) for k in range(3)], axis=1) / np.maximum(np.bincount(owner.ravel(), minlength=count), 1)[:, None]
    look = np.array([seen[k] if hint is None else hint for k, hint in enumerate(hints)])
    off = np.linalg.norm((color[:, None] - look[None]) * _UNLIKE, axis=2)  # [截, 东西] 颜色差多少
    near = np.exp(-((off / _KIND) ** 2))
    held = np.zeros((int(cells.max()) + 1, count))
    np.add.at(held, (cell, whose), area * near[np.arange(total), whose])
    main = held.argmax(axis=1)[cell]  # 这一块主要是谁的
    astray = main != whose
    if not astray.any():
        return owner
    # 这一截和同一样东西里别的块之间的边清不清楚
    evidence = _clearness(cells, lab) if evidence is None else evidence
    length, strength = np.zeros(total), np.zeros(total)
    for at, to in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        edge = (cells[at] != cells[to]) & (owner[at] == owner[to])
        sharp = np.maximum(evidence[at][edge], evidence[to][edge])
        for side in (parts[at][edge], parts[to][edge]):
            length += np.bincount(side, minlength=total)
            strength += np.bincount(side, sharp, total)
    clear = strength / np.maximum(length, 1.0)
    deep = np.zeros(total)
    inner = np.zeros(owner.shape, np.float32)
    for k, box in enumerate(find_objects(parts + 1, max_label=total)):
        if astray[k]:
            here = parts[box] == k
            inner[box][here] = cv2.distanceTransform(np.pad(here, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1][here]
    np.maximum.at(deep, flat, inner.ravel())
    row = np.arange(total)
    gain = off[row, whose] - off[row, main]
    # 形状说得很明白的，对准过就比照片的毛边准：椭圆、细线、小的直边形状（十字、口袋）不改，大的直边形状只改画偏了的一整截
    exact = np.array([thing["kind"] != "smooth" for thing in plan["things"]])
    firm = np.array([thing["kind"] in ("ellipse", "line", "fixed") for thing in plan["things"]]) | exact & (np.bincount(whose, area, count) < _SMALL * owner.size)
    motley = np.array([thing["fill"] == "pattern" for thing in plan["things"]])  # 花的东西里什么颜色都有：颜色不像它，不说明不是它的
    wrong = (gain > _BETTER) & (clear * amount >= _VISIBLE) & (length >= 0.5 * np.sqrt(area)) & ~motley[whose] & ~firm[whose] & ~firm[main]
    loose = (gain > -_BETTER) & (deep <= _SKIN * max(owner.shape) / 1024.0) & ~exact[whose] & ~exact[main]
    give = astray & (length > 0) & (wrong | loose)
    # 草稿说有的不许整个吃掉：猫的一根胡须、远处的小东西，照片上切不出来，正要靠草稿
    island = label_parts(owner, connectivity=1, background=-1) - 1
    home = np.empty(total, np.int64)
    home[flat] = island.ravel()
    lost = np.bincount(home[give], area[give], int(island.max()) + 1)
    give &= (lost <= _KEEP * np.bincount(home, area, len(lost)))[home]
    return _swept(np.where(give, main, whose)[parts])


# ====================== 上色 ======================


def _hint(color: str | None) -> np.ndarray | None:
    if color is None:
        return None
    rgb = np.array([[[int(color[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]]], np.float32)
    return srgb_to_oklab(rgb)[0, 0].astype(np.float64)


def _pick(color: np.ndarray, hint: np.ndarray | None, free: bool) -> tuple[np.ndarray, float]:
    """一片像素的固有色：最多的那种颜色，离草稿写的主色越近越优先。返回 (颜色, 离主色多远)。
    free：明度随它（亮面、暗面自己有深浅），只看色味。"""
    if len(color) > 4000:
        color = color[:: len(color) // 4000 + 1]
    _cells, index, count = np.unique(np.floor(color / 0.04).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    index = index.ravel()
    middle = np.stack([np.bincount(index, color[:, k]) for k in range(3)], axis=1) / count[:, None]
    near = np.linalg.norm(middle[:, None] - middle[None], axis=2) < _NEAR
    weight = near @ count.astype(np.float64)
    far = np.zeros(len(middle))
    if hint is not None:
        light = 0.0 if free else ((middle[:, 0] - hint[0]) / _HINT_LIGHT) ** 2
        weight = weight * np.exp(-((np.hypot(*(middle - hint)[:, 1:].T) / _HINT_TINT) ** 2) - light)
        far = np.hypot(np.hypot(*(middle - hint)[:, 1:].T), 0.0 if free else 0.5 * (middle[:, 0] - hint[0]))
    best = int(weight.argmax())
    use = near[best]
    return (middle[use] * count[use, None]).sum(axis=0) / count[use].sum(), float(far[best])


def partition(scene: dict, source: dict, params: dict) -> dict:
    """草稿 + 照片 → 一份分区（每片一个编号，"thing" 是它属于第几样东西）。source：原来的分区，花样照它的来。"""
    from stage3.edge_routing import lab_to_hex
    from stage3.focus import palette_shares

    plan = scene["sketch"]
    height, width = np.asarray(source["labels"]).shape
    lab = np.asarray(scene["lab"], np.float32)
    if lab.shape[:2] != (height, width):
        lab = cv2.resize(lab, (width, height), interpolation=cv2.INTER_AREA)
    shapes = _fit(_trace(plan, (width, height)), lab, float(params.get("sk_fit", 1.0)))
    cells, follow = np.asarray(source["labels"]), float(params.get("sk_follow", 1.0))
    evidence = _clearness(cells, lab) if follow > 0 or any(thing["fill"] == "auto" for thing in plan["things"]) else None
    owner = _follow(_stack(shapes, (height, width)), cells, lab, plan, follow, evidence)
    bold, clear, flat, broad = float(params.get("sk_bold", 0.0)), None, float(params.get("sk_flat", 0.0)), float(params.get("sk_broad", 0.0))
    if (bold > 0 or broad > 0) and silhouette.inked(lab):  # 原图本身就是线稿：一笔都不概括
        bold = broad = 0.0
    if bold > 0:
        owner, clear, (cells, lab, evidence) = _redrawn(owner, plan, bold, cells, lab, _clearness(cells, lab) if evidence is None else evidence)
    labels = np.full((height, width), -1, np.int64)
    fill: list[np.ndarray] = []
    whose: list[int] = []
    kin: list[tuple[int, int]] = []  # (哪样东西, 里面的哪一处)：同一处的几片只差明暗
    for k, box in enumerate(find_objects(owner + 1)):
        if box is None:
            continue
        mask = owner[box] == k
        thing = plan["things"][k]
        pieces, groups, pure = _pieces(thing, mask, lab[box], cells[box], None if evidence is None else evidence[box], max(height, width), float(params.get("gen_blade", 0.0)), bold, broad)
        for part, where, color in _colors(thing, mask, pieces, lab, box, pure):
            labels[box][where] = len(fill)
            fill.append(color)
            whose.append(k)
            kin.append((k, int(groups[part])))
    tones, swatch, notes = int(params.get("sk_tones", 0)), [], {}
    if flat > 0:  # 扁平：没有真边界的明暗先抹平
        labels, fill, whose, kin = _calmed(labels, fill, whose, kin, plan, lab, flat)
    if tones > 0:  # 颜色收拢：先认料、分档，挨着的同一档并成大块，再重画轮廓
        labels, fill, whose, kin, swatch, notes = _gathered(labels, fill, whose, kin, plan, tones, scene.get("book"), lab if flat > 0 else None, flat)
    if bold > 0:
        labels = silhouette.inner(labels, np.array(whose), bold, clear, _BIT * labels.size)
        left, labels = np.unique(labels, return_inverse=True)  # 整个被并掉的不留空号
        labels = labels.reshape(height, width)
        fill, whose, kin, swatch = ([item[i] for i in left.tolist()] if item else [] for item in (fill, whose, kin, swatch))
    count = len(fill)
    area = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    colors = np.array(fill)
    saliency = np.bincount(labels.ravel(), np.asarray(source["saliency"], np.float64)[np.asarray(source["labels"])].ravel(), count) / area
    hexes = [lab_to_hex(color) for color in colors]
    regions = [{"id": i, "kind": "material", "material": i, "shade_level": 0, "layer": "base", "parent": -1, "detail_level": 0,
                "area": float(area[i]), "lab": [round(float(v), 4) for v in colors[i]], "hex": hexes[i]} for i in range(count)]
    extraction = {**(source.get("extraction") or {}), "regions": regions, "boundaries": _boundaries(labels, np.array(whose), [sorted(set(kin)).index(item) for item in kin]),
                  "materials": len(set(whose)), "shade_parts": count - len(set(whose)), "details": 0}
    extraction.pop("cues", None)
    return {**source, "labels": labels.astype(np.int32), "fill": colors.astype(np.float32), "mean": colors.astype(np.float32), "area": area,
            "saliency": saliency.astype(np.float32), "chroma": np.hypot(colors[:, 1], colors[:, 2]).astype(np.float32), "hex": hexes,
            "palette": palette_shares(hexes, area), "region_count": count, "extraction": extraction, "thing": np.array(whose, np.int64),
            **(swatches.kept(swatch, notes) if tones > 0 else {})}


def focus_bold(params: dict) -> float:
    """放大的窗口里轮廓重画的力度。"""
    return (FOCUS_BOLD + (1.0 - FOCUS_BOLD) * min(1.0, float(params.get("sk_flat", 0.0)))) * float(params["sk_bold"])


def _pried(labels: np.ndarray, sides: list[dict], lab: np.ndarray) -> list[dict]:
    """量每条分界在照片上是真是软，记在 sides 里："jump" 紧挨着分界的两侧跳了多少明度（扣掉两片自己里头的起伏）；
    柔和的渐变隔得远才看得出差别，紧挨着几乎不跳。"jumps" 沿着分界各处的跳，从小到大取九个：额头那段没有真边界、下巴那段有，
    只看一个数看不出来。"""
    from scipy.ndimage import median

    height, width = labels.shape
    r = max(2, int(round(_PRY * max(height, width))))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    light = cv2.GaussianBlur(np.ascontiguousarray(lab[..., 0], np.float32), (0, 0), 0.8)
    swing = cv2.dilate(light, disc) - cv2.erode(light, disc)
    count = int(labels.max()) + 1
    inside, keys, values = np.ones(labels.shape, bool), [], []
    for at, to in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        a, b = labels[at], labels[to]
        m = a != b
        inside[at] &= ~m
        inside[to] &= ~m
        keys.append(np.minimum(a[m], b[m]) * count + np.maximum(a[m], b[m]))
        values.append(np.maximum(swing[at][m], swing[to][m]))
    deep = cv2.erode(inside.astype(np.uint8), disc) > 0
    calm = np.nan_to_num(np.asarray(median(swing, np.where(deep, labels, -1), np.arange(count)), np.float64)) if deep.any() else np.zeros(count)
    calm = np.where(np.bincount(labels[deep].ravel(), minlength=count) > 0, calm, 0.0)
    keys = np.concatenate(keys)
    if not len(keys):
        return sides
    names, at = np.unique(keys, return_inverse=True)
    at, values = at.ravel(), np.concatenate(values).astype(np.float64)
    middle = dict(zip(names.tolist(), np.asarray(median(values, at, np.arange(len(names))), np.float64).tolist()))
    order = np.lexsort((values, at))
    ends = np.r_[0, np.cumsum(np.bincount(at))]
    spread = {name: values[order[ends[k] + (np.arange(1, 10) * (ends[k + 1] - ends[k])) // 10]] for k, name in enumerate(names.tolist())}
    out = []
    for item in sides:
        key, ease = item["a"] * count + item["b"], 0.5 * (calm[item["a"]] + calm[item["b"]])
        out.append({**item, "jump": max(0.0, middle[key] - ease), "jumps": np.maximum(spread[key] - ease, 0.0)})
    return out


def _calmed(labels: np.ndarray, fill: list, whose: list, kin: list, plan: dict, lab: np.ndarray, amount: float):
    """抹平柔光（见 swatches.calmed）。返回并好的 (labels, fill, whose, kin)。"""
    area = np.bincount(labels.ravel(), minlength=len(fill)).astype(np.float64)
    into, color, lead = swatches.calmed(np.array(fill), area, np.array(whose), _pried(labels, _boundaries(labels, np.array(whose)), lab), amount, [item["kind"] == "fixed" for item in plan["things"]],
                                        [swatches.skinny(item["name"]) for item in plan["things"]])
    return into[labels], list(color), [whose[i] for i in lead], [kin[i] for i in lead]


def _gathered(labels: np.ndarray, fill: list, whose: list, kin: list, plan: dict, tones: int, book: dict | None, lab: np.ndarray | None = None, flat: float = 0.0):
    """认料、分档、并块（见 swatches.py）。返回并好的 (labels, fill, whose, kin, 每片用第几个色样, 色样的账)。"""
    names = [thing["name"] for thing in plan["things"]]
    area = np.bincount(labels.ravel(), minlength=len(fill)).astype(np.float64)
    color, thing = np.array(fill), np.array(whose)
    sides = _boundaries(labels, thing, [sorted(set(kin)).index(item) for item in kin])
    if lab is not None:
        sides = [{**item, "real": swatches.real(item, color, flat), "loose": swatches.loose(item, color, flat)} for item in _pried(labels, sides, lab)]
    swatch, notes = swatches.gather(color, area, thing, sides, names, tones, book, [item.get("of") for item in plan["things"]], [item["kind"] == "fixed" for item in plan["things"]])
    into = swatches.joined(swatch, thing, sides)
    size = np.bincount(into, area)
    mixed = np.stack([np.bincount(into, area * color[:, k]) for k in range(3)], axis=1) / size[:, None]
    lead = [int(np.flatnonzero(into == i)[area[into == i].argmax()]) for i in range(len(size))]
    return into[labels], list(mixed), thing[lead].tolist(), [kin[i] for i in lead], swatch[lead].tolist(), notes


def _redrawn(owner: np.ndarray, plan: dict, bold: float, cells: np.ndarray, lab: np.ndarray, evidence: np.ndarray):
    """每样东西的外形整条重画（见 silhouette.py）。返回 (每个像素归谁, 边清不清楚, 跟着挪过的三张图)。已经量准的、椭圆、细线不动。"""
    count = len(plan["things"])
    clear = np.clip(evidence / _SEEN, 0.0, 1.0)
    room = silhouette.rooms(np.bincount(owner.ravel(), minlength=count), owner.shape, bold)
    room[[thing["kind"] in ("ellipse", "line", "fixed") for thing in plan["things"]]] = 0.0
    new = _swept(silhouette.redraw(owner, np.arange(count), room, clear, lumpy=np.array([words.is_worn(thing["name"]) for thing in plan["things"]])))
    cells, lab, evidence, clear = silhouette.carried(new != owner, new, cells, lab, evidence, clear)
    return new, clear, (cells, lab, evidence)


def set_apart(designed: dict, source: dict, most: int, heavy: float = 0.0, fixed=(), dear=()) -> dict:
    """分色：照片里一样黑的毛衣、外套、钢琴，配完色是同一种黑，草稿却知道是三样东西。挨着的两样东西颜色太近时，
    把其中一样调亮或调暗一点，刚好看得出是两样就停。先动小的；照片里本来谁亮，还是谁亮。先借画面里已有的颜色，实在分不开才另调，
    整幅画不超过 most 种。heavy：大块的颜色更不肯动（占满画面的一块，调一点的代价再加这么多倍），不然纸底会为了衬出上面的东西变暗。
    fixed：不许动的（皮肤、窗口里用全图色样的）；dear：其中颜色也不外借的（皮肤）：沙子借了肤色，腿的边就没了。"""
    from stage3.edge_routing import lab_to_hex
    from stage3.focus import palette_shares

    area = np.asarray(designed["area"], np.float64)
    own, thing = np.asarray(source["fill"], np.float64), np.asarray(source["thing"])
    alive = [r for r in np.argsort(area, kind="stable").tolist() if area[r] > 0]
    share_of = area / area.sum()
    gathered = any("meet" in item for item in source["extraction"]["boundaries"])  # 对着色样分色
    # 颜色一览：前面的是配色给的，后面的是这里新调的；now 每片用第几种
    names = list(dict.fromkeys(designed["hex"][r] for r in alive))
    colors = [np.asarray(designed["fill"], np.float64)[next(r for r in alive if designed["hex"][r] == name)] for name in names]
    now = np.zeros(len(area), np.int64)
    now[alive] = [names.index(designed["hex"][r]) for r in alive]
    base = np.array([colors[k] for k in now])
    # 配色凑种数时会把小块并到色味不同的颜色上（灰的头发并成粉的）：这样的不认，照它自己的颜色来
    turned = np.hypot(*(base - own)[:, 1:].T) > _TURNED
    base[turned] = own[turned]
    near: dict[int, list[tuple[int, float, float]]] = {r: [] for r in alive}
    around = np.zeros(len(area))
    for item in source["extraction"]["boundaries"]:
        around[item["a"]] += item["length"]
        around[item["b"]] += item["length"]
    for item in source["extraction"]["boundaries"]:
        a, b = item["a"], item["b"]
        # 两样东西之间的边占小的那片周长多少；一样东西里面的只管明暗次序。色样的（swatches.board）已经一片一片算好加起来了
        meet, kin = (item["meet"], min(1.0, item["kin"])) if gathered else (0.0, 1.0) if thing[a] == thing[b] else (math.sqrt(item["length"] / max(min(around[a], around[b]), 1.0)), 0.0)
        near[a].append((b, meet, kin))
        near[b].append((a, meet, kin))
    free = [r for r in alive if r not in fixed]
    kept = {int(now[r]) for r in alive if r in dear}
    # 大块最多挪多远：占画面一成多的墙、天空，借也只借几乎一样的
    big = {r: min(1.0, share_of[r] / _WALL) if gathered else 0.0 for r in alive}
    dark = swatches.dim(own[:, 0]) if gathered else np.ones(len(own))
    far, hush = {r: _FAR * (1.0 - (1.0 - _FIRM) * big[r]) for r in alive}, {r: _SAME_TINT * dark[r] * (1.0 - (1.0 - _HUSH) * big[r]) for r in alive}

    def cost(r: int, color: np.ndarray) -> float:
        """这一片用这种颜色：没分开的、明暗颠倒的，加上离它该有的颜色（配好的，或者照片上的）多远。"""
        total = _STRAY * (1.0 + heavy * share_of[r]) * min(math.hypot(off[0], _TINTED / dark[r] * float(np.hypot(off[1], off[2]))) for off in (color - base[r], color - own[r]))
        for s, share, kin in near[r]:
            other, step = colors[now[s]], own[r, 0] - own[s, 0]
            if kin > 0 and abs(step) > (_ORDER if gathered else 0.01):
                total += 2.0 * kin * max(0.0, 1.0 - math.copysign(1.0, step) * (color[0] - other[0]) / _ORDER)
            if share > 0:
                total += _MEET * share * max(0.0, 1.0 - float(np.linalg.norm(color - other)) / _APART)
                if abs(step) > 0.02 and step * (color[0] - other[0]) < 0:
                    total += 0.5 * share
        return total

    def borrow() -> None:
        """能用现成的颜色分开的先分开，换到不能再好。"""
        for _ in range(4):
            moved = False
            for r in free:
                able = [k for k in range(len(colors)) if k == now[r] or k not in kept and (turned[r] or any(np.linalg.norm(colors[k] - want) <= far[r] and np.hypot(*(colors[k] - want)[1:]) <= hush[r]
                                                                                         for want in (base[r], own[r])))]
                k = min(able, key=lambda k: (cost(r, colors[k]), k))
                if cost(r, colors[k]) < cost(r, colors[now[r]]) - 1e-9:
                    now[r], moved = k, True
            if not moved:
                return

    borrow()
    while len(np.unique(now[alive])) < most:
        # 还分不开的，另调一种颜色：一次只加最划算的那一种，不为凑数去动别处的颜色
        best = (_WORTH, None, None)
        for r in free:
            before = cost(r, colors[now[r]])
            if before < best[0]:
                continue
            # 先试照片上自己的颜色：小小的嘴唇配色时常被并成肤色，用回原来的就分开了
            for start, lift in ((own[r], 0.0), *((base[r], lift) for lift in _LIFTS if abs(lift) <= far[r])):
                light = float(np.clip(start[0] + lift, 0.08, 0.985))
                fresh = np.array([light, *(start[1:] * (light / max(start[0], 0.05)) ** 0.5)])
                gain = before - cost(r, fresh)
                if gain > best[0] + 1e-9:
                    best = (gain, r, fresh)
        if best[1] is None:
            break
        colors.append(best[2])
        now[best[1]] = len(colors) - 1
        borrow()
    fill = np.asarray(designed["fill"], np.float64).copy()
    hexes = list(designed["hex"])
    for r in alive:
        fill[r] = colors[now[r]]
        hexes[r] = names[now[r]] if now[r] < len(names) else lab_to_hex(colors[now[r]])
    return {**designed, "fill": fill.astype(np.float32), "chroma": np.hypot(fill[:, 1], fill[:, 2]).astype(np.float32), "hex": hexes,
            "palette": palette_shares(hexes, area)}


def lumpy(partition: dict, plan: dict) -> set[int]:
    """哪些区域是衣服、身体的主要一块：形状再圆也不画成正圆（见 ovals.find）。"""
    thing = np.asarray(partition["thing"])
    area = np.bincount(np.asarray(partition["labels"]).ravel(), minlength=len(thing)).astype(np.float64)
    whole = np.bincount(thing, area, len(plan["things"]))
    return {r for r, k in enumerate(thing.tolist()) if area[r] > 0.5 * whole[k] and words.is_worn(plan["things"][k]["name"])}


def layered(shapes: list[dict], partition: dict, plan: dict, name: str = "") -> list[dict]:
    """每个色块记上它属于哪样东西（SVG 里一样东西一个图层）。name：放大的那几处另起一组图层，名字前面加上它。"""
    names, thing = layer_names(plan), np.asarray(partition["thing"])
    return [{**shape, "layer": name + names[int(thing[shape["region"]])]} for shape in shapes]


def _pieces(thing: dict, mask: np.ndarray, lab: np.ndarray, source: np.ndarray, evidence: np.ndarray | None, long_side: int, blade: float, bold: float = 0.0, broad: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """这样东西里面怎么分：(从 1 起编号，外面是 0；每一片属于里面的哪一处，同一处的几片只差明暗；取颜色只看哪些像素，None = 都看)。"""
    from skimage.measure import label as label_parts

    if thing["fill"] == "shade":
        islands = int(label_parts(mask, connectivity=1).max())
        tones = shading.cut(lab[..., 0], mask, long_side, blade, islands + int(thing.get("tones", _TONES)) - 1)
        return tones, np.zeros(int(tones.max()) + 1, np.int64), None
    if thing["fill"] == "auto":
        plain = _sorted_out(mask, lab, source, evidence, long_side, blade, bold)
        if words.is_animal(thing["name"]):  # 花纹、眼睛正是要看的，不当成乱
            return (*plain, None)
        return masses.masses(mask, lab, long_side, broad, *plain) or (*plain, None)
    if thing["fill"] == "pattern":
        inner = np.where(mask, source, -1)
        parts = label_parts(inner, connectivity=1, background=-1)
        size = np.bincount(parts.ravel())
        keep = size >= _PATTERN * 0.75 * long_side * long_side
        keep[0] = False
        if keep.any():
            lost = mask & ~keep[parts]
            if lost.any():
                at = distance_transform_edt(~(mask & ~lost), return_distances=False, return_indices=True)
                parts = np.where(mask, parts[tuple(at)], 0)
            return parts, np.arange(int(parts.max()) + 1), None
    parts = label_parts(mask, connectivity=1)
    return parts, np.zeros(int(parts.max()) + 1, np.int64), None


def _sorted_out(mask: np.ndarray, lab: np.ndarray, source: np.ndarray, evidence: np.ndarray, long_side: int, blade: float, bold: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """auto（返回值同 _pieces）：已经知道这一片是同一样东西，里面含糊的分界（光影、布纹）都不算数，从最弱的并起，每并一次按两组整体重算；
    边缘清楚的（眼睛、扣子、草稿没写到的东西）留着。并起来的一组按大的受光面重切一两刀；零碎归给挨得最多的邻居。
    bold：轮廓重画的力度，大于 0 时里面也概括得狠一些，剩下的再按分量排座次（_thin_out）。"""
    from skimage.measure import label as label_parts

    parts = label_parts(np.where(mask, source, -1), connectivity=1, background=-1)
    count = int(parts.max()) + 1
    flat = parts.ravel()
    area = np.bincount(flat, minlength=count).astype(np.float64)
    color = np.stack([np.bincount(flat, lab[..., k].ravel(), count) for k in range(3)], axis=1)
    near: dict[int, dict[int, np.ndarray]] = {r: {} for r in range(1, count)}
    keys, sharp = [], []
    for at, to in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        a, b = parts[at], parts[to]
        edge = (a != b) & (a > 0) & (b > 0)
        keys.append(np.minimum(a[edge], b[edge]).astype(np.int64) * count + np.maximum(a[edge], b[edge]))
        sharp.append(np.maximum(evidence[at][edge], evidence[to][edge]))
    pairs, index, length = np.unique(np.concatenate(keys), return_inverse=True, return_counts=True)
    for key, n, total in zip(pairs.tolist(), length.tolist(), np.bincount(index.ravel(), np.concatenate(sharp), len(pairs)).tolist()):
        a, b = divmod(key, count)
        near[a][b] = near[b][a] = np.array([n, total])
    root = np.arange(count)
    least = _BIT * 0.75 * long_side * long_side
    more = min(bold, 1.0)  # 轮廓重画：里面也概括得狠一些
    vague, vague_tint = _INNER + (_BOLD_INNER - _INNER) * more, _INNER_TINT + (_BOLD_TINT - _INNER_TINT) * more

    def step(r: int, s: int) -> tuple[float, float]:
        p, q = color[r] / area[r], color[s] / area[s]
        tint = np.hypot(*(p[1:] / max(p[0], 0.12) - q[1:] / max(q[0], 0.12)))
        return near[r][s][1] / near[r][s][0] * math.sqrt(max(abs(p[0] - q[0]), 0.05) / 0.2), float(tint)

    def unite(keep: int, gone: int) -> None:
        area[keep] += area[gone]
        color[keep] += color[gone]
        root[root == gone] = keep
        for other, item in near.pop(gone).items():
            near[other].pop(gone, None)
            if other != keep:
                near[keep][other] = near[other][keep] = near[keep].get(other, 0.0) + item

    while True:
        best = None
        for r, around in near.items():
            for s in around:
                if r < s:
                    strength, tint = step(r, s)
                    if tint < vague_tint and strength < vague and (best is None or strength < best[0]):
                        best = (strength, r, s)
        if best is None:
            break
        unite(*best[1:])
    for r in sorted(near, key=lambda r: area[r]):  # 零碎：太小、又不扎眼的
        if r not in near or not near[r]:
            continue
        s = max(near[r], key=lambda s: near[r][s][0])
        loud = float(np.linalg.norm((color[r] / area[r] - color[s] / area[s]) * [1.0, 1.5, 1.5]))
        if area[r] < least and (loud < _LOUD or area[r] < 0.2 * least):
            unite(s, r)
    if more > 0:
        _thin_out(root, parts, near, area, color, lab, unite, more * _WEIGHT, long_side)
    group = root[parts]
    out = np.zeros(mask.shape, np.int32)
    spots = [0]
    for r in np.unique(group[mask]).tolist():
        where = group == r
        members = np.flatnonzero(root[1:] == r) + 1
        size = np.bincount(flat, minlength=count)[members]
        # 一整块底色加零星几处的，本来就是插画的样子，不切；几块势均力敌的才按受光面重切（同 shading.py）
        cut = shading.cut(lab[..., 0], where, long_side, blade, int(label_parts(where, connectivity=1).max()) + _TONES - 1) \
            if len(members) > 1 and size.max() < 0.8 * size.sum() else label_parts(where, connectivity=1)
        out[where] = (cut + len(spots) - 1)[where]
        spots += [r] * int(cut.max())
    return out, np.array(spots)


def _thin_out(root, parts, near, area, color, lab, unite, least: float, long_side: int) -> None:
    """里面的块按分量排座次：分量 = 大小 × 和最像的邻居差多少，细条的大小打折。分量最轻的先并给最像的邻居，直到剩下的都够分量。"""
    whole = math.sqrt(0.75) * long_side
    boxes = find_objects(parts)
    deep: dict[int, float] = {}

    def wide(r: int) -> tuple[float, np.ndarray | None]:
        """这一块看上去有多大（细条打折），和贴着外形的一面外头是什么颜色（没怎么贴着外形的是 None）。"""
        if r not in deep:
            spans = [boxes[m - 1] for m in np.flatnonzero(root == r) if m > 0]
            y0, y1 = min(s[0].start for s in spans), max(s[0].stop for s in spans)
            x0, x1 = min(s[1].start for s in spans), max(s[1].stop for s in spans)
            view = np.pad(parts, 1, constant_values=-1)[y0 : y1 + 2, x0 : x1 + 2]
            here = (view > 0) & (root[np.maximum(view, 0)] == r)
            thick = 2.0 * float(cv2.distanceTransform(here.astype(np.uint8), cv2.DIST_L2, 5).max())
            around = cv2.dilate(here.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            edge, rim = np.count_nonzero(around & ~here), around & (view == 0)
            side = math.sqrt(area[r])
            size, beyond = math.sqrt(side * min(thick, side)), None
            if np.count_nonzero(rim) > _RIM_SHARE * edge:
                size *= _RIM_WORTH if thick < _RIM_THIN * long_side else 1.0
                ys, xs = np.nonzero(rim)
                beyond = np.median(lab[ys + y0 - 1, xs + x0 - 1], axis=0)
            deep[r] = size, beyond
        return deep[r]

    def weight(r: int) -> tuple[float, int]:
        mine = color[r] / area[r]
        apart, s = min(((float(np.linalg.norm((mine - color[s] / area[s]) * [1.0, 1.5, 1.5])), s) for s in near[r]), default=(math.inf, -1))
        if s < 0:
            return math.inf, s
        size, beyond = wide(r)
        if beyond is not None:  # 里外两种颜色掺出来的一条：是照片上的虚边
            inside = max((s for s in near[r]), key=lambda s: near[r][s][0])
            base = color[inside] / area[inside]
            step = beyond - base
            t = float((mine - base) @ step) / max(float(step @ step), 1e-9)
            if 0.12 < t < 0.88 and float(np.linalg.norm(mine - base - t * step)) < _BLEND:
                size *= _RIM_WORTH
        other = color[s] / area[s]
        tint = float(np.hypot(*(mine[1:] / max(mine[0], 0.12) - other[1:] / max(other[0], 0.12))))
        worth = max(_MATE_WORTH if apart >= _MATE_LOUD and r in alike else 1.0, _HUED_WORTH if tint >= _HUED else 1.0)
        return apart * size / whole * worth, s

    names = np.array(list(near), np.int64)
    tone = color[names] / area[names, None]
    same = (np.abs(tone[:, None, 0] - tone[None, :, 0]) < 0.18) & (np.hypot(*(tone[:, None, 1:] - tone[None, :, 1:]).transpose(2, 0, 1)) < 0.045)
    same &= np.abs(np.log(area[names][:, None] / area[names][None])) < math.log(4.0)
    alike = set(names[(same.sum(axis=1) >= _MATES)].tolist())
    most = _LARGE * whole * whole
    seats = {r: weight(r) for r in near}
    while len(near) > 1:
        r = min((r for r in seats if area[r] < most), key=lambda item: seats[item][0], default=None)
        if r is None or seats[r][0] >= least:
            break
        s = seats[r][1]
        keep, gone = (s, r) if area[s] >= area[r] else (r, s)
        unite(keep, gone)
        seats.pop(gone)
        deep.pop(keep, None)
        for other in (keep, *near[keep]):
            seats[other] = weight(other)


def _colors(thing: dict, mask: np.ndarray, pieces: np.ndarray, lab: np.ndarray, box, pure: np.ndarray | None = None) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """每一片（编号、在哪）用什么颜色。贴着轮廓的一圈掺了旁边的颜色，不算。pure：只看这些像素（概括成的大块里，占多数的那种颜色）。"""
    inner = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    solid = inner > min(2.5, 0.5 * float(inner.max()))
    hint, view = _hint(thing["color"]), lab[box]
    out = []
    many = int(pieces.max()) > 1
    for part in range(1, int(pieces.max()) + 1):
        where = pieces == part
        if not where.any():
            continue
        use = where & solid if np.count_nonzero(where & solid) >= 12 else where
        if pure is not None and np.count_nonzero(use & pure) >= 12:
            use = use & pure
        if thing["fill"] in ("pattern", "auto") and many:
            out.append((part, where, np.median(view[use], axis=0).astype(np.float64)))
            continue
        color, far = _pick(view[use].astype(np.float64), hint, thing["fill"] == "shade")
        if hint is not None and far > _TRUST:
            color = hint.copy()
        out.append((part, where, color))
    return out


def _boundaries(labels: np.ndarray, whose: np.ndarray, kin=None) -> list[dict]:
    """相邻的每对片。同一处的几片（kin 相同；不给就是同一样东西）之间是明暗；两样东西之间是轮廓；一样东西里边缘清楚的两处
    （衣服上的口袋、背景里草稿没写到的星星）也是轮廓，只是没那么肯定。"""
    count = len(whose)
    kin = whose if kin is None else np.asarray(kin)
    keys = []
    for at, to in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        a, b = labels[at], labels[to]
        m = a != b
        keys.append(np.minimum(a[m], b[m]) * count + np.maximum(a[m], b[m]))
    pairs, pixels = np.unique(np.concatenate(keys), return_counts=True)
    out = []
    for key, n in zip(pairs.tolist(), pixels.tolist()):
        a, b = divmod(key, count)
        apart = 0.95 if whose[a] != whose[b] else 0.05 if kin[a] == kin[b] else _INSIDE
        out.append({"a": a, "b": b, "type": "shadow" if apart == 0.05 else "material", "length": float(n), "lined": False, "edge_px": float(n),
                    "supported_px": float(n), "support": 1.0, "apart": apart, "apart_px": apart * n})
    return out

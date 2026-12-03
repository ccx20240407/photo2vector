"""SVG 几何解析：把填充色块和描边拆成线段（直线、三次曲线、椭圆弧），供风格指标用。

只解析几何属性和常见的绘制属性（fill / stroke / opacity），不解析 <style> 样式表、<use> 引用和 transform。
坐标统一换算到画布像素（viewBox → canvas 的等比缩放）。
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

import numpy as np

from metrics.render import STROKE_LAYER_PREFIXES

GEOMETRY = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"}
SKIP = {"defs", "clipPath", "mask", "symbol", "marker", "pattern", "style", "title", "desc", "metadata",
        "linearGradient", "radialGradient", "filter"}
INHERIT = ("fill", "stroke", "stroke-width", "fill-opacity", "stroke-opacity")

_TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_ARITY = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


# ---------- 元素遍历 ----------


def elements(svg_text: str, canvas: tuple[float, float] | None = None) -> tuple[list[dict], float, tuple[float, float]]:
    """返回 (可见几何元素列表, viewBox→画布缩放, 画布尺寸)。每个元素带继承后的绘制属性和所在图层。"""
    root = ET.fromstring(svg_text)
    vb = _viewbox(root)
    if canvas is None:
        canvas = vb
    scale = 0.5 * (canvas[0] / max(vb[0], 1e-9) + canvas[1] / max(vb[1], 1e-9))
    out: list[dict] = []
    state = {"fill": "black", "stroke": "none", "stroke-width": "1", "fill-opacity": "1", "stroke-opacity": "1",
             "opacity": 1.0, "stroke_layer": False, "envelope": False, "transform": False}
    _walk(root, state, out)
    return out, scale, (float(canvas[0]), float(canvas[1]))


def _walk(node, inherited: dict, out: list[dict]) -> None:
    if not isinstance(node.tag, str):
        return
    tag = _local(node.tag)
    style = _style(node)
    if style.get("display") == "none" or style.get("visibility") == "hidden" or tag in SKIP:
        return
    state = dict(inherited)
    for key in INHERIT:
        if key in style:
            state[key] = style[key]
    state["opacity"] = inherited["opacity"] * _num(style.get("opacity"), 1.0)
    if "transform" in node.attrib:
        state["transform"] = True
    node_id = node.attrib.get("id", "")
    if tag == "g" and node_id.startswith(STROKE_LAYER_PREFIXES):
        state["stroke_layer"] = True
        state["envelope"] = node_id.startswith("tapered-envelopes")
    if tag in GEOMETRY:
        out.append({"tag": tag, "node": node, **state})
        return
    for child in node:
        _walk(child, state, out)


def is_filled(el: dict) -> bool:
    return _paint(el["fill"]) and el["tag"] not in {"line", "polyline"}


def is_stroked(el: dict) -> bool:
    return _paint(el["stroke"]) and _num(el.get("stroke-width"), 1.0) > 0


def is_ground(el: dict, vb_canvas: tuple[float, float], scale: float) -> bool:
    """铺满画布的矩形视作托底（与 svgstats 相同的判定）。"""
    node = el["node"]
    if el["tag"] != "rect" or el["transform"]:
        return False
    x, y = _num(node.attrib.get("x"), 0.0), _num(node.attrib.get("y"), 0.0)
    w, h = _num(node.attrib.get("width"), 0.0), _num(node.attrib.get("height"), 0.0)
    return x <= 0.5 and y <= 0.5 and w * scale >= vb_canvas[0] - 0.5 * scale and h * scale >= vb_canvas[1] - 0.5 * scale


# ---------- 线段 ----------
# 线段元组：("L", p0, p1) / ("C", p0, c1, c2, p1) / ("E", p0, p1, cx, cy, rx, ry, phi, t1, dt)


def subpaths(el: dict, scale: float) -> list[dict]:
    """元素 → [{"segs": [...], "closed": bool}]，坐标乘以 scale。"""
    node, tag = el["node"], el["tag"]
    a = node.attrib
    if tag == "path":
        subs = parse_path(a.get("d", ""))
    elif tag in {"polygon", "polyline"}:
        vals = [float(v) for v in _NUM.findall(a.get("points", ""))]
        pts = [np.array(vals[i : i + 2]) for i in range(0, len(vals) - 1, 2)]
        segs = [("L", pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        if tag == "polygon" and len(pts) > 2:
            segs.append(("L", pts[-1], pts[0]))
        subs = [{"segs": segs, "closed": tag == "polygon"}] if segs else []
    elif tag == "line":
        p0 = np.array([_num(a.get("x1"), 0.0), _num(a.get("y1"), 0.0)])
        p1 = np.array([_num(a.get("x2"), 0.0), _num(a.get("y2"), 0.0)])
        subs = [{"segs": [("L", p0, p1)], "closed": False}]
    elif tag == "rect":
        subs = [_rect(a)]
    elif tag in {"circle", "ellipse"}:
        cx, cy = _num(a.get("cx"), 0.0), _num(a.get("cy"), 0.0)
        if tag == "circle":
            rx = ry = _num(a.get("r"), 0.0)
        else:
            rx, ry = _num(a.get("rx"), 0.0), _num(a.get("ry"), 0.0)
        p = np.array([cx + rx, cy])
        subs = [{"segs": [("E", p, p, cx, cy, rx, ry, 0.0, 0.0, 2 * math.pi)], "closed": True}] if rx > 0 and ry > 0 else []
    else:
        subs = []
    if scale != 1.0:
        subs = [{"segs": [_scale_seg(s, scale) for s in sub["segs"]], "closed": sub["closed"]} for sub in subs]
    return subs


def _rect(a) -> dict:
    x, y = _num(a.get("x"), 0.0), _num(a.get("y"), 0.0)
    w, h = _num(a.get("width"), 0.0), _num(a.get("height"), 0.0)
    rx = _num(a.get("rx"), -1.0)
    ry = _num(a.get("ry"), -1.0)
    if rx < 0 and ry < 0:
        rx = ry = 0.0
    elif rx < 0:
        rx = ry
    elif ry < 0:
        ry = rx
    rx, ry = min(rx, w / 2), min(ry, h / 2)
    P = lambda u, v: np.array([u, v], float)  # noqa: E731
    if rx <= 0 or ry <= 0:
        pts = [P(x, y), P(x + w, y), P(x + w, y + h), P(x, y + h)]
        return {"segs": [("L", pts[i], pts[(i + 1) % 4]) for i in range(4)], "closed": True}
    hp = math.pi / 2
    segs = [
        ("L", P(x + rx, y), P(x + w - rx, y)),
        ("E", P(x + w - rx, y), P(x + w, y + ry), x + w - rx, y + ry, rx, ry, 0.0, -hp, hp),
        ("L", P(x + w, y + ry), P(x + w, y + h - ry)),
        ("E", P(x + w, y + h - ry), P(x + w - rx, y + h), x + w - rx, y + h - ry, rx, ry, 0.0, 0.0, hp),
        ("L", P(x + w - rx, y + h), P(x + rx, y + h)),
        ("E", P(x + rx, y + h), P(x, y + h - ry), x + rx, y + h - ry, rx, ry, 0.0, hp, hp),
        ("L", P(x, y + h - ry), P(x, y + ry)),
        ("E", P(x, y + ry), P(x + rx, y), x + rx, y + ry, rx, ry, 0.0, math.pi, hp),
    ]
    return {"segs": [s for s in segs if s[0] != "L" or np.linalg.norm(s[2] - s[1]) > 1e-9], "closed": True}


def _scale_seg(seg, s: float):
    if seg[0] == "E":
        _k, p0, p1, cx, cy, rx, ry, phi, t1, dt = seg
        return ("E", p0 * s, p1 * s, cx * s, cy * s, rx * s, ry * s, phi, t1, dt)
    return (seg[0],) + tuple(p * s for p in seg[1:])


def parse_path(d: str) -> list[dict]:
    """SVG path d → 子路径列表（绝对坐标；Q/S/T 转成三次，A 转成中心参数椭圆弧）。"""
    tokens = _TOKEN.findall(d or "")
    subs: list[dict] = []
    cur = np.zeros(2)
    start = np.zeros(2)
    last_ctrl = None
    last_cmd = ""
    cmd = None
    i = 0
    segs: list = []

    def flush(closed: bool) -> None:
        nonlocal segs
        if segs:
            subs.append({"segs": segs, "closed": closed})
        segs = []

    while i < len(tokens):
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            if cmd in "Zz":
                if np.linalg.norm(cur - start) > 1e-9:
                    segs.append(("L", cur.copy(), start.copy()))
                flush(True)
                cur = start.copy()
                last_cmd = "Z"
                continue
        if cmd is None:
            break
        up = cmd.upper()
        n = _ARITY[up]
        args = tokens[i : i + n]
        if len(args) < n or any(t.isalpha() for t in args):
            break
        i += n
        v = [float(t) for t in args]
        rel = cmd.islower()
        base = cur if rel else np.zeros(2)
        if up == "M":
            flush(False)
            cur = base + np.array(v)
            start = cur.copy()
            cmd = "l" if rel else "L"
            last_cmd = "M"
            continue
        if up in "LHV":
            if up == "L":
                end = base + np.array(v)
            elif up == "H":
                end = np.array([(cur[0] if rel else 0.0) + v[0], cur[1]])
            else:
                end = np.array([cur[0], (cur[1] if rel else 0.0) + v[0]])
            if np.linalg.norm(end - cur) > 1e-9:
                segs.append(("L", cur.copy(), end))
            cur = end
            last_ctrl = None
        elif up in "CS":
            if up == "C":
                c1, c2, end = base + np.array(v[0:2]), base + np.array(v[2:4]), base + np.array(v[4:6])
            else:
                c1 = 2 * cur - last_ctrl if last_ctrl is not None and last_cmd in "CS" else cur.copy()
                c2, end = base + np.array(v[0:2]), base + np.array(v[2:4])
            segs.append(("C", cur.copy(), c1, c2, end))
            last_ctrl = c2
            cur = end
        elif up in "QT":
            if up == "Q":
                q, end = base + np.array(v[0:2]), base + np.array(v[2:4])
            else:
                q = 2 * cur - last_ctrl if last_ctrl is not None and last_cmd in "QT" else cur.copy()
                end = base + np.array(v[0:2])
            segs.append(("C", cur.copy(), cur + 2.0 / 3.0 * (q - cur), end + 2.0 / 3.0 * (q - end), end))
            last_ctrl = q
            cur = end
        elif up == "A":
            end = base + np.array(v[5:7])
            seg = _arc(cur, end, v[0], v[1], v[2], bool(v[3]), bool(v[4]))
            if seg is not None:
                segs.append(seg)
            cur = end
            last_ctrl = None
        last_cmd = up
    flush(False)
    return subs


def _arc(p0, p1, rx, ry, phi_deg, large, sweep):
    """SVG 端点参数 → 中心参数（SVG 规范 F.6.5）。退化时退回直线。"""
    if np.linalg.norm(p1 - p0) < 1e-9:
        return None
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-9 or ry < 1e-9:
        return ("L", p0.copy(), p1.copy())
    phi = math.radians(phi_deg % 360.0)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = (p0 - p1) / 2.0
    x1 = cp * dx + sp * dy
    y1 = -sp * dx + cp * dy
    lam = x1 * x1 / (rx * rx) + y1 * y1 / (ry * ry)
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    den = rx * rx * y1 * y1 + ry * ry * x1 * x1
    coef = math.sqrt(max(0.0, num / den)) if den > 0 else 0.0
    if large == sweep:
        coef = -coef
    cxp, cyp = coef * rx * y1 / ry, -coef * ry * x1 / rx
    mx, my = (p0 + p1) / 2.0
    cx, cy = cp * cxp - sp * cyp + mx, sp * cxp + cp * cyp + my

    def ang(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    t1 = ang(1.0, 0.0, (x1 - cxp) / rx, (y1 - cyp) / ry)
    dt = ang((x1 - cxp) / rx, (y1 - cyp) / ry, (-x1 - cxp) / rx, (-y1 - cyp) / ry)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi
    return ("E", p0.copy(), p1.copy(), cx, cy, rx, ry, phi, t1, dt)


# ---------- 采样与分类 ----------


def sample_seg(seg, step: float = 1.0) -> np.ndarray:
    """线段采样成点列（含两端）。"""
    kind = seg[0]
    if kind == "L":
        p0, p1 = seg[1], seg[2]
        n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / step)))
        t = np.linspace(0.0, 1.0, n + 1)[:, None]
        return p0 + (p1 - p0) * t
    if kind == "C":
        p0, c1, c2, p1 = seg[1:]
        hull = np.linalg.norm(c1 - p0) + np.linalg.norm(c2 - c1) + np.linalg.norm(p1 - c2)
        n = max(2, int(math.ceil(hull / step)))
        return bezier(seg, np.linspace(0.0, 1.0, n + 1))
    _k, p0, p1, cx, cy, rx, ry, phi, t1, dt = seg
    n = max(4, int(math.ceil(abs(dt) * max(rx, ry) / step)))
    return ellipse_points(seg, np.linspace(0.0, 1.0, n + 1))


def bezier(seg, t: np.ndarray) -> np.ndarray:
    p0, c1, c2, p1 = seg[1:]
    t = t[:, None]
    mt = 1.0 - t
    return mt**3 * p0 + 3 * mt * mt * t * c1 + 3 * mt * t * t * c2 + t**3 * p1


def ellipse_points(seg, u: np.ndarray) -> np.ndarray:
    _k, _p0, _p1, cx, cy, rx, ry, phi, t1, dt = seg
    th = t1 + dt * u
    cp, sp = math.cos(phi), math.sin(phi)
    x = rx * np.cos(th)
    y = ry * np.sin(th)
    return np.stack([cx + cp * x - sp * y, cy + sp * x + cp * y], axis=1)


def poly_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.hypot(*np.diff(pts, axis=0).T)))


def cubic_curvature(seg, n: int = 17) -> np.ndarray:
    """三次曲线在 n 个均匀参数上的有向曲率。"""
    p0, c1, c2, p1 = seg[1:]
    t = np.linspace(0.0, 1.0, n)[:, None]
    mt = 1.0 - t
    d1 = 3 * mt * mt * (c1 - p0) + 6 * mt * t * (c2 - c1) + 3 * t * t * (p1 - c2)
    d2 = 6 * mt * (c2 - 2 * c1 + p0) + 6 * t * (p1 - 2 * c2 + c1)
    speed = np.hypot(d1[:, 0], d1[:, 1])
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(speed > 1e-9, cross / np.maximum(speed, 1e-12) ** 3, np.nan)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _style(node) -> dict:
    keys = INHERIT + ("display", "visibility", "opacity")
    found = {k: node.attrib[k] for k in keys if k in node.attrib}
    for part in node.attrib.get("style", "").split(";"):
        if ":" in part:
            k, val = part.split(":", 1)
            found[k.strip().lower()] = val.strip()
    return found


def _paint(value: str | None) -> bool:
    return bool(value) and value.strip().lower() not in {"none", "transparent"}


def _num(value, fallback: float) -> float:
    try:
        return float(re.match(r"\s*([-+]?[0-9.eE+-]+)", str(value)).group(1))
    except (AttributeError, TypeError, ValueError):
        return fallback


def _viewbox(root) -> tuple[float, float]:
    box = root.attrib.get("viewBox")
    if box:
        parts = [float(item) for item in re.split(r"[\s,]+", box.strip()) if item]
        if len(parts) == 4:
            return parts[2], parts[3]
    return _num(root.attrib.get("width"), 1.0), _num(root.attrib.get("height"), 1.0)

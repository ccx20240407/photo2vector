"""SVG 复杂度：通用解析，不假设图层 id；认得我们自己的图层时再拆 bg / fg。"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

GEOMETRY = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"}
BG_GROUPS = {"bg-shapes"}
FG_PREFIX = "fg-"

_TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_ARITY = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}


def complexity(svg_text: str) -> dict:
    root = ET.fromstring(svg_text)
    canvas = _canvas(root)
    out = {
        "shape_count": 0,
        "shape_count_bg": 0,
        "shape_count_fg": 0,
        "shape_count_other": 0,
        "shape_anchors": 0,
        "stroke_paths": 0,
        "stroke_anchors": 0,
        "ground_rects": 0,
        "svg_bytes": len(svg_text.encode("utf-8")),
    }
    _walk(root, {"fill": "black", "stroke": "none", "stroke-width": "1"}, None, canvas, out)
    return out


def path_anchors(d: str) -> int:
    """锚点 = 各子路径的线段终点数；未闭合子路径再加起点，Z 用直线补边时也加起点。"""
    tokens = _TOKEN.findall(d or "")
    total = 0
    index = 0
    cmd = None
    cur = [0.0, 0.0]
    start = [0.0, 0.0]
    segments = 0
    open_sub = False

    def finish(closed: bool) -> int:
        if not open_sub:
            return 0
        if not closed:
            return segments + 1
        same = abs(cur[0] - start[0]) < 1e-6 and abs(cur[1] - start[1]) < 1e-6
        return segments + (0 if same else 1)

    while index < len(tokens):
        tok = tokens[index]
        if tok.isalpha():
            cmd = tok
            index += 1
            if cmd in "Zz":
                total += finish(True)
                segments = 0
                open_sub = False
                cur = list(start)
                continue
        if cmd is None:
            break
        upper = cmd.upper()
        arity = _ARITY[upper]
        args = tokens[index : index + arity]
        if len(args) < arity or any(item.isalpha() for item in args):
            break
        index += arity
        vals = [float(item) for item in args]
        rel = cmd.islower()
        if upper == "M":
            total += finish(False)
            x, y = vals
            cur = [cur[0] + x, cur[1] + y] if rel else [x, y]
            start = list(cur)
            segments = 0
            open_sub = True
            cmd = "l" if rel else "L"
            continue
        if not open_sub:
            start = list(cur)
            open_sub = True
        if upper == "H":
            cur = [cur[0] + vals[0] if rel else vals[0], cur[1]]
        elif upper == "V":
            cur = [cur[0], cur[1] + vals[0] if rel else vals[0]]
        else:
            x, y = vals[-2], vals[-1]
            cur = [cur[0] + x, cur[1] + y] if rel else [x, y]
        segments += 1
    total += finish(False)
    return total


def _walk(node, inherited: dict, group: str | None, canvas, out: dict) -> None:
    if not isinstance(node.tag, str):
        return
    tag = node.tag.rsplit("}", 1)[-1]
    style = _style(node)
    if style.get("display") == "none" or style.get("visibility") == "hidden":
        return
    if tag in {"defs", "clipPath", "mask", "symbol", "marker", "pattern", "style", "title", "desc", "metadata"}:
        return
    state = dict(inherited)
    for key in ("fill", "stroke", "stroke-width"):
        if key in style:
            state[key] = style[key]
    if tag == "g" and node.attrib.get("id"):
        node_id = node.attrib["id"]
        if node_id in BG_GROUPS:
            group = "bg"
        elif node_id.startswith(FG_PREFIX):
            group = "fg"
    if tag in GEOMETRY:
        _count(node, tag, state, group, canvas, out)
        return
    for child in node:
        _walk(child, state, group, canvas, out)


def _count(node, tag: str, state: dict, group: str | None, canvas, out: dict) -> None:
    filled = _paint(state["fill"]) and tag not in {"line", "polyline"}
    stroked = _paint(state["stroke"]) and _num(state.get("stroke-width"), 1.0) > 0
    anchors = _anchors(node, tag)
    if filled:
        if tag == "rect" and _is_ground(node, canvas):
            out["ground_rects"] += 1
        else:
            out["shape_count"] += 1
            out["shape_anchors"] += anchors
            key = {"bg": "shape_count_bg", "fg": "shape_count_fg"}.get(group or "", "shape_count_other")
            out[key] += 1
    if stroked:
        out["stroke_paths"] += 1
        out["stroke_anchors"] += anchors


def _anchors(node, tag: str) -> int:
    if tag == "path":
        return path_anchors(node.attrib.get("d", ""))
    if tag in {"rect", "circle", "ellipse"}:
        return 4
    if tag == "line":
        return 2
    pts = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", node.attrib.get("points", ""))
    return len(pts) // 2


def _style(node) -> dict:
    found = {key: node.attrib[key] for key in ("fill", "stroke", "stroke-width", "display", "visibility") if key in node.attrib}
    for part in node.attrib.get("style", "").split(";"):
        if ":" in part:
            key, value = part.split(":", 1)
            found[key.strip().lower()] = value.strip()
    return found


def _paint(value: str | None) -> bool:
    return bool(value) and value.strip().lower() not in {"none", "transparent"}


def _num(value, fallback: float) -> float:
    try:
        return float(re.match(r"\s*([-+]?[0-9.eE+-]+)", str(value)).group(1))
    except (AttributeError, TypeError, ValueError):
        return fallback


def _canvas(root) -> tuple[float, float] | None:
    box = root.attrib.get("viewBox")
    if box:
        parts = [float(item) for item in re.split(r"[\s,]+", box.strip()) if item]
        if len(parts) == 4:
            return parts[2], parts[3]
    width, height = root.attrib.get("width"), root.attrib.get("height")
    if width and height:
        return _num(width, 0.0), _num(height, 0.0)
    return None


def _is_ground(node, canvas) -> bool:
    """铺满整个画布的矩形视作托底，不计入色块数。"""
    if canvas is None or "transform" in node.attrib:
        return False
    x = _num(node.attrib.get("x"), 0.0)
    y = _num(node.attrib.get("y"), 0.0)
    w = _num(node.attrib.get("width"), 0.0)
    h = _num(node.attrib.get("height"), 0.0)
    return x <= 0.5 and y <= 0.5 and w >= canvas[0] - 0.5 and h >= canvas[1] - 0.5

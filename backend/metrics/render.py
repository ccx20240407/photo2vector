"""独立 SVG 栅格化（resvg），不经过我们自己的 paperstack.rasterize。

两种渲染：
- full：原样渲染导出的 SVG；
- shapes：去掉一切描边（stroke 置 none，id 以 strokes 开头的图层隐藏），只剩填充色块。
crisp=True 时关闭抗锯齿，用于找色块边界和描边像素。
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

import resvg_py

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

# 我们自己的描边图层；外部 SVG 没有这些 id 时只靠 stroke=none 去线。
STROKE_LAYER_PREFIXES = ("strokes", "tapered-envelopes")

_STYLE_STROKE = re.compile(r"(^|;)\s*stroke(-[a-z]+)?\s*:[^;]*", re.IGNORECASE)


def renderer_version() -> str:
    return f"resvg_py {resvg_py.__version__} (resvg {resvg_py.__resvg_version__})"


def svg_size(svg_text: str) -> tuple[int, int]:
    """SVG 自身画布尺寸：优先 width/height，其次 viewBox。"""
    root = ET.fromstring(svg_text)
    width = _length(root.attrib.get("width"))
    height = _length(root.attrib.get("height"))
    box = root.attrib.get("viewBox")
    if (width is None or height is None) and box:
        parts = [float(item) for item in re.split(r"[\s,]+", box.strip()) if item]
        if len(parts) == 4:
            if width is None and height is None:
                width, height = parts[2], parts[3]
            elif width is None:
                width = height * parts[2] / max(parts[3], 1e-9)
            else:
                height = width * parts[3] / max(parts[2], 1e-9)
    if width is None or height is None:
        raise ValueError("SVG 没有可用的 width/height/viewBox")
    return int(round(width)), int(round(height))


def render(svg_text: str, size: tuple[int, int] | None = None, *, crisp: bool = False) -> np.ndarray:
    """渲染为 HxWx3 uint8；透明处垫白底。size=(w, h) 为 None 时用 SVG 自身尺寸。"""
    kwargs = {"svg_string": svg_text, "skip_system_fonts": True, "background": "#ffffff"}
    if size is not None:
        kwargs["width"] = int(size[0])
        kwargs["height"] = int(size[1])
    if crisp:
        kwargs["shape_rendering"] = "crisp_edges"
    png = resvg_py.svg_to_bytes(**kwargs)
    rgb = np.array(Image.open(io.BytesIO(bytes(png))).convert("RGB"))
    if size is not None and (rgb.shape[1], rgb.shape[0]) != (int(size[0]), int(size[1])):
        rgb = np.array(Image.fromarray(rgb).resize((int(size[0]), int(size[1])), Image.Resampling.LANCZOS))
    return rgb


def shapes_only(svg_text: str) -> str:
    """去掉所有描边，只保留填充。不依赖图层 id，但会顺手隐藏我们自己的描边图层。"""
    root = ET.fromstring(svg_text)
    for node in root.iter():
        if not isinstance(node.tag, str):
            continue
        node_id = node.attrib.get("id", "")
        if _local(node.tag) == "g" and node_id.startswith(STROKE_LAYER_PREFIXES):
            node.set("display", "none")
        if "stroke" in node.attrib or _local(node.tag) in {"svg", "g"} or node.attrib.get("fill") == "none":
            node.set("stroke", "none")
        style = node.attrib.get("style")
        if style and "stroke" in style:
            node.set("style", _STYLE_STROKE.sub(r"\1", style).strip(" ;"))
    # 根节点设 stroke=none，未显式写 stroke 的子元素继承它
    root.set("stroke", "none")
    return ET.tostring(root, encoding="unicode")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _length(value: str | None) -> float | None:
    if not value:
        return None
    match = re.match(r"\s*([0-9.+-eE]+)\s*(px)?\s*$", value)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None

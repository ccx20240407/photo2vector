"""保真度指标：只吃原图、导出的 SVG、阶段一墨线和阶段二矢量路径，不碰阶段三内部结构。

不含任何神经网络；SVG 用独立渲染器 resvg 栅格化。
"""

from __future__ import annotations

import time

import numpy as np

from metrics import boundary, color, objects, render, strokes, style, svgstats

__all__ = ["score", "boundary", "color", "objects", "render", "strokes", "style", "svgstats"]


def score(
    image_rgb: np.ndarray,
    svg_text: str,
    *,
    canvas: tuple[int, int] | None = None,
    ink: np.ndarray | None = None,
    paths: list[dict] | None = None,
    previews: dict | None = None,
    things: dict | None = None,
) -> tuple[dict, dict]:
    """返回 (指标字典, 附带图像)。canvas=(w, h) 缺省时用 SVG 自身尺寸。

    ink：阶段一软墨线（任意分辨率，强度 0..1），用作边界参考；缺省时跳过边界覆盖。
    paths：阶段二 vector_data["paths"]（画布坐标）；缺省时跳过笔画连续性。
    previews：{"final": rgb, "shapes": rgb} 内部预览；缺省时跳过一致性。
    things：样张的物体图和手标对（metrics.objects.load）；缺省时跳过粘连指标。
    风格指标（style.*）总是计算；有墨线时假轮廓另把墨线当作边缘支持。
    """
    started = time.perf_counter()
    size = tuple(int(v) for v in (canvas or render.svg_size(svg_text)))
    shapes_svg = render.shapes_only(svg_text)
    full = render.render(svg_text, size)
    shapes = render.render(shapes_svg, size)

    reference = color.reference_rgb(image_rgb, size)
    ref_lab = color.to_lab(reference)
    de_full = color.delta_e(color.to_lab(full), ref_lab)
    de_shapes = color.delta_e(color.to_lab(shapes), ref_lab)
    _blob, blob_mask = color.largest_blob(de_full > color.BAD_DE, color.blob_radius(size))

    record: dict = {
        "canvas": [size[0], size[1]],
        "color": {"full": color.color_stats(de_full, size), "shapes": color.color_stats(de_shapes, size)},
        "complexity": svgstats.complexity(svg_text),
    }

    skel = None
    crisp_full = render.render(svg_text, size, crisp=True)
    crisp_shapes = render.render(shapes_svg, size, crisp=True)
    if ink is not None:
        skel = boundary.ink_skeleton(ink, size)
        fills = boundary.fill_boundaries(crisp_shapes)
        lines = boundary.stroke_pixels(crisp_full, crisp_shapes)
        tau = boundary.tolerance(size)
        record["boundary"] = {
            "tau": round(tau, 3),
            "all": boundary.recall_precision(skel, fills | lines, tau),
            "shapes": boundary.recall_precision(skel, fills, tau),
            "strokes": boundary.recall_precision(skel, lines, tau),
        }

    if things is not None:
        record["objects"] = objects.score(crisp_shapes, crisp_full, things)

    if paths is not None:
        record["strokes"] = strokes.stroke_stats(paths, size, skel)

    if previews:
        record["consistency"] = {}
        if previews.get("final") is not None:
            record["consistency"]["final"] = color.consistency(full, np.asarray(previews["final"]))
        if previews.get("shapes") is not None:
            record["consistency"]["shapes"] = color.consistency(shapes, np.asarray(previews["shapes"]))

    style_started = time.perf_counter()
    record["style"], style_art = style.style_metrics(svg_text, size, reference, crisp_shapes, crisp_full, full, skel)
    now = time.perf_counter()
    record["timings_ms"] = {"metrics": round((now - started) * 1000.0, 1), "style": round((now - style_started) * 1000.0, 1)}
    artefacts = {"heatmap": color.heatmap(reference, full, de_full, blob_mask), "full": full, "shapes": shapes, **style_art}
    return record, artefacts

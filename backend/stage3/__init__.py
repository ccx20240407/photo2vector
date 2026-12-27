"""阶段三 + 阶段四：主体分区、虚实分流、调色盘与叠纸矢量插画。"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict

import cv2
import numpy as np

from color_space import srgb_to_oklab
from stage3 import arcs as arc_geometry
from stage3 import autoselect, surface_gradient
from stage3 import detail as detail_layer
from stage3 import inks, redraw, shading
from stage3 import faces as face_layer
from stage3 import focus as focus_layer
from stage3 import objectmap, sketch, swatches
from stage3 import grade as grading
from stage3 import scheme
from stage3.edge_routing import dam_polylines, measure, select, stroke_hex
from stage3.focus import FOCUS_DEFAULTS, FOCUS_INTS, FOCUS_RANGES
from stage3.material import MT_DEFAULTS
from stage3.material import build as build_material
from stage3.outline import LINE_COLORS, LINE_MODES, OUTLINE_DEFAULTS, OUTLINE_RANGES
from stage3.outline import build as build_outline
from stage3.palette import PAL_DEFAULTS, PAL_INTS, PAL_MODES, PAL_RANGES, SHADE_MODES
from stage3.palette import design as design_palette
from stage3.palette import key as palette_key
from stage3.paperstack import assemble, build_shapes, rasterize
from stage3.rd_partition import RD_DEFAULTS
from stage3.rd_partition import build as build_rd
from stage3.recursive_ucm import build as build_legacy
from stage3.saliency import compute as compute_saliency
from stage3.scene import SCENE_VERSION, check_scene, load_scene, save_scene  # noqa: F401
from stage3.detail import DT_INTS, DT_RANGES
from stage3.linecells import LC_RANGES
from stage3.texture import TX_RANGES
from stage3 import tone as tone_curve
from stage3.tone import TN_DEFAULTS, TN_RANGES
from stage3.tidy import TIDY_DEFAULTS, TIDY_INTS, TIDY_RANGES
from stage3.tidy import key as tidy_key
from stage3.tidy import support_for
from stage3.tonesplit import ILLUSTRATION_PRESETS, ILLUSTRATION_TONE_VERSION, TS_DEFAULTS, TS_INTS, TS_RANGES
from stage3.tonesplit import build as build_tone
from stage3.tidy import tidy as tidy_partition

DEFAULTS = {
    "palette_k": 14,
    "bg_simplify": 0.095,
    "fg_detail": 0.032,
    "shape_fit_tol": 2.8,
    "solid_line_gate": 0.28,
    "line_color_mode": "colored",
    "show_bg_shapes": True,
    "show_fg_shapes": True,
    "show_strokes": True,
    "dust_scale": 1.0,
    "albedo_group": 0.40,
    "shade_threshold": 0.13,
    # 分块后端："material" 固有色分区 + 阴影块；"tone" 色调分离分区（细分色阶的格子按颜色差合并，见 stage3/tonesplit.py）；
    # "auto" 按图在 material 和 tone 之间选（两个连续统计量的得分，见 stage3/autoselect.py）；"rd" 率失真合并；"legacy" 旧的主体分区 + 定额合并。
    "partition_mode": "rd",
    # 色块几何："arcs" 共享边界弧（每段边界只拟合一次）；"stack" 旧的逐区域描轮廓叠纸。
    "geometry_mode": "arcs",
    # 勾线插画中可用的连续照明渐变组数。默认使用纯色填充。
    "gradients": 0,
    # 几何规整（只在 geometry_mode="arcs" 时起作用）：概括尺度，长边 1024 时的像素；0 = 不规整，与规整前逐位相同
    "geo_scale": 5.0,
    # 全局对齐：近水平、近竖直、近平行的长直线对齐
    "geo_align": True,
    "geo_curved": False,
    # 轮廓拟合用哪一套：0 = 逐段接弧（regularize.py）；1 = 先搭骨架再判角（S-1，contour.py）：直的画直，尖角留住
    "geo_fit": 0,
    # 新拟合的偏离容差占概括尺度的比例：越大，直线和弧越敢离开原来的边界，形状越简单
    "geo_ease": 0.8,
    # 按证据整理边界（D-3′，只在 geometry_mode="arcs" 时起作用）：没有真实边缘支持的边界大胆概括，参数见 stage3/tidy.py；
    # tidy_scale=0（默认）关闭，输出与之前逐位相同
    **TIDY_DEFAULTS,
    **RD_DEFAULTS,
    **MT_DEFAULTS,
    # 色调分离分区（T-1、T-2，只在 partition_mode="tone" 或 auto 选中 tone 时起作用），参数见 stage3/tonesplit.py
    **TS_DEFAULTS,
    # 分析用的影调校正（P-2，只在 material 分区时起作用）：暗调的图先拉开暗部再找形状，颜色仍取原图；
    # tn_strength=0（默认）关闭，与之前逐位相同。参数见 stage3/tone.py
    **TN_DEFAULTS,
    # 配色（D-2）："design" 按色系 × 明度档重新配色，参数见 stage3/palette.py；"off"（默认）原样用分区的颜色。
    **PAL_DEFAULTS,
    # 描线（D-4）："strokes" 阶段二笔画（默认，旧行为）；"outline" 轮廓线取共享弧，参数见 stage3/outline.py
    **OUTLINE_DEFAULTS,
    # 细节层（F-1）画到第几层：0 只画基础色块，1 加细节，2 再加细节的细节；去掉的细节露出父区域的颜色，不必重新提取
    "detail_level": 2,
    # 重点区域（F-3）画不画：场景里带了局部放大的窗口（见 stage3/focus.py、backend/closeup.py）时，1 = 画（默认），0 = 只画全图；
    # 场景里没有窗口时不起作用，输出与之前逐位相同
    **FOCUS_DEFAULTS,
    # 重绘概括（S-2，见 stage3/redraw.py）：以分区为底稿再合并成大块；gen_level=0（默认）关闭，与之前逐位相同
    **redraw.GEN_DEFAULTS,
    **shading.SHADE_DEFAULTS,
    # 照参考图画（S-8，见 stage3/inks.py）：只用参考图的几种墨、按它的配比和明暗反差派色，直刀还是弧刀、描不描线也跟着它；空 = 不用
    **inks.INK_DEFAULTS,
    # 调色（S-3b，见 stage3/grade.py）：最后一步，只换颜色不改形状；grade_vivid=0 且 grade_ref 为空（默认）关闭，与之前逐位相同
    **grading.GRADE_DEFAULTS,
    # 重新配色（S-15，见 stage3/scheme.py）：分好块之后、画轮廓之前，把整幅画的颜色和明暗重新设计一遍；开了就不再提纯。0（默认）关闭，与之前逐位相同
    **scheme.SCHEME_DEFAULTS,
    # 可选照片细节档：用轻度保边的原图分出较多的真实色面。
    "photo_detail": 0,
    # 分物体（可选，研究分支）：调用方另给一张物体标签图时才起作用；全部为 0 / 1.0（默认）时与没有这些参数逐位相同。
    # objects=1 是总开关，把 ob_* 换成 _OBJECTS 的推荐值；参数见 stage3/objectmap.py
    **objectmap.OB_DEFAULTS,
    # 自动画脸（可选，研究分支）：场景里带了找到的脸（scene["faces"]，见 backend/closeup.py）时才起作用；0（默认）与没有这个参数逐位相同
    **face_layer.FACE_DEFAULTS,
    # 照草稿画（S-9，可选，研究分支，见 stage3/sketch.py）：场景里带了草稿（scene["sketch"]）时才起作用；0（默认）与没有这个参数逐位相同
    **sketch.SKETCH_DEFAULTS,
    # 预设：成套的参数，见 PRESETS；显式给出的参数优先于预设。
    "preset": "faithful",
}

# faithful：忠于照片的色块（当前默认）。illustration：色调分离分区 + 配色设计 + 共享弧描线，扁平插画（勾线平涂）的整套配置。
# flat：无线平涂。提取层与 illustration 完全相同（同一份场景可以在它们之间直接重画），绘制层不描线。
# poster：概括平涂。以无线平涂为底稿再画一遍（S-1、S-2）：合并成大块、每样东西少档明暗（redraw.py），轮廓按直线、尖角、长弧重画
# （contour.py）。只改绘制层，提取完全相同。
# T-4 起两个预设用色调分离分区（15 张样张色差都优于固有色分区）；固有色分区和按图自动选择（auto）仍可手动选。
SHADE = 0.8  # 重切明暗的程度：插画预设的默认；照参考图画时至少这么多
_ILLUSTRATION = {"partition_mode": "tone", "palette_mode": "design", "line_mode": "outline", "line_color": "auto",
                 # 色调分离的细区域最多 175 块（合并按代价，主体、压线的难并）：最碎的几张（潮玩的迷彩、沙发、豹头骨）先在提取时收一些
                 "ts_max_regions": 175, "geo_curved": True,
                 "ts_barrier": 0.012,
                 # 综合线索（C-1）：判断相邻两块是不是同一样东西时，除了颜色还看色相、纹理、线稿、边界（stage3/cues.py）。
                 # 有把握是两样东西的，合并时色差最多加 0.08，配色时不许配成同色
                 "ts_cue_apart": 0.08, "pal_apart": 0.45,
                 # 光滑轮廓（F-2）：标签图上保面积的阈值动力学抹平锯齿（tidy_scale 是「多光滑」的滑杆），
                 # 规整尺度 6、细结构保护放宽；无支持的边界再放宽规整（D-3′），隐藏段拉直
                 "tidy_scale": 4.0, "geo_scale": 6.0, "tidy_fit_thin": 1.2, "tidy_boost": 0.8, "tidy_hidden": 1,
                 # 两轮提取（F-1）：固有色分区之后再提一层细节（含细节里的细节），参数见 stage3/detail.py
                 "dt_levels": 2,
                 # 分析用的影调校正（P-2）：明度中位数低于 0.40 的图按明度分布拉开有轮廓的暗部再分区、找细节，颜色取原图
                 "tn_strength": 1.0,
                 # 线稿闭合分区（E-7）：被线稿围住的区域即使颜色相近也切开，参数见 stage3/linecells.py
                 "lc_ball": 14.0,
                 # 总色数低于 24：大色块最多 18 种，细节另开的最多再加 5 种
                 "pal_colors": 18, "pal_detail_colors": 5,
                 # 平滑处并色（T-3，绘制层）：缓渐变上没有真实边缘的色带、小杂斑并成一块，参数见 stage3/palette.py 的 fuse；
                 # 只对记了边缘支持的分区（色调分离）起作用。0.09（T-4，看图定）：0.07、0.085 时蓝砖、潮玩的块数过不了门槛，
                 # 0.095 起海滩出现大块坏色、霓虹跑车的色差多 4 个百分点
                 "pal_fuse": 0.09,
                 # 纹理区的分界与碎块（T-4，绘制层）：厚涂的笔触、碎石里的小块不单独画，见 stage3/palette.py 的 pal_tex
                 "pal_tex": 1.0,
                 # 调色（S-3b）：照片取平均的颜色发闷，最后统一提纯一点；0 = 照片原来的颜色
                 "grade_vivid": 0.7,
                 # 形状整理（S-5）：不并块，只整理边——圆的画圆、直的画直、尖角留住（contour.py、ovals.py），
                 # 去夹层、抹顺没有真实边缘的明暗交界（redraw.neaten）
                 "geo_fit": 1, "geo_ease": 0.85, "gen_neat": 1,
                 # 收碎斑（S-6）：卷发、格子布、石头被纹理切成的迷彩似的碎块收成大块，别处不动（redraw._settle）
                 "gen_spots": 0.8,
                 # 重切明暗（S-7）：同一样东西里没有清楚边缘的明暗块丢掉，按大的受光面重切一两刀（stage3/shading.py）
                 "gen_shade": SHADE}
_FLAT = {**_ILLUSTRATION, "line_mode": "strokes", "line_color_mode": "none"}
# 块大、颜色少，色味一偏就很显眼：配色多一条色味界限；暗的、灰的颜色照原样，不往彩色提
_POSTER = {**_FLAT, "gen_level": 0.35, "geo_ease": 0.8, "pal_tint": 0.03, "pal_chroma_floor": 0.02, "tidy_rim": 1.5}
PRESETS = {
    "faithful": {},
    "illustration": dict(_ILLUSTRATION),
    "flat": dict(_FLAT),
    "poster": dict(_POSTER),
}

# 两个插画预设共用提取；无线继续由 line_color_mode 隐藏笔画。
_PHOTO_DETAIL = {
    "partition_mode": "rd", "rd_regions": 420, "rd_seeds": 3400,
    "rd_palette": 40, "rd_refine": 4, "rd_split": 0.105, "rd_dark": 0.65,
    "rd_edge": 2.0, "rd_edge_light": 1.65, "rd_light": 1.3, "rd_sal_floor": 0.35,
    "dust_scale": 0.22, "palette_mode": "off", "line_mode": "strokes", "solid_line_gate": 0.45, "gradients": 0,
    "geo_scale": 3.6, "geo_curved": False, "tidy_scale": 2.0, "tidy_boost": 0.4, "shape_fit_tol": 2.1,
    "geo_fit": 0, "gen_neat": 0, "gen_spots": 0.0, "gen_shade": 0.0,
}

# 分物体总开关（objects=1）的推荐值，只对用色调分离分区的插画预设起作用
_OBJECTS = {"ob_walls": 1, "ob_within": 1.0, "ob_budget": 0.0, "ob_lines": 1, "ob_colors": 4, "ob_contrast": 0.04}

_MODES = {"material", "tone", "auto", "rd", "legacy"}

_RANGES = {
    "palette_k": (6, 22),
    "bg_simplify": (0.03, 0.22),
    "fg_detail": (0.008, 0.09),
    "shape_fit_tol": (0.6, 6.0),
    "solid_line_gate": (0.0, 0.75),
    "dust_scale": (0.2, 2.8),
    "albedo_group": (0.10, 0.50),
    "shade_threshold": (0.06, 0.30),
    "geo_scale": (0.0, 16.0),
    "geo_fit": (0, 1),
    "geo_ease": (0.1, 2.0),
    "gradients": (0, 8),
    "photo_detail": (0, 1),
    "rd_regions": (2, 2000),
    "rd_light": (0.0, 4.0),
    "rd_edge": (0.0, 20.0),
    "rd_dam": (0.0, 20.0),
    "rd_sal_floor": (0.05, 100.0),
    "rd_palette": (0, 40),
    "rd_seeds": (100, 6000),
    "rd_edge_light": (0.0, 4.0),
    "rd_refine": (0, 20),
    "rd_min_regions": (2, 2000),
    "rd_stop_rms": (0.0, 0.5),
    "rd_split": (0.0, 1.0),
    "rd_mud": (0.0, 1000.0),
    "rd_veto": (0.0, 1000.0),
    "rd_veto_dam": (0.0, 1.0),
    "rd_veto_de": (0.0, 1.0),
    "rd_veto_enclose": (0.0, 1.0),
    "rd_veto_elong": (1.0, 100.0),
    "rd_dark": (0.0, 10.0),
    "shade_levels": (0, 2),
    "mt_size_power": (0.0, 1.0),
    "mt_rate": (0.0, 100.0),
    "mt_rate_rel": (0.0, 4.0),
    "mt_speck": (0.0, 0.1),
    "mt_speck_sal": (0.0, 100.0),
    "mt_min_regions": (2, 2000),
    "mt_seed_regions": (2, 4000),
    "mt_max_regions": (2, 2000),
    "mt_max_shapes": (2, 2000),
    "mt_slope_l": (0.0, 100.0),
    "mt_slope_ab": (0.0, 100.0),
    "mt_ridge": (0.0, 1.0),
    "mt_refine": (0, 20),
    "mt_contrast": (0.0, 1.0),
    "mt_contrast_floor": (0.0, 1.0),
    "mt_jump": (0.0, 100.0),
    "mt_shade_bimodal": (0.0, 1.0),
    "mt_shadow_step": (0.0, 5.0),
    "mt_shadow_hue": (0.0, 180.0),
    "mt_shadow_sat": (1.0, 10.0),
    "mt_shadow_agree": (0.0, 1.0),
    "mt_neutral": (0.0, 0.5),
    "mt_shade_step": (0.0, 5.0),
    "mt_shade_min": (0.0, 0.5),
    "mt_shade_area": (0.0, 1.0),
    "mt_shade_fit": (0.0, 10.0),
    "mt_rel_ref": (0.0, 1.0),
    "mt_rel_c": (0.001, 1.0),
    "mt_shadow_dam": (0.0, 1.0),
    "mt_shadow_area": (0.0, 1000.0),
    "mt_cast_tol": (0.0, 5.0),
    "mt_cast_chroma": (0.0, 1.0),
    "mt_cast_share": (0.0, 1.0),
    "mt_raw": (0.0, 10.0),
    "mt_raw_band": (0.0, 1.0),
    **TX_RANGES,
    **TS_RANGES,
    **DT_RANGES,
    **TN_RANGES,
    **LC_RANGES,
    "detail_level": (0, 2),
    **FOCUS_RANGES,
    **PAL_RANGES,
    **OUTLINE_RANGES,
    **TIDY_RANGES,
    **redraw.GEN_RANGES,
    **shading.SHADE_RANGES,
    **objectmap.OB_RANGES,
    **face_layer.FACE_RANGES,
    **sketch.SKETCH_RANGES,
    **grading.GRADE_RANGES,
    **scheme.SCHEME_RANGES,
}

_INTS = {"photo_detail", "palette_k", "rd_regions", "rd_palette", "rd_seeds", "rd_refine", "rd_min_regions",
         "shade_levels", "mt_seed_regions", "mt_min_regions", "mt_max_regions", "mt_max_shapes", "mt_refine", *PAL_INTS, *TIDY_INTS, *DT_INTS, *TS_INTS, *FOCUS_INTS, *redraw.GEN_INTS, *objectmap.OB_INTS, *face_layer.FACE_INTS, *sketch.SKETCH_INTS, "detail_level", "gradients", "geo_fit"}

_LOCK = threading.Lock()
_SALIENCY: OrderedDict[tuple, np.ndarray] = OrderedDict()
_ROUTE: OrderedDict[tuple, list] = OrderedDict()
_REGION: OrderedDict[tuple, dict] = OrderedDict()
_GEOM: OrderedDict[tuple, tuple] = OrderedDict()
_TIDY: OrderedDict[tuple, tuple] = OrderedDict()
_LIMIT = 4
# 几何缓存多留几份：带重点区域的一张图，全图和每个窗口各占一份
_GEOM_LIMIT = 12


def parse_params(raw: dict | None) -> dict:
    raw = dict(raw or {})
    preset = str(raw.get("preset", DEFAULTS["preset"])).strip().lower()
    if preset not in PRESETS:
        preset = DEFAULTS["preset"]
    params = dict(DEFAULTS)
    params.update(PRESETS[preset])
    # 照片细节档要更多的色面，概括平涂要更少，两者不同时开
    photo_detail = preset in ILLUSTRATION_PRESETS - {"poster"} and _coerce(
        "photo_detail", raw.get("photo_detail", params["photo_detail"]), params["photo_detail"]
    )
    if photo_detail:
        params.update(_PHOTO_DETAIL)
    params["photo_detail"] = int(photo_detail)
    # 分物体只用在色调分离分区上：写实预设和照片细节档不受影响
    use_objects = preset in ILLUSTRATION_PRESETS and not photo_detail and _coerce(
        "objects", raw.get("objects", params["objects"]), params["objects"]
    )
    if use_objects:
        params.update(_OBJECTS)
    params["objects"] = int(use_objects)
    # 画脸同样只用在插画预设上：写实预设和照片细节档要的是照片里的脸
    params["faces"] = int(preset in ILLUSTRATION_PRESETS and not photo_detail and _coerce("faces", raw.get("faces", 0), 0))
    params["preset"] = preset
    for key, value in raw.items():
        if key in {"preset", "photo_detail", "objects", "faces"} or key not in params:
            continue
        params[key] = _coerce(key, value, params[key])
    if params["line_color_mode"] not in {"colored", "black", "none"}:
        params["line_color_mode"] = "colored"
    params["palette_k"] = int(round(params["palette_k"]))
    if params["partition_mode"] not in _MODES:
        params["partition_mode"] = DEFAULTS["partition_mode"]
    if params["geometry_mode"] not in {"arcs", "stack"}:
        params["geometry_mode"] = "arcs"
    if params["palette_mode"] not in PAL_MODES:
        params["palette_mode"] = DEFAULTS["palette_mode"]
    if params["pal_shade"] not in SHADE_MODES:
        params["pal_shade"] = DEFAULTS["pal_shade"]
    if params["line_mode"] not in LINE_MODES:
        params["line_mode"] = DEFAULTS["line_mode"]
    if params["line_color"] not in LINE_COLORS:
        params["line_color"] = DEFAULTS["line_color"]
    return params


def illustrate(
    oklab: np.ndarray,
    paths: list[dict],
    params: dict | None = None,
    *,
    display_size: tuple[int, int] | None = None,
    source_key: str = "",
    paths_key: str = "",
    w_tex: np.ndarray | None = None,
    energy_norm: np.ndarray | None = None,
    source_rgb: np.ndarray | None = None,
    objects: np.ndarray | dict | None = None,
) -> dict:
    """objects：可选的物体标签图，见 extract。source_rgb：可选的原图（未去纹理，uint8 或 [0,1] 浮点 RGB，任意尺寸）。只有 material 分区用它
    统计区域颜色（去纹理会把暗部里低对比的结构抹平）；不给时行为不变。

    等于 draw(extract(...))：extract 已按完整参数（含预设）解析，scene["params"] 就是解析后的全部参数，
    draw 不带参数时沿用它，所以结果与拆分前逐位相同。"""
    started = time.perf_counter()
    scene = extract(
        oklab,
        paths,
        params,
        display_size=display_size,
        source_key=source_key,
        paths_key=paths_key,
        w_tex=w_tex,
        energy_norm=energy_norm,
        source_rgb=source_rgb,
        objects=objects,
    )
    out = draw(scene)
    elapsed = (time.perf_counter() - started) * 1000.0
    out["illustration_stats"]["stage3_ms"] = round(elapsed, 2)
    out["timings_ms"]["stage3"] = round(elapsed, 2)
    return out


# 提取层 / 绘制层的参数分类：DEFAULTS 里除 preset 外的每个键恰好属于其中一个。
# 判据：只改这个参数，提取的结果会不会变。分区（含旧分区的 palette_k、bg_simplify 等）是提取；
# 配色、几何、描线、显示开关是绘制。preset 是两层参数的成套组合，两边都不算。
EXTRACT_KEYS = frozenset(
    {"partition_mode", "photo_detail", "palette_k", "bg_simplify", "fg_detail", "dust_scale", "albedo_group", "shade_threshold"}
    | set(RD_DEFAULTS)
    | set(MT_DEFAULTS)
    | set(TS_DEFAULTS)
    | set(TN_DEFAULTS)
    | set(objectmap.OB_EXTRACT)
    | {"objects_model"}
)
DRAW_KEYS = frozenset(
    {
        "shape_fit_tol", "solid_line_gate", "line_color_mode", "show_bg_shapes", "show_fg_shapes", "show_strokes",
        "geometry_mode", "geo_scale", "geo_align", "geo_curved", "geo_fit", "geo_ease", "detail_level", "gradients",
    }
    | set(FOCUS_DEFAULTS)
    | set(PAL_DEFAULTS)
    | set(OUTLINE_DEFAULTS)
    | set(TIDY_DEFAULTS)
    | set(redraw.GEN_DEFAULTS)
    | set(objectmap.OB_DRAW)
    | set(face_layer.FACE_DEFAULTS)
    | set(sketch.SKETCH_DEFAULTS)
    | set(shading.SHADE_DEFAULTS)
    | set(inks.INK_DEFAULTS)
    | set(grading.GRADE_DEFAULTS)
    | set(scheme.SCHEME_DEFAULTS)
)


def extract(
    oklab: np.ndarray,
    paths: list[dict],
    params: dict | None = None,
    *,
    display_size: tuple[int, int] | None = None,
    source_key: str = "",
    paths_key: str = "",
    w_tex: np.ndarray | None = None,
    energy_norm: np.ndarray | None = None,
    source_rgb: np.ndarray | None = None,
    objects: np.ndarray | dict | None = None,
) -> dict:
    """提取层：显著度、笔画测量、分区（及其提取信息），不依赖任何绘制参数。返回 scene（普通 dict，可 save_scene）。
    scene["params"] 是解析后的全部参数（含预设展开），其中绘制层的部分是 draw 不带参数时的默认值。
    objects：可选的物体标签图（任意尺寸、与图同一构图的二维整数数组，或 backend/segment_objects.py 的输出 {"labels", "parent"}），
    只在 ob_walls=1（objects=1 时的推荐值）且用色调分离分区时起作用；不给时结果与没有这个参数时逐位相同。"""
    started = time.perf_counter()
    user = parse_params(params)
    if int(user["ob_walls"]) <= 0:
        objects = None
    lab_src = np.nan_to_num(np.asarray(oklab, dtype=np.float32), nan=0.0)
    src_h, src_w = lab_src.shape[:2]
    if display_size is None:
        disp_w, disp_h = src_w, src_h
    else:
        disp_w, disp_h = int(display_size[0]), int(display_size[1])
    work_w, work_h = _work_size(src_w, src_h)
    cache_source = source_key
    if user["photo_detail"] and user["partition_mode"] == "rd" and source_rgb is not None:
        lab = cv2.bilateralFilter(_source_lab(source_rgb, (work_w, work_h)), 5, 0.033, 1.7)
        if source_key:
            # The same caller token may be used for the prepared and photo inputs.
            cache_source = (source_key, "photo-detail")
    elif (work_w, work_h) != (src_w, src_h):
        lab = cv2.resize(lab_src, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        lab = lab_src
    if objects is not None:
        objects = objectmap.fit(objects, (work_h, work_w))
        if source_key:
            # 同一张图配不同的物体标签图，分区和几何都不同：并进缓存标识
            source_key = f"{source_key}|objects:{objectmap.digest(objects)}"
            cache_source = source_key
    hits = {"saliency": False, "routing": False, "regions": False}
    t0 = time.perf_counter()
    saliency, hits["saliency"] = _saliency(lab, w_tex, energy_norm, cache_source, (work_w, work_h))
    saliency_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    measured, hits["routing"] = _routing(paths, lab, saliency, (disp_w, disp_h), cache_source, paths_key)
    routing_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    partition, hits["regions"] = _regions(
        lab, saliency, measured, user, cache_source, paths_key, (work_w, work_h), energy_norm, source_rgb, objects
    )
    region_ms = (time.perf_counter() - t0) * 1000.0
    heat = _heatmap(saliency, (disp_w, disp_h))
    return {
        "scene_version": SCENE_VERSION,
        "size": {"width": disp_w, "height": disp_h},
        "work_size": {"width": work_w, "height": work_h},
        # 解析后的全部参数；extract_params 是其中提取层的部分（实际用到的），其余是绘制层的默认值
        "params": user,
        "extract_params": {key: user[key] for key in user if key in EXTRACT_KEYS or key == "preset"},
        # 是否给了原图（material 分区用它统计区域颜色，也是几何缓存键的一部分）
        "raw": source_rgb is not None,
        # 缓存键；load_scene 后清空（磁盘上的场景不与进程内缓存挂钩）
        "source_key": source_key,
        "paths_key": paths_key,
        # 工作尺寸的去纹理 OKLab（描线取样用）、显著度场、笔画测量（含 solidity 等）
        "lab": lab,
        "saliency": saliency,
        "measured": measured,
        # 分区：labels、各区域的 fill/mean/area/saliency/chroma/hex/palette、previews，以及 extraction（material 分区才有）
        "partition": partition,
        # 属于提取层的预览：显著度热图（显示尺寸）；分区自带的 p0、l0、l1、level_*、materials、boundaries 在 partition["previews"]
        "previews": {"saliency": heat},
        # 提取阶段的缓存命中；draw 的 cache 在此基础上加 geometry
        "cache": hits,
        "timings_ms": {
            "saliency": round(saliency_ms, 2),
            "routing": round(routing_ms, 2),
            "palette": round(region_ms, 2),
            "extract": round((time.perf_counter() - started) * 1000.0, 2),
        },
    }


def draw_params(scene: dict, params: dict | None = None) -> dict:
    """绘制参数：scene 里解析好的参数上叠加 params。params 只能含绘制层的键；
    提取层的键（含 preset，它会连带改分区）抛 ValueError，要换就重新 extract。未知键忽略，与 parse_params 一致。"""
    given = dict(params or {})
    bad = sorted(key for key in given if key in EXTRACT_KEYS or key == "preset")
    if bad:
        raise ValueError("draw 只接受绘制层参数，这些是提取层参数（要改请重新 extract）：" + ", ".join(bad))
    return parse_params({"photo_detail": 0, "geo_curved": False, "gradients": 0, "geo_fit": 0, "gen_level": 0.0,
                         "gen_neat": 0, "gen_spots": 0.0, "gen_shade": 0.0, "grade_vivid": 0.0, "scheme": 0.0, **scene["params"], **given})


def _styled(scene: dict, user: dict, faces=(), others=None, book=None) -> tuple[dict, dict, dict | None]:
    """细节层按层级取舍（叠纸：去掉的细节并回父区域，露出父区域的颜色），再配色、整理。返回 (配色前的分区, 配好色的分区, 配色设计)。
    faces：要画的脸（坐标相对这份场景的画面）：脸上的皮肤先理成一块底色加至多一块阴影。
    others：窗口里，全图认出来的脸旁边的东西（见 faces.beside）；画全图时不给，结果里记下 "beside" 供窗口用。"""
    partition = detail_layer.at_level(scene["partition"], int(user["detail_level"]))
    if sketch.active(scene, user):
        return _sketched(scene, partition, user, book)
    if float(user["gen_level"]) > 0:
        partition = redraw.generalise(partition, scene["partition"], scene["lab"], user)
        # 合并归重绘管：配色里的「平滑处并色」只看边缘支持，会把浅色的手并进浅色的天空。留一个极小值，同色相邻的照旧并成一块
        user = {**user, "pal_fuse": min(float(user["pal_fuse"]), 1e-6)}
    designed, info = design_palette(partition, user)
    base = partition
    if float(user["gen_level"]) <= 0:
        # 理边（S-5）：去夹层、抹顺没有真实边缘的明暗交界；收碎斑（S-6）：纹理切出来的碎块收成大块；
        # 重切明暗（S-7）：同一样东西里没有清楚边缘的明暗块丢掉，按大的受光面重切一两刀。没动过的块颜色不变
        designed = redraw.neaten(designed, partition, scene["partition"], scene["lab"], user)
        base = {**base, "labels": designed.get("pieces", base["labels"])}  # 跟着挪边界，下面认皮肤时两份才对得上
    if int(user["ob_colors"]) > 0 or float(user["ob_contrast"]) > 0:
        designed = objectmap.touch_up(designed, user)
    if faces:
        designed = face_layer.calm(designed, base, scene["lab"], faces, others)
        if others is None:
            designed = {**designed, "beside": face_layer.beside(base, faces)}
    return partition, designed, info


def _sketched(scene: dict, partition: dict, user: dict, book: dict | None = None) -> tuple[dict, dict, dict | None]:
    """照草稿画（S-9）：分区换成草稿里的一样样东西。返回值同 _styled。book：放大的窗口用全图的色样（见 swatches.py）。"""
    if float(user["sk_follow"]) > 0 or any(item["fill"] in ("pattern", "auto") for item in scene["sketch"]["things"]):
        # 边缘清楚的地方、花样里面照原来的分区来：先照常理边、收碎斑
        plain = {**user, **sketch.UNDER}
        tidied = redraw.neaten(design_palette(partition, plain)[0], partition, scene["partition"], scene["lab"], plain)
        partition = {**partition, "labels": tidied.get("pieces", partition["labels"])}
    source = sketch.partition({**scene, "book": book}, partition, user)
    most = int(user["pal_colors"]) + int(user["pal_detail_colors"])
    if "swatch" in source:  # 颜色收拢：一种料的一档一个色样，配色、分色都对着色样做（见 swatches.py）
        board, lent = swatches.board(source), source["book"]["lent"]
        designed, info = swatches.lent(board, lent, book), None
        if user["palette_mode"] == "design":
            dear, loud = swatches.famed(source, board), [k for k, i in enumerate(board["thing"].tolist()) if scene["sketch"]["things"][i]["kind"] == "fixed"]
            most = swatches.allowed(most, lent, book)
            designed = swatches.settle(designed, most - swatches.SPARE, {*dear, *lent}, loud)
            designed = sketch.set_apart(designed, board, most, sketch.HEAVY, {*dear, *lent}, dear)
        notes = swatches.noted(source, designed, board)
        source, designed = swatches.spread(source, designed)
        return source, {**designed, "book": notes}, info
    designed, info = design_palette(source, {**user, "pal_colors": max(2, int(user["pal_colors"]) - sketch.SPARE)})
    if user["palette_mode"] == "design":
        designed = sketch.set_apart(designed, source, most, sketch.HEAVY if float(user["sk_bold"]) > 0 else 0.0)
    return source, designed, info


def _inked(scene: dict, user: dict, source: dict, designed: dict, around: tuple | None = None) -> dict:
    """照参考图画（S-8）：每块换成参考图的一种墨，同墨相邻的并成一块。没给参考图时原样返回。
    around：重点区域的窗口用，见 _inks_around。"""
    return inks.repaint(designed, source, scene["lab"], user, around) if inks.active(user) else designed


def _coloured(scene: dict, user: dict, partition: dict, windows=()) -> tuple[dict, list[dict]]:
    """重新配色（S-15，见 scheme.py）：全图和用上的窗口摊在一张图上一起配，窗口里外才是同一套。windows：[(窗口, 它配好色的分区)]。
    返回换好颜色的 (全图, [各窗口])。"""
    plan = scene["sketch"]["things"] if sketch.active(scene, user) else None
    names = [thing["name"] for thing in plan] if plan else []
    board = np.asarray(partition["labels"], np.float32)
    parts, who, fills = [partition, *(part for _item, part in windows)], [], []
    for index, part in enumerate(parts):
        if plan is None:  # 没有草稿：一种颜色当一样东西
            mine = [value.lower() for value in part["hex"]]
            names += [value for value in dict.fromkeys(mine) if value not in names]
            who += [names.index(value) for value in mine]
        else:
            place = list(range(len(plan)))
            if index:  # 窗口里的东西：和全图是同一样的用同一个编号，五官、补上的脸另起
                place = []
                for thing in windows[index - 1][0]["scene"]["sketch"]["things"]:
                    of = thing.get("of")
                    if of is None or plan[of]["name"] != thing["name"]:
                        of = len(names)
                        names.append(thing["name"])
                    place.append(of)
            who += [place[k] for k in np.asarray(part["thing"]).tolist()]
        fills += list(part["hex"])
        if index:
            item = windows[index - 1][0]
            local = np.asarray(part["labels"], np.float32) + len(fills) - len(part["hex"])
            board = np.where(item["mask"], focus_layer.to_main(local, item["window"], board.shape[::-1], board, nearest=True), board)
            fills = scheme.joined(board.astype(np.int64), item["mask"], who, fills)
    most = int(user["pal_colors"]) + int(user["pal_detail_colors"]) if user["palette_mode"] == "design" else len(fills)
    color = scheme.design(board.astype(np.int64), np.array(who), [""] * len(names) if plan is None else names, fills, scene["lab"], scene["saliency"], most, float(user["scheme"]))
    ends = np.cumsum([len(part["hex"]) for part in parts])
    done = [scheme.repaint(part, color[end - len(part["hex"]) : end]) for part, end in zip(parts, ends.tolist())]
    return done[0], done[1:]


def _layers(scene: dict, user: dict, partition: dict, token: str | None = None) -> dict:
    """配好色的分区 → 色块和线（scene 的显示坐标）：整理标签图、共享弧几何、描线。
    token：分区的内容标识（重点区域切过的分区，场景的缓存键认不出来，用它代替）。"""
    size = (scene["size"]["width"], scene["size"]["height"])
    work_size = (scene["work_size"]["width"], scene["work_size"]["height"])
    lab, saliency, measured = scene["lab"], scene["saliency"], scene["measured"]
    source_key, paths_key = (scene["source_key"], scene["paths_key"]) if token is None else (token, scene["paths_key"] or "-")
    ms = {}
    t0 = time.perf_counter()
    tidy_stats = None
    if user["geometry_mode"] == "arcs":
        # 按证据整理标签图：之后的共享弧、描线都用整理后的标签
        partition, tidy_stats = _tidy(partition, lab, user, size, source_key, paths_key, work_size, scene["raw"], measured)
    ms["tidy"] = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    if sketch.active(scene, user):
        partition = {**partition, "lumpy": sketch.lumpy(partition, scene["sketch"])}
    shapes, ground, shape_stats, arc_data, hit = _geometry(partition, user, size, source_key, paths_key, work_size, scene["raw"], lab)
    ms["geometry"] = (time.perf_counter() - t0) * 1000.0
    kept = select(measured, float(user["solid_line_gate"]), size)
    mode = user["line_color_mode"]
    for index, stroke in enumerate(kept):
        stroke["index"] = index
        stroke["mode"] = mode
        stroke["hex"] = stroke_hex(stroke["darker_lab"], mode)
    outline_stats = None
    ms["outline"] = 0.0
    if user["line_mode"] == "outline" and arc_data is not None:
        # 描线：轮廓线取共享弧本身（材质边画、阴影边不画），阶段二笔画只留内部特征线
        t0 = time.perf_counter()
        kept, outline_stats = build_outline(arc_data, partition, measured, kept, lab, saliency, user, size)
        # 与 SVG 的图层顺序一致：内部线在下、轮廓线在上
        kept = [item for item in kept if item["paint_tier"] != "primary"] + [item for item in kept if item["paint_tier"] == "primary"]
        ms["outline"] = (time.perf_counter() - t0) * 1000.0
    if user["preset"] == "illustration" and user["line_mode"] == "outline" and int(user["gradients"]) > 0:
        shapes = surface_gradient.add(shapes, partition, lab, size, int(user["gradients"]))
    return {
        "partition": partition, "shapes": shapes, "ground": ground, "shape_stats": shape_stats, "arcs": arc_data, "strokes": kept,
        "outline_stats": outline_stats, "tidy_stats": tidy_stats, "geometry_hit": hit, "ms": ms, "focus": None,
    }


def _fit_colors(out: dict, canvas, masks: list, user: dict, faces=(), accent: float = 0.0, book=None, loud=()):
    """整幅画的颜色收到上限以内。改 out 里的色块和底色，返回收好的画面（focus.Canvas）；masks 里的面积更要紧。
    accent：鲜艳的小块至少按画面的这么大一份算（见 Canvas.limit），画脸时一定开。
    book：做了颜色收拢（见 swatches.py）：照那里的规矩并，皮肤的颜色不动；loud：五官用的颜色。
    有五官要画时给它们另开的颜色留位置：从不留开始试，收完之后五官还缺几种、位置正好够为止。"""
    most = int(user["pal_colors"]) + int(user["pal_detail_colors"])
    for room in range(face_layer.NEW + 1 if faces else 1):
        done = copy.copy(canvas)
        moved = done.limit(most - room, masks, face_layer.skins(faces), face_layer.ACCENT if faces else accent) if book is None else done.settle(most, masks, book["dear"], loud)
        if not faces or face_layer.choose(faces, _named(done.shares()), face_layer.NEW)[1] <= room:
            break
    out["shapes"] = [{**shape, "fill": moved.get(shape["fill"], shape["fill"])} for shape in out["shapes"]]
    out["ground"] = moved.get(out["ground"], out["ground"])
    return done


def _named(palette: list[dict]) -> dict[str, np.ndarray]:
    """色卡 → {hex: OKLab}。"""
    names = [item["hex"] for item in palette]
    return dict(zip(names, grading._lab(names))) if names else {}


def _add_faces(out: dict, user: dict, size: tuple[int, int], faces: list[dict]) -> dict:
    """五官叠在最上面，自成一组；颜色优先用画面里已有的，总数不超过上限。画了五官的地方线让开，脸上不画内部线（发丝、皱纹）。"""
    partition = out["partition"]
    picture, _covered = rasterize(out["shapes"], [], size, out["ground"], draw_strokes=False)
    faces = face_layer.visible(faces, picture)
    have = _named(partition["palette"])
    room = face_layer.NEW
    if user["palette_mode"] == "design":
        room = min(room, int(user["pal_colors"]) + int(user["pal_detail_colors"]) - len(have))
    colors, _new = face_layer.choose(faces, have, room)
    added = face_layer.shapes(faces, colors, size, len(out["shapes"]))
    share = {}
    for item, fill in zip((part for face in faces for part in face["parts"]), (value for some in colors for value in some)):
        share[fill] = share.get(fill, 0.0) + abs(face_layer._area(face_layer._dense(item["curve"], 8)))
    ratio = {item["hex"]: item["ratio"] for item in partition["palette"]}
    total = 1.0 + sum(share.values())
    palette = [{"hex": key, "ratio": round((ratio.get(key, 0.0) + share.get(key, 0.0)) / total, 4)} for key in dict.fromkeys([*ratio, *share])]
    palette.sort(key=lambda item: -item["ratio"])
    counts = out["shape_stats"]["shape_count"]
    strokes = out["strokes"]
    if strokes:
        zones, skins = face_layer.cover(faces, partition["labels"].shape)
        strokes = [kept for primary, where in ((False, zones | skins), (True, zones))
                   for kept in focus_layer.keep_outside([item for item in strokes if (item["paint_tier"] == "primary") == primary], [where], size)]
        strokes = [{**stroke, "index": index} for index, stroke in enumerate(strokes)]
    return {**out, "shapes": [*out["shapes"], *added], "strokes": strokes, "partition": {**partition, "palette": palette},
            "shape_stats": {**out["shape_stats"], "shape_count": {**counts, "fg": counts["fg"] + len(added), "faces": len(added)},
                            "shape_anchors": out["shape_stats"]["shape_anchors"] + sum(len(shape["anchors"]) for shape in added)}}


def _focus_layers(scene: dict, user: dict, partition: dict, windows: list[dict], plain: dict, faces=()) -> dict:
    """全图加重点区域：全图让出窗口，每个窗口的局部场景按同样的绘制参数、自己的尺度画好，搬到全图坐标，叠在上面。
    plain：还没换成参考图的墨的全图（没给参考图时就是 partition）。"""
    size = (scene["size"]["width"], scene["size"]["height"])
    parts = []
    sketched = sketch.active(scene, user)
    for item in windows:
        params = {key: user[key] for key in DRAW_KEYS}
        width = focus_layer.line_width(float(user["line_width"]), item, size)
        params.update({"line_width": min(OUTLINE_RANGES["line_width"][1], width), "geometry_mode": "arcs", "gradients": 0,
                       "line_small": max(float(user["line_small"]), focus_layer.LINE_SMALL),
                       "gen_level": redraw.FOCUS * float(user["gen_level"]), "gen_spots": redraw.FOCUS_SPOTS * float(user["gen_spots"]),
                       "gen_shade": redraw.FOCUS_SPOTS * float(user["gen_shade"]), "sk_bold": sketch.focus_bold(user),
                       "geo_ease": min(_RANGES["geo_ease"][1], float(user["geo_ease"]) * min(float(item["zoom"]), focus_layer.EASE))})
        if item.get("face"):
            # 放大之后头发、衣服会分出一丝一缕：至少概括到 LEVEL；颜色少了，色味照概括平涂的界限管住（褐色的眉毛不会配成绿的）
            params.update({"gen_level": max(params["gen_level"], face_layer.LEVEL), "pal_tint": params["pal_tint"] or _POSTER["pal_tint"],
                           "pal_chroma_floor": min(params["pal_chroma_floor"], _POSTER["pal_chroma_floor"])})
        params = draw_params(item["scene"], params)
        others = None
        if faces and plain.get("beside") is not None:
            grid = item["scene"]["work_size"]
            others = focus_layer.to_local(plain["beside"].astype(np.uint8), item["window"], (grid["width"], grid["height"]), nearest=True) > 0
        source, part, _info = _styled(focus_layer.trimmed(item), params, face_layer.within(faces, item["window"]) if faces else (), others, plain.get("book"))
        parts.append((params, source, {**part, **focus_layer.held(item, (part["labels"].shape[1], part["labels"].shape[0]))}))
    # 接缝按配好色的结果求；局部处处不更好的窗口不用。好不好看的是和照片比，所以用换墨之前的颜色
    cuts = focus_layer.seams(swatches.bare(plain), windows, [swatches.bare(part) for _params, _source, part in parts], scene["focus_photo"])
    used = []
    for k, cut in enumerate(cuts):
        if cut is not None:
            item, (params, source, part) = {**windows[k], "index": k, "mask": cut[0], "gain": cut[1]}, parts[k]
            used.append((item, params, _inked(item["scene"], params, source, part, _inks_around(user, partition, item))))
    book = plain.get("book")
    if scheme.active(user):
        partition, painted = _coloured(scene, user, partition, [(item, part) for item, _params, part in used])
        used, book = [(item, params, part) for (item, params, _old), part in zip(used, painted)], partition.get("book")
    if not used:
        out = {**_layers(scene, user, partition, focus_layer.digest(partition) if faces or sketched or scheme.active(user) else None), "focus": []}
        return {**out, "shapes": sketch.layered(out["shapes"], out["partition"], scene["sketch"])} if sketched else out
    masks = [item["mask"] for item, _params, _part in used]
    main = focus_layer.carve_main(partition, [item for item, _params, _part in used], [focus_layer.flat_colors(part) for _item, _params, part in used])
    out = _layers(scene, user, main, focus_layer.digest(main))
    if sketched:
        out["shapes"] = sketch.layered(out["shapes"], out["partition"], scene["sketch"])
    canvas = focus_layer.Canvas(out["partition"])
    ramps = {shape["fill"]: {key: shape[key] for key in ("gradient_id", "gradient")} for shape in out["shapes"] if "gradient" in shape}
    shapes, strokes, notes, loud = list(out["shapes"]), [], [], set()
    for index, (item, params, part) in enumerate(used):
        cut, faced = canvas.align(item, focus_layer.cut_local(part, item), sketched or float(params["gen_level"]) > 0, focus_layer.TOUCH if sketched else 0.0)
        layer = _layers(item["scene"], params, cut, focus_layer.digest(cut))
        if sketched:
            layer["shapes"] = sketch.layered(layer["shapes"], layer["partition"], item["scene"]["sketch"], f"放大{index + 1}-")
        placed = focus_layer.place_shapes(layer["shapes"], item, size, f"focus-{index + 1}", len(shapes))
        # 跨过接缝的面在全图里是渐变的，局部这一半用同一个渐变
        shapes += [{**shape, **ramps.get(faced.get(source["region"]), {})} for source, shape in zip(layer["shapes"], placed)]
        # 自动放大的脸只要轮廓线：放大之后，头发、衣领的内部线是一丝一缕的乱线
        lines = [stroke for stroke in layer["strokes"] if stroke["paint_tier"] == "primary"] if item.get("face") else layer["strokes"]
        strokes += focus_layer.place_strokes(lines, item, size, masks[index + 1 :])
        canvas.put(item, cut)
        if sketched:
            loud |= {cut["hex"][k] for k, i in enumerate(np.asarray(cut["thing"]).tolist()) if item["scene"]["sketch"]["things"][i]["kind"] == "fixed"}
        for key, value in layer["ms"].items():
            out["ms"][key] += value
        notes.append({"box": [round(v, 4) for v in item["box"]], "zoom": round(float(item["zoom"]), 2), "shapes": len(placed),
                      "share": round(float(item["mask"].mean()), 4), "gain": round(item["gain"], 4), "index": item["index"]})
    added = len(shapes) - len(out["shapes"])
    out["shapes"] = shapes
    if user["palette_mode"] == "design":
        # 窗口里对不上全图的颜色会另开：整幅画的总色数再收一次
        canvas = _fit_colors(out, canvas, [face_layer.matters(faces, item) for item, _params, _part in used], user, faces,
                             face_layer.ACCENT if sketched else 0.0, book, loud)
    shapes = out["shapes"]
    strokes = focus_layer.keep_outside(out["strokes"], masks, size) + strokes
    strokes.sort(key=lambda stroke: stroke["paint_tier"] == "primary")  # 内部线在下、轮廓线在上
    for index, stroke in enumerate(strokes):
        stroke["index"] = index
    counts = out["shape_stats"]["shape_count"]
    out["shape_stats"] = {
        "shape_count": {"bg": counts["bg"], "fg": counts["fg"] + added, "focus": added},
        "shape_anchors": sum(len(shape["anchors"]) for shape in shapes),
    }
    out.update({"strokes": strokes, "focus": notes, "partition": {**out["partition"], "palette": canvas.shares()}})
    return out


def _inks_around(user: dict, partition: dict, item: dict) -> tuple | None:
    """照参考图画时：(窗口里每个像素对着的全图用的是第几种墨, 全图的明暗对应, 全图皮肤的各个色样派的墨)。同一样东西在窗口内外用同一种墨。"""
    if not inks.active(user):
        return None
    names = inks.parse(user["ink_ref"])["inks"]
    codes, colors = focus_layer.color_codes(partition)
    lut = np.array([names.index(value) if value in names else -1 for value in colors] or [-1], np.float32)
    height, width = item["scene"]["partition"]["labels"].shape
    return np.rint(focus_layer.to_local(lut[codes], item["window"], (width, height), nearest=True)).astype(np.int64), partition["ink_tone"], partition["ink_of"]


def _graded(shapes: list[dict], ground: str, strokes: list[dict], palette: list[dict], user: dict) -> tuple:
    """调色：色块、底色、渐变端点、彩色的线过同一套颜色映射。返回新的 (色块, 底色, 线, 色卡)；传进来的不改（可能在缓存里）。"""
    fills = [shape["fill"] for shape in shapes] + ([ground] if ground else [])
    fills = list(dict.fromkeys(color.lower() for color in fills))
    ratio = {item["hex"].lower(): float(item["ratio"]) for item in palette}
    others = [color for shape in shapes if "gradient" in shape for color in shape["gradient"][2:]] + list(ratio)
    colored = user["line_color_mode"] == "colored"
    if colored:
        others += [stroke["hex"] for stroke in strokes]
    moved = grading.grade(fills, [ratio.get(color, 0.0) for color in fills], user, others)

    def paint(shape: dict) -> dict:
        out = {**shape, "fill": moved[shape["fill"].lower()]}
        if "gradient" in shape:
            start, end, first, last = shape["gradient"]
            out["gradient"] = (start, end, moved[first.lower()], moved[last.lower()])
        return out

    return ([paint(shape) for shape in shapes], moved[ground.lower()] if ground else ground,
            [{**stroke, "hex": moved[stroke["hex"].lower()]} for stroke in strokes] if colored else strokes,
            [{**item, "hex": moved[item["hex"].lower()]} for item in palette])


def draw(scene: dict, params: dict | None = None) -> dict:
    """绘制层：scene + 绘制参数 → 与 illustrate 相同的返回值。不重算显著度、笔画测量和分区。
    场景带了重点区域（scene["focus"]，见 backend/closeup.py）且 focus_level=1 时，局部放大的几处叠在全图上一起画；
    带了找到的脸（scene["faces"]）且 faces=1 时，理顺脸上的皮肤，把五官画在最上面。"""
    started = time.perf_counter()
    check_scene(scene)
    asked = user = draw_params(scene, params)
    if inks.active(user):  # 照参考图画：调色关掉，明暗重切，刀法、描线跟着参考图；不画脸，五官的颜色是从照片上量的，不是参考图的墨
        user = {**inks.adapt(user, SHADE), "faces": 0}
    sketched = sketch.active(scene, user)
    if sketched:  # 照草稿画：形状已经是概括好的，不再概括、不另外画脸；线只描两样东西之间的轮廓，照片里的笔画不要
        user, scene = {**user, **sketch.ADAPT, "scheme": float(user["sk_color"])}, sketch.unlined(scene)
    disp_w, disp_h = scene["size"]["width"], scene["size"]["height"]
    measured = scene["measured"]
    t0 = time.perf_counter()
    faces = face_layer.active(scene, user)
    source, plain, palette_design = _styled(scene, user, faces)
    partition = _inked(scene, user, source, plain)
    palette_ms = (time.perf_counter() - t0) * 1000.0
    windows = focus_layer.active(scene, user)
    fresh = scheme.active(user)
    if windows:
        layers = _focus_layers(scene, user, partition, windows, plain, faces)
    else:
        partition = _coloured(scene, user, partition)[0] if fresh else partition
        layers = _layers(scene, user, partition, focus_layer.digest(partition) if faces or sketched or fresh else None)
    if sketched and not windows:
        layers["shapes"] = sketch.layered(layers["shapes"], layers["partition"], scene["sketch"])
    if faces:
        if not layers["focus"] and user["palette_mode"] == "design":
            # 没有用上窗口：总色数在这里收
            masks = face_layer.cover(faces, layers["partition"]["labels"].shape)
            canvas = _fit_colors(layers, focus_layer.Canvas(layers["partition"]), list(masks), user, faces)
            layers["partition"] = {**layers["partition"], "palette": canvas.shares()}
        layers = _add_faces(layers, user, (disp_w, disp_h), faces)
    partition, shapes, ground, kept = layers["partition"], layers["shapes"], layers["ground"], layers["strokes"]
    shape_stats, arc_data = layers["shape_stats"], layers["arcs"]
    if grading.active(user) and not scheme.active(user):
        shapes, ground, kept, shades = _graded(shapes, ground, kept, partition["palette"], user)
        partition = {**partition, "palette": shades}
    if inks.active(user) and user["line_color_mode"] == "black":
        kept = inks.lines(kept, user, (disp_w, disp_h))
    hits = {**scene["cache"], "geometry": layers["geometry_hit"]}
    mode = user["line_color_mode"]
    visible = kept if mode != "none" and user["show_strokes"] else []
    svg = assemble(shapes, kept, user, (disp_w, disp_h), ground)
    paint_shapes = shapes if user["show_bg_shapes"] or user["show_fg_shapes"] else []
    if not user["show_bg_shapes"] or not user["show_fg_shapes"]:
        paint_shapes = [
            shape
            for shape in shapes
            if (shape["group"] == "bg" and user["show_bg_shapes"]) or (shape["group"] != "bg" and user["show_fg_shapes"])
        ]
    shapes_rgb, shape_coverage = rasterize(shapes, [], (disp_w, disp_h), ground, draw_strokes=False)
    final_rgb, _covered = rasterize(
        paint_shapes,
        visible,
        (disp_w, disp_h),
        ground,
        draw_shapes=bool(paint_shapes) or True,
        draw_strokes=bool(visible),
    )
    if not paint_shapes and not user["show_bg_shapes"]:
        final_rgb, _covered = rasterize([], visible, (disp_w, disp_h), ground, draw_shapes=False, draw_strokes=bool(visible), paper=True)
    stroke_rgb, _ignored = rasterize([], visible, (disp_w, disp_h), ground, draw_shapes=False, draw_strokes=True, paper=True)
    p0 = _fit_preview(partition["previews"]["p0"], (disp_w, disp_h), nearest=False)
    l0 = _fit_preview(partition["previews"]["l0"], (disp_w, disp_h), nearest=True)
    l1 = _fit_preview(partition["previews"]["l1"], (disp_w, disp_h), nearest=True)
    elapsed = (time.perf_counter() - started) * 1000.0
    total_paths = max(len(measured), 1)
    retained = len(kept) / total_paths if measured else 0.0
    # 底色矩形托住画布边缘；形状并集覆盖率单独统计，避免把托底误当成缝。
    visual_coverage = 1.0 if ground else shape_coverage
    stats = {
        "shape_count": shape_stats["shape_count"],
        "palette_hex": [item["hex"] for item in partition["palette"]],
        "shape_anchors": shape_stats["shape_anchors"],
        "stroke_paths": 0 if mode == "none" else len(kept),
        "retained_stroke_ratio": round(float(retained), 4),
        "coverage_ratio": round(float(visual_coverage), 4),
        "shape_coverage": round(float(shape_coverage), 4),
        "stage3_ms": round(elapsed, 2),
        "primary_strokes": sum(1 for item in kept if item["paint_tier"] == "primary"),
        "secondary_strokes": sum(1 for item in kept if item["paint_tier"] != "primary"),
        "basins": int(partition.get("basins", 0)),
        "regions": int(partition.get("region_count", 0)),
    }
    extraction = partition.get("extraction")
    if extraction is not None:
        stats["materials"] = extraction["materials"]
        stats["shade_parts"] = extraction["shade_parts"]
        stats["details"] = int(extraction.get("details", 0))
        if extraction.get("auto") is not None:
            # partition_mode="auto"：选了哪种分区、得分和依据（界面可以直接显示）
            stats["partition_auto"] = extraction["auto"]
    if layers["focus"] is not None:
        # 重点区域：每个用上的窗口的框、放大倍数、色块数、占画面的比例、平均比全图近原图多少、是场景里的第几个窗口；
        # 场景里有而这里没有的窗口，局部并不比全图更接近原图，没有画
        stats["focus"] = layers["focus"]
    return {
        "svg_text": svg,
        "palette": partition["palette"],
        "illustration_stats": stats,
        "shapes": shapes,
        # 共享边界弧（geometry_mode="arcs" 时）：{"arcs": [...], "junctions": [...]}，供线面共轨使用；
        # 规整时每条弧另有 kinds（每段命令是 line / arc / ellipse / curve）和 primitive（整形图元），
        # 以及 "primitives"：整形图元、穿过交汇点和退回旧拟合的计数
        "arcs": arc_data,
        "previews": {
            "saliency": scene["previews"]["saliency"],
            "p0": p0,
            "l0": l0,
            "l1": l1,
            "flat": l1,
            "strokes": stroke_rgb,
            "shapes": shapes_rgb,
            "final": final_rgb,
            **{
                name: _fit_preview(image, (disp_w, disp_h), nearest=True)
                for name, image in partition["previews"].items()
                if name not in {"p0", "l0", "l1"}
            },
        },
        # 提取层的画面信息（只有 material 分区有）：区域类型、所属材质、色度明度统计、边界类型与证据。
        "extraction": extraction,
        # 配色设计（palette_mode="design" 时）：色系、明度档、颜色和每个区域用哪一种；off 时为 None
        "palette_design": palette_design,
        # 描线统计（line_mode="outline" 时）：线总长、材质边与阴影边画线的长度比例、路径数和长度、内部线的取舍；否则为 None
        "outline_stats": layers["outline_stats"],
        # 边界整理统计（tidy_scale > 0 时）：改动的像素、有支持的边界比例、并掉的岬角、撤销和消失的区域数；否则为 None
        "tidy_stats": layers["tidy_stats"],
        "params": asked,
        "cache": hits,
        "timings_ms": {
            "saliency": scene["timings_ms"]["saliency"],
            "routing": scene["timings_ms"]["routing"],
            "palette": scene["timings_ms"]["palette"],
            "palette_design": round(palette_ms, 2),
            "tidy": round(layers["ms"]["tidy"], 2),
            "geometry": round(layers["ms"]["geometry"], 2),
            "outline": round(layers["ms"]["outline"], 2),
            "stage3": round(elapsed, 2),
        },
        "size": {"width": disp_w, "height": disp_h},
    }


def _work_size(width: int, height: int, longest: int = 896) -> tuple[int, int]:
    long_side = max(width, height)
    if long_side <= longest:
        return width, height
    scale = longest / float(long_side)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _saliency(lab, w_tex, energy, source_key: str | tuple[str, str], work_size: tuple[int, int]):
    key = (source_key, work_size)
    if source_key:
        with _LOCK:
            found = _SALIENCY.get(key)
            if found is not None:
                _SALIENCY.move_to_end(key)
                return found, True
    field = compute_saliency(lab, w_tex, energy)
    if source_key:
        with _LOCK:
            _SALIENCY[key] = field
            _SALIENCY.move_to_end(key)
            while len(_SALIENCY) > _LIMIT:
                _SALIENCY.popitem(last=False)
    return field, False


def _routing(paths, lab, saliency, display_size, source_key: str | tuple[str, str], paths_key: str):
    key = (source_key, paths_key, lab.shape)
    if source_key and paths_key:
        with _LOCK:
            found = _ROUTE.get(key)
            if found is not None:
                _ROUTE.move_to_end(key)
                return found, True
    measured = measure(paths, lab, saliency, display_size)
    if source_key and paths_key:
        with _LOCK:
            _ROUTE[key] = measured
            _ROUTE.move_to_end(key)
            while len(_ROUTE) > _LIMIT:
                _ROUTE.popitem(last=False)
    return measured, False


def _partition_key(params: dict) -> tuple:
    extra = tuple(round(float(params[key]), 5) for key in (*MT_DEFAULTS, *TN_DEFAULTS)) if params["partition_mode"] == "material" else ()
    if params["partition_mode"] in ("tone", "auto"):
        extra = (ILLUSTRATION_TONE_VERSION if params["preset"] in ILLUSTRATION_PRESETS else 0,
                 *(round(float(params[key]), 5) for key in (*MT_DEFAULTS, *TN_DEFAULTS, *TS_DEFAULTS, *objectmap.OB_EXTRACT)))
    return (
        params["partition_mode"],
        bool(params["photo_detail"]),
        *(round(float(params[key]), 4) for key in RD_DEFAULTS),
        *extra,
        round(float(params["bg_simplify"]), 4),
        round(float(params["fg_detail"]), 4),
        int(params["palette_k"]),
        round(float(params["dust_scale"]), 4),
        round(float(params["albedo_group"]), 4),
        round(float(params["shade_threshold"]), 4),
    )


def _regions(lab, saliency, measured, params, source_key: str, paths_key: str, work_size: tuple[int, int], energy_norm,
             source_rgb=None, objects=None):
    key = (source_key, paths_key, work_size, source_rgb is not None, *_partition_key(params))
    if source_key and paths_key:
        with _LOCK:
            found = _REGION.get(key)
            if found is not None:
                _REGION.move_to_end(key)
                return found, True
    token = (source_key, paths_key, work_size, round(float(params["dust_scale"]), 4)) if source_key and paths_key else None
    mode = params["partition_mode"]
    auto = None
    if mode == "auto":
        # 按图选择（P-3）：两个连续统计量的得分，见 stage3/autoselect.py；决定和依据记进 extraction["auto"]
        auto = autoselect.choose(source_rgb, lab)
        mode = auto["chosen"]
    build_partition = {"material": build_material, "tone": build_tone, "rd": build_rd}.get(mode, build_legacy)
    # tone 分区与 material 用同样的输入（原图、影调校正），输出结构也相同
    uses_raw = mode in ("material", "tone")
    extra = {}
    if uses_raw and source_rgb is not None:
        extra["raw_lab"] = _source_lab(source_rgb, work_size)
    curve = None
    if uses_raw:
        # 影调校正（P-2）：曲线按原图的明度分布定；恒等时为 None，整段跳过
        curve = tone_curve.plan(extra.get("raw_lab", lab), params)
    if curve is not None:
        # 分区在校正过的副本上做，原图作为 paint_*（取色、线性光照比的阴影检验）
        extra["paint_lab"], extra["paint_raw"] = lab, extra.get("raw_lab")
        if "raw_lab" in extra:
            extra["raw_lab"] = curve.apply(extra["raw_lab"])
        if token is not None:
            # 过分割的缓存跟着曲线走（同一张图换强度或斜率上下限，曲线就不同）
            token = (*token, "tone", curve.key())
    if objects is not None and mode == "tone":
        extra["objects"] = objects
    partition = build_partition(
        lab if curve is None else curve.apply(lab),
        saliency,
        dam_polylines(measured),
        params,
        energy_norm=energy_norm,
        cache_token=token,
        **extra,
    )
    if curve is not None and partition.get("extraction") is not None:
        partition["extraction"]["tone"] = curve.summary()
    if auto is not None and partition.get("extraction") is not None:
        partition["extraction"]["auto"] = auto
    if source_key and paths_key:
        with _LOCK:
            _REGION[key] = partition
            _REGION.move_to_end(key)
            while len(_REGION) > _LIMIT:
                _REGION.popitem(last=False)
    return partition, False


def _source_lab(rgb: np.ndarray, work_size: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(rgb)
    arr = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else arr.astype(np.float32)
    if (arr.shape[1], arr.shape[0]) != work_size:
        arr = cv2.resize(arr, work_size, interpolation=cv2.INTER_AREA)
    return srgb_to_oklab(np.clip(arr[..., :3], 0.0, 1.0))


def _geometry(partition, params, display_size, source_key: str, paths_key: str, work_size: tuple[int, int], raw: bool = False,
              lab=None):
    key = (
        source_key,
        paths_key,
        work_size,
        raw,
        display_size,
        *_partition_key(params),
        *palette_key(params),
        int(params["detail_level"]),
        round(float(params["shape_fit_tol"]), 3),
        params["geometry_mode"],
        round(float(params["geo_scale"]), 3),
        bool(params["geo_align"]),
        bool(params["geo_curved"]),
        int(params["geo_fit"]),
        round(float(params["geo_ease"]), 3),
        *redraw.key(params),
        *tidy_key(params),
        *objectmap.key(params),
    )
    if source_key and paths_key:
        with _LOCK:
            found = _GEOM.get(key)
            if found is not None:
                _GEOM.move_to_end(key)
                return (*found, True)
    if params["geometry_mode"] == "arcs":
        options = {"geo_scale": float(params["geo_scale"]) * redraw.stretch(params), "geo_align": bool(params["geo_align"]),
                   "arc_tuck_simplify": bool(params["tidy_hidden"]), "geo_thin": float(params["tidy_fit_thin"]),
                   # 整理过的标签图交汇处常有近乎相切的弧：交叉检查按导出时取整后的坐标做（未整理时保持旧行为，输出逐位不变）
                   "geo_round_check": float(params["tidy_scale"]) > 0,
                   "geo_curved": bool(params["geo_curved"]), "geo_fit": int(params["geo_fit"]),
                   "geo_ease": float(params["geo_ease"]),
                   "arc_tuck_only": partition.get("below") is not None}
        if float(params["tidy_boost"]) > 0 and lab is not None:
            # 按证据放宽概括尺度：每段弧每个角点的边缘支持度（见 stage3/tidy.py）
            options["tidy_boost"] = float(params["tidy_boost"])
            options["arc_support"] = support_for(partition["labels"], lab, params)
        shapes, ground, stats, arc_data = arc_geometry.build_shapes(partition, float(params["shape_fit_tol"]), display_size, options)
    else:
        shapes, ground, stats = build_shapes(partition, float(params["shape_fit_tol"]), display_size)
        arc_data = None
    if source_key and paths_key:
        with _LOCK:
            _GEOM[key] = (shapes, ground, stats, arc_data)
            _GEOM.move_to_end(key)
            while len(_GEOM) > _GEOM_LIMIT:
                _GEOM.popitem(last=False)
    return shapes, ground, stats, arc_data, False


def _tidy(partition, lab, params, display_size, source_key: str, paths_key: str, work_size: tuple[int, int], raw: bool, measured=None):
    if float(params["tidy_scale"]) <= 0 or int(params["tidy_iters"]) <= 0:
        return partition, None
    key = (source_key, paths_key, work_size, raw, display_size, *_partition_key(params), *palette_key(params), int(params["detail_level"]), *tidy_key(params),
           *redraw.key(params), *objectmap.key(params))
    if source_key and paths_key:
        with _LOCK:
            found = _TIDY.get(key)
            if found is not None:
                _TIDY.move_to_end(key)
                return found
    found = tidy_partition(partition, lab, {**params, "tidy_scale": float(params["tidy_scale"]) * redraw.stretch(params)}, display_size, measured)
    if source_key and paths_key:
        with _LOCK:
            _TIDY[key] = found
            _TIDY.move_to_end(key)
            while len(_TIDY) > _GEOM_LIMIT:
                _TIDY.popitem(last=False)
    return found


def _fit_preview(rgb: np.ndarray, size: tuple[int, int], nearest: bool) -> np.ndarray:
    width, height = size
    if rgb.shape[1] == width and rgb.shape[0] == height:
        return np.ascontiguousarray(rgb)
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA if rgb.shape[1] > width else cv2.INTER_LINEAR
    return cv2.resize(rgb, (width, height), interpolation=interp)


def _heatmap(saliency: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    field = saliency
    if field.shape[1] != width or field.shape[0] != height:
        field = cv2.resize(field, (width, height), interpolation=cv2.INTER_LINEAR)
    gray = np.clip(np.round(field * 255.0), 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)


def _coerce(key: str, value, fallback):
    try:
        if key in {"show_bg_shapes", "show_fg_shapes", "show_strokes", "geo_align", "geo_curved"}:
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)
        if key == "line_color_mode":
            text = str(value).strip().lower()
            return text if text in {"colored", "black", "none"} else fallback
        if key == "partition_mode":
            text = str(value).strip().lower()
            return text if text in _MODES else fallback
        if key == "geometry_mode":
            text = str(value).strip().lower()
            return text if text in {"arcs", "stack"} else fallback
        if key == "palette_mode":
            text = str(value).strip().lower()
            return text if text in PAL_MODES else fallback
        if key == "pal_shade":
            text = str(value).strip().lower()
            return text if text in SHADE_MODES else fallback
        if key == "line_mode":
            text = str(value).strip().lower()
            return text if text in LINE_MODES else fallback
        if key == "objects_model":
            text = str(value).strip().lower()
            return text if text in objectmap.OB_MODELS else fallback
        if key == "line_color":
            text = str(value).strip().lower()
            return text if text in LINE_COLORS else fallback
        if key == "ink_ref":
            return inks.tidy(value)
        if key == "grade_ref":
            return ",".join(grading.parse_palette(value))
        if key == "pal_merge":
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)
        if key in _INTS:
            lo, hi = _RANGES[key]
            return int(min(hi, max(lo, round(float(value)))))
        lo, hi = _RANGES[key]
        return float(min(hi, max(lo, float(value))))
    except (TypeError, ValueError):
        return fallback

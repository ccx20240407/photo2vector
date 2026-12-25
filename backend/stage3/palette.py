"""配色（D-2）：在分区和几何之间，把每个区域的颜色换成一套小而有组织的调色盘。

- 一：色系。受光（固有色）区域的颜色按面积 × 主体度加权，在按明度归一的色品平面上凝聚聚类；
  色度太低的另成中性色系。色系数由数据决定，不超过 pal_families。
- 二：明度档。每个色相组内按明度做加权的一维最优分段（k-means / Jenks），不超过 pal_steps 档，
  相邻两档的明度差至少 pal_step_gap，相近的颜色并成一档；组内各色系共用这几档明度。
- 三：每个（色系, 明度档）一种颜色，色相、色度取成员的加权中位数，全图同一档同一种颜色。
- 四：色度整理：彩色档的色度乘 1 + pal_chroma，并且不低于 pal_chroma_floor（干净而不发灰）；中性色不动。
  超出 sRGB 色域时在 OKLab 里只降色度。重新分配（七）之后颜色取成员的颜色，这一步的提纯只在离区域不远时留下。
- 五：阴影块（material 分区的 kind=shade）不按像素取色，按所属材质推出：darken 同色系更暗的一档；
  cool 向统一的阴影色相（pal_shadow_hue）偏移，所有阴影共用一个阴影色系。重新分配（七）时 darken 阴影可以换色，
  但仍与所属材质配到的颜色同一色相（_SHADE_HUE 内）、并且暗至少半档。
- 六：点睛色：小而鲜艳（或主体度高）、离所有调色盘颜色都远的区域保留自己的颜色，最多 pal_accents 个。
- 七：总色数（D-8 改写）：预算 = 不同固有色数 + 4，硬上限 = min(pal_colors, 7 × 画面里的色相组数)（色相少、只差明暗的画面用不满 20 种）。
  1. 收紧：配到的颜色离区域自己的颜色超过 pal_close 的区域，改配到 pal_close 以内最近的颜色，没有就自成一种；
  2. 合并到预算：按 Ward 代价（色相差加倍、跨色系再加大，先并同一色系里只差明暗的颜色），
     不让原来保真的成员中性 / 彩色互换或明度出界的合并优先；
  3. 重新分配（pal_refine 轮，颜色数不变）：区域改配到最近的颜色（原来保真、与邻居分得清、阴影 / 细节关系满足的，
     换了也要满足），颜色取成员按面积的均值（色度取成员色度的均值，不因色相平均发灰）；再把用处最小的颜色挪到偏得最远的区域上
     （最多 pal_swaps 次，误差不降就撤回，不许让色相组的明度档数超过 pal_steps + 1）。改色同样不许让明度档数超过这个数；
  4. 白、灰救回：重新分配后中性 / 彩色互换或明度差超过界限 _RESCUE_L 倍的区域改配到同类的颜色，没有就自成一种。
  （T-4）颜色的类别跟着颜色走（_Tags）：色度低于 pal_neutral 的是中性色，否则是彩色、色度不低于 pal_chroma_floor；
  合并到预算之后、救回之后、细节之后，每片色相（色相连成一片的色相组，_LINK_HUE）收回 pal_steps + 1 档明度（_cap_levels），
  重新分配不许再超过。之前收紧、合并、救回都不看明度档，档数落在 6、7、8 之间随参数跳。
  细节配好后（九）再重新分配一遍，细节与父区域的关系、细节的严格保真界限照样要满足。
  （D-8 之前合并只在「会让成员不保真」的合并之间比代价：保真界限很宽，界内的合并再远也算免费，
  调色盘因此比同样颜色数的 k-means 多丢 4 个点的像素。）
- 八：重新上色后，相邻、同色、且不隔着材质边（阴影边；rd 分区没有边界类型，只看相邻）的区域并成一块。
  做了去无边色块（pal_fuse > 0、分区记了边缘支持）又不描轮廓线时，材质边两侧同色的也并（画出来本来看不出边）。
- 去无边色块（T-3，pal_fuse，配色之前，palette_mode=off 时也做，见 fuse）：缓渐变上没有真实边缘的色带并成一块、
  小而与周围差不多的杂斑并给邻居；依据是提取记在每条边界上的边缘支持（tonesplit.mark_support）。
- 相邻：提取时颜色分得清的两个相邻区域（色差至少 pal_adj_de；主要差在明暗、又没有线稿隔开的至少 pal_keep_de），配色后色差至少保住提取时的 pal_adj_keep 倍、明暗方向不反
  （不把头发配成皮肤的颜色）：拟合明度档后，不满足的一侧换档或自成一档；重新分配时，原来分得清的一对换色后也要分得清；
  同色化（_unify）不拆这样的一对，也不把区域改配到离它自己的颜色超过 _UNIFY_DE 的颜色。
- 九：细节层（两轮提取的第二轮）的细节最后单独检查：细节和它的父区域用严格的保真界限（不因面积小放宽、不多提色度），
  细节与父区域配色后明暗方向不反、对比不低于提取时的 0.7 倍；不满足时先复用满足条件的已有颜色，没有才另开一种。
"""

from __future__ import annotations

import copy
import heapq
import math
import time

import numpy as np

from color_space import oklab_to_srgb
from stage3.edge_routing import lab_to_hex
from stage3.objectmap import of_regions as object_ids

# palette_mode：off（默认）原样输出分区的颜色；design 按上面的步骤配色。
# pal_families 最多几个彩色色相组（中性色另算），pal_family_hue、pal_family_sat 两个色系至少差这么多色相（度）或饱和度（C/L 之比）才分开，pal_group_hue 色相相距不到它的色系归入同一色相组（共用明度档）；pal_steps 每个色系最多几档明度（中性色系多一档：黑、白之间两种灰）；
# pal_step_gap 相邻明度档的最小明度差；pal_colors 总色数上限；pal_neutral 色度低于它算中性色；
# pal_chroma 彩色的色度提升比例（越灰提得越多，色度 0.15 以上不提），pal_chroma_floor 彩色档的最低色度；pal_shade 阴影策略 darken / cool；
# pal_shadow_hue、pal_shadow_mix cool 策略的阴影色相（OKLab 度）和向它偏移的比例；
# pal_accents 点睛色个数上限，pal_accent_de 区域颜色离调色盘至少这么远才算点睛色候选；
# pal_keep_de 相邻的不同材质原色差至少这么大时，配色后不许同色（0 关闭）；pal_merge 是否合并同色相邻区域；
# pal_hue_tol 彩色区域配色后与提取色的最大色相差（度），色度也不许掉到一半以下（180 关闭）；
# pal_fid_de、pal_fid_l 配色后与提取色的最大 OKLab 色差、最大明度差（小区域放宽、主体收紧，见 _Fidelity；1 即关闭），
# pal_fid_c 彩色区域配色后色度最多掉多少（比例）；pal_step_fit 定明度档数时每个区域的明度容差占 pal_fid_l 的比例；
# pal_detail_colors 细节层的细节复用不了已有颜色时，总色数在 pal_colors 之上最多再加几种；
# pal_adj_de 相邻区域的提取色差至少这么大时（主要差在明暗、又没有线稿隔开的两块要到 pal_keep_de），配色后要保住其中的 pal_adj_keep 倍
# （不低于 _ADJ_FLOOR）、明暗方向不反（0 关闭）；
# pal_close 凑总色数之前，离配到的颜色超过它的区域改配到它以内最近的颜色，没有就自成一种（0 关闭）；
# pal_refine 颜色数定下后重新分配的轮数（0 关闭），pal_swaps 其中「挪一种颜色」的次数上限（D-8）；
# pal_fuse 去无边色块（T-3，在配色之前，palette_mode=off 时也做）：相邻两块之间的边界大部分长度上没有真实的边时并成一块，
#   并后的颜色离每个成员自己的颜色最多这么远（OKLab；0 关闭）。只对记了边缘支持的分区（色调分离）起作用。
# pal_tex 去无边色块在纹理区放宽（T-4）：两侧都是纹理时，边界要几乎整条有支持（_FUSE_TEX_SUPPORT）才算轮廓；
#   纹理里的碎块面积门槛和代价预算乘 1 + pal_tex × 纹理强度，周边的边缘支持不再加重代价
#   （厚涂的笔触、毛毡、碎石里的小块处处「有边」，但那是纹理，不是轮廓）；0 关闭。只对记了纹理强度的分区（色调分离）起作用。
# pal_apart 两样东西不配成同色（C-1）：提取有这么大的把握认为边界两侧是两样东西（边界上的 apart，见 stage3/cues.py）时，
#   去无边色块不并它们，配色后也要看得出差别；0 关闭。只对记了 apart 的分区（开了综合线索的色调分离）起作用。
# pal_tint 配色后色味最多偏多少（a、b 平面上的距离；0 关闭）：色相角的界限（pal_hue_tol）对淡的、暗的颜色几乎不起作用，
#   米色的地会配成浅蓝、深褐的头发会配成墨绿。重绘（S-2）用：块大、颜色少，这种错一眼就看得到。
PAL_DEFAULTS = {
    "palette_mode": "off",
    "pal_families": 6,
    "pal_family_hue": 25.0,
    "pal_family_sat": 1.35,
    "pal_group_hue": 40.0,
    "pal_steps": 5,
    "pal_step_gap": 0.07,
    "pal_colors": 20,
    "pal_budget": 0,
    "pal_detail_colors": 6,
    "pal_neutral": 0.02,
    "pal_chroma": 0.25,
    "pal_chroma_floor": 0.035,
    "pal_shade": "darken",
    "pal_shadow_hue": 265.0,
    "pal_shadow_mix": 0.85,
    "pal_accents": 4,
    "pal_accent_de": 0.10,
    "pal_keep_de": 0.05,
    "pal_merge": True,
    "pal_hue_tol": 20.0,
    "pal_fid_de": 0.10,
    "pal_fid_l": 0.08,
    "pal_fid_c": 0.3,
    "pal_step_fit": 0.5,
    "pal_adj_de": 0.035,
    "pal_adj_keep": 0.5,
    "pal_close": 0.03,
    "pal_refine": 20,
    "pal_swaps": 10,
    "pal_fuse": 0.0,
    "pal_tex": 0.0,
    "pal_apart": 0.0,
    "pal_tint": 0.0,
}

PAL_RANGES = {
    "pal_families": (1, 12),
    "pal_family_hue": (1.0, 180.0),
    "pal_family_sat": (1.01, 10.0),
    "pal_group_hue": (1.0, 180.0),
    "pal_steps": (1, 8),
    "pal_step_gap": (0.0, 0.5),
    "pal_colors": (2, 64),
    "pal_budget": (0, 64),
    "pal_detail_colors": (0, 64),
    "pal_neutral": (0.0, 0.1),
    "pal_chroma": (0.0, 2.0),
    "pal_chroma_floor": (0.0, 0.2),
    "pal_shadow_hue": (0.0, 360.0),
    "pal_shadow_mix": (0.0, 1.0),
    "pal_accents": (0, 16),
    "pal_accent_de": (0.0, 1.0),
    "pal_keep_de": (0.0, 1.0),
    "pal_hue_tol": (1.0, 180.0),
    "pal_fid_de": (0.01, 1.0),
    "pal_fid_l": (0.01, 1.0),
    "pal_fid_c": (0.0, 1.0),
    "pal_step_fit": (0.1, 10.0),
    "pal_adj_de": (0.0, 1.0),
    "pal_adj_keep": (0.0, 1.0),
    "pal_close": (0.0, 1.0),
    "pal_refine": (0, 100),
    "pal_swaps": (0, 100),
    "pal_fuse": (0.0, 0.3),
    "pal_tex": (0.0, 20.0),
    "pal_apart": (0.0, 1.0),
    "pal_tint": (0.0, 0.5),
}
PAL_INTS = {"pal_families", "pal_steps", "pal_colors", "pal_budget", "pal_detail_colors", "pal_accents", "pal_refine", "pal_swaps"}
PAL_MODES = {"off", "design"}
SHADE_MODES = {"darken", "cool"}

_CLEAN_REF = 0.15  # 色度提升在这个色度处减到 0
_SHADOW_CHROMA = 0.07  # cool 策略阴影色的最低色度（太低就成了灰色，不是冷色）
_SHADE_HUE = 35.0  # 阴影块与所属材质的最大色相差（度）
_DARK_FLOOR = 0.15  # 阴影不压到比这更暗的新一档（近黑的材质不再分阴影色）
_DOMINANT = 0.4  # 权重占这么多的色相组算主色，多给一档明度
_HUE_WEIGHT = 2.0  # 总色数超限时，色相差在合并代价里的权重
_CROSS_FAMILY = 1.6  # 总色数超限时，跨色系合并的距离乘数
_KEEP_LEN = 0.03  # 相邻材质的公共边界至少这么长（占对角线）才要求配色后仍分得清
_ACCENT_AREA = 0.03  # 点睛色区域的面积上限（占画布）
_ACCENT_CHROMA = 0.08  # 点睛色的最低色度（或主体度 ≥ 0.6）
_HUE_STAT_C = 0.04  # 统计色相偏移时，提取色度不低于它的区域算彩色
_BIG_SHADE = 0.15  # cool 策略下面积超过画布这么多的「阴影」按 darken 处理（多半是背景，不是投影）
_FID_SMALL = 0.003  # 面积小于画布这么多的区域，保真界限随面积放宽
_FID_RELAX = 0.5  # 面积趋于 0 时界限放宽的比例
_FID_TIGHT = 0.2  # 主体度为 1 时界限收紧的比例
_FID_DH = 0.5  # ΔH 界限占色差界限的比例
_WHITE_L = 0.9  # 明度不低于它的中性色算白
_BUDGET_EXTRA = 4  # 预算 = 不同固有色数 + 这么多（阴影档、点睛色的余量）
_BUDGET_MIN = 8  # 预算下限
_GROUP_MIN = 0.03  # 色相组的大色块面积占画布至少这么多才算画面里的一个色系
_PER_GROUP = 7  # 每个色系的颜色数：一列明度档（pal_steps，中性色或主色系多一档）再加一种阴影 / 点睛的余量
_SHARE_DE = 0.05  # 修补时，别的色相组里与区域色差小于它的档也可以用（几乎同色，不必另开一档）
_DET_SCALE = 0.75  # 细节的保真界限是普通区域的这么多倍（不因面积小放宽）
_DET_LIFT, _DET_LIFT_ABS = 0.25, 0.01  # 细节及其父区域配色后的色度最多是 提取色度 ×(1 + _DET_LIFT) + _DET_LIFT_ABS
_DET_KEEP = 0.7  # 细节与父区域配色后的对比（ΔE）至少是提取时的这么多倍
_DET_FLOOR = 0.05  # 且不低于它（比提取时还小的除外）
_DET_DIR = 0.02  # 提取时明度差超过它的细节，配色后明暗方向不许反
_ADJ_LEN = 0.005  # 相邻两块的公共边界至少这么长（占对角线）才要求配色后保住差别（pal_adj_de）
_ADJ_FLOOR = 0.025  # 相邻两块配色后的色差至少保住这么多（比提取时还小的除外）
_ADJ_VISIBLE, _ADJ_GONE = 0.035, 0.015  # 统计用：提取色差不小于前者、配色后小于后者的相邻对算「边界消失」
_APART_DE = 0.02  # 两样东西（pal_apart）的提取色差至少这么大，才要求配色后分得清：再小就本来看不出差别
_ADJ_SAL = 0.5  # 主要差在明暗的相邻两块，有线稿隔开、且至少一侧主体度不低于它，才按 pal_adj_de 算分得清
_ADJ_REUSE = 0.01  # 拆开相邻两块时，复用的档离区域的颜色最多比原来远这么多，否则自成一档
_ADJ_LOSS = 0.1  # 相邻一对的权重 = 较轻一块的权重 × 它（决定 _keep_contrast 先处理哪一对、统计「仍分得清」的比例）
_SWAP_CAP = 0.04  # 挪一种颜色时的目标：Σ 面积 × min(色差, 它)²（偏得再远也只算到这里：一块已经认不出来，不必为它牺牲别的）
_LEVEL_DE = 0.035  # 数一个色相组有几档明度时，明度差小于它的算同一档（T-4：0.04 → 0.035，一档里的颜色明度相差不到 0.035，
# 渲染成 8 位色、相近颜色并成一种之后仍落在同一档里）
_ORDER_L = 0.04  # 收明度档时，提取时明度差至少这么大的相邻两块对齐后仍要明暗分开（差不少于它的一半）、方向不反
_LINK_HUE = 45.0  # 数明度档时，色相从小到大相邻两个色系差不超过它的色相组连成一片一起数（T-4：色相连成一片的几组，看上去是一个色系）
_RESCUE_L = 1.25  # 重新分配后明度差超过明度界限的这么多倍（或中性 / 彩色互换）的区域要改配（_rescue）
_UNIFY_DE = 0.04  # 同色化（_unify）改配后离区域的颜色最多这么远（原来更远的除外）


def key(params: dict) -> tuple:
    """缓存键：配色参数。"""
    if params.get("palette_mode", "off") != "design":
        return ("off", *(round(float(params.get(name, 0.0)), 5) for name in ("pal_fuse", "pal_tex", "pal_apart")))
    # 做了去无边色块又不描轮廓线时，材质边两侧同色的也并（见 design 里的 cross）：结果取决于描不描轮廓线，要进缓存键，
    # 否则同一张图在勾线平涂与无线平涂之间切换会拿到对方的配色结果
    cross = float(params.get("pal_fuse", 0.0)) > 0 and params.get("line_mode") != "outline"
    return tuple(
        params[name] if isinstance(params[name], str) else round(float(params[name]), 5) for name in PAL_DEFAULTS
    ) + (bool(cross),)


def design(partition: dict, params: dict) -> tuple[dict, dict | None]:
    """返回 (重新上色的分区, palette_design)。palette_mode=off 时原样返回分区和 None。不修改传入的分区。"""
    opts = {**PAL_DEFAULTS, **{name: params[name] for name in PAL_DEFAULTS if name in params}}
    partition = fuse(partition, float(opts["pal_fuse"]), float(opts["pal_tex"]), float(opts["pal_apart"]))
    if opts["palette_mode"] != "design":
        return partition, None
    started = time.perf_counter()
    labels = partition["labels"]
    area = np.asarray(partition["area"], np.float64)
    count = len(area)
    alive = area > 0
    total = float(area.sum()) or 1.0
    color = np.asarray(partition["fill"], np.float64).copy()
    sal = np.clip(np.asarray(partition["saliency"], np.float64), 0.0, 1.0)
    extraction = partition.get("extraction")
    kinds = ["material"] * count
    parent = list(range(count))
    if extraction is not None:
        for item in extraction["regions"]:
            kinds[item["id"]] = item["kind"]
            parent[item["id"]] = int(item["material"])
    # 细节层（两轮提取的第二轮）：细节照常参与调色盘的设计，最后再按与父区域的关系检查、改配（见 _place_details）
    dparent = np.full(count, -1, np.int64)
    dlevel = np.zeros(count, np.int64)
    if extraction is not None:
        for item in extraction["regions"]:
            if item.get("layer") == "detail" and int(item.get("parent", -1)) >= 0:
                dparent[item["id"]] = int(item["parent"])
                dlevel[item["id"]] = int(item.get("detail_level", 1))
    is_detail = (dparent >= 0) & alive & (alive[np.maximum(dparent, 0)])
    # 细节的父区域（大色块）是细节的底色：也不许因面积小放宽、不许多提色度，免得底色跑偏（如褐色的头被配成红色）；
    # 只有细节层存在时才有，去掉细节（detail_level=0）时不起作用
    is_parent = np.zeros(count, bool)
    is_parent[dparent[is_detail]] = True
    is_parent &= ~is_detail
    alive_all = alive
    share = area / total
    weight = share * (0.25 + sal)
    chroma = np.hypot(color[:, 1], color[:, 2])
    neutral_c = float(opts["pal_neutral"])
    shade_mode = opts["pal_shade"] if opts["pal_shade"] in SHADE_MODES else "darken"
    # 阴影块与所属材质色相差太远（分区把一块别的东西当成了阴影）时按独立材质处理，不推出颜色，免得换掉色相
    is_shade = np.array(
        [kinds[i] == "shade" and parent[i] != i and alive[parent[i]] and _same_hue(color[i], color[parent[i]]) for i in range(count)]
    )
    cool = np.zeros(count, bool)
    if shade_mode == "cool":
        cool = is_shade & (share <= _BIG_SHADE) & (area <= 1.5 * np.maximum(area[np.asarray(parent)], 1.0))

    # 一：色系（阴影块跟所属材质走同一色系，不参与色相聚类）
    lit = alive & ~is_shade
    family = np.full(count, -2, np.int64)  # -1 中性，≥0 彩色色系，-2 未定
    chromatic = lit & (chroma >= neutral_c)
    family[lit & ~chromatic] = -1
    hue = np.degrees(np.arctan2(color[:, 2], color[:, 1])) % 360.0
    fam_group = np.zeros(0, np.int64)
    if np.any(chromatic):
        family[chromatic], fam_group = _families(
            color[chromatic],
            weight[chromatic],
            int(opts["pal_families"]),
            float(opts["pal_family_hue"]),
            float(opts["pal_family_sat"]),
            float(opts["pal_group_hue"]),
        )
    fam_hue = np.array([_circ_mean(hue[family == f], weight[family == f]) for f in range(int(family.max()) + 1)])
    for i in np.where(is_shade)[0]:
        family[i] = family[parent[i]] if family[parent[i]] != -2 else -1
    group_share = _group_shares(family, fam_group, share, alive & ~is_detail)

    # 保真：每个区域配到的颜色必须仍认得出是它自己的颜色（见 _Fidelity）；cool 阴影按设计换色相，不查
    faithful = _Fidelity(color, share, sal, is_shade, parent, alive_all & ~cool, opts, is_detail, is_parent)

    # 二、三：明度档与档色；点睛色先剔掉再算一次
    accent = np.zeros(count, bool)
    # 定档数时只看面积不小于 _FID_SMALL 的区域（零星小块离档太远时由保真修补处理）
    step_tol = np.where(share >= _FID_SMALL, faithful.tol_l * float(opts["pal_step_fit"]), np.inf)
    for _round in range(2):
        entries, entry_of = _steps(color, weight, family, alive & ~accent & ~cool, fam_group, opts, step_tol)
        if _round == 1:
            break
        accent = _accents(color, chroma, share, sal, weight, entries, entry_of, lit & ~accent, opts)
        if not np.any(accent):
            break
    # 相邻的不同材质原本分得清、配色后却同色时拆开（不抹掉结构）
    pairs = _pairs(labels, extraction)
    diag = math.hypot(*labels.shape)
    conflicts = [
        (a, b, length)
        for a, b, kind, length in pairs
        if kind != "shadow" and alive[a] and alive[b] and length >= _KEEP_LEN * diag
        and _de(color[a], color[b]) >= float(opts["pal_keep_de"])
    ]
    parted = _parted(extraction, float(opts["pal_apart"]))
    listed = {(min(a, b), max(a, b)) for a, b, _length in conflicts}
    conflicts += [
        (a, b, length)
        for a, b, _kind, length in pairs
        if (min(a, b), max(a, b)) in parted and (min(a, b), max(a, b)) not in listed
        and alive[a] and alive[b] and length >= _ADJ_LEN * diag and _de(color[a], color[b]) >= _APART_DE
    ]
    # 相邻、提取时分得清的两块：配色后要保住差别（见 _Keeps）；上面的 conflicts 也在其中（至少不许同色）
    # 线稿隔开的不同材质（主体上的）：主要差在明暗也算分得清
    lined = frozenset(
        (min(int(item["a"]), int(item["b"])), max(int(item["a"]), int(item["b"])))
        for item in (extraction["boundaries"] if extraction is not None else ())
        if item.get("lined") and item["type"] == "material" and max(sal[int(item["a"])], sal[int(item["b"])]) >= _ADJ_SAL
    )
    keeps = _Keeps(color, weight, pairs, conflicts, alive & ~cool, diag, opts, is_shade, parent, lined, parted)
    for entry in entries:
        _finish(entry, opts)
    _repair(entries, entry_of, color, weight, lit & ~accent & ~cool, faithful, opts)
    _keep_contrast(entries, entry_of, color, weight, keeps, faithful, opts)
    # 五：阴影
    # darken 策略的全部阴影，以及 cool 策略下被排除的大块「阴影」，都按同色系压暗
    if np.any(is_shade & ~cool):
        _darken_shades(entries, entry_of, color, weight, is_shade & ~cool, parent, opts)
        _repair(entries, entry_of, color, weight, is_shade & ~cool, faithful, opts)
    if np.any(cool):
        _cool_shades(entries, entry_of, color, weight, cool, parent, opts)
    # 六：点睛色（相近的并成一种）
    for i in sorted(np.where(accent)[0], key=lambda j: -weight[j]):
        hit = None
        for e, entry in enumerate(entries):
            if entry["role"] == "accent" and _de(entry["lab"], color[i]) < 0.06:
                hit = e
                break
        if hit is None:
            entries.append({"family": -3, "step": 0, "lab": color[i].copy(), "weight": 0.0, "role": "accent"})
            hit = len(entries) - 1
        entries[hit]["weight"] += float(weight[i])
        entry_of[i] = hit
    # 四：色度整理（点睛色、中性色不动；每个条目只整理一次）
    for entry in entries:
        _finish(entry, opts)
    # 七：总色数
    # 阴影块与受光部也不该因为凑色数被并成同色
    shade_pairs = [(int(i), int(parent[i]), 0.0) for i in np.where(is_shade)[0]]
    distinct = _distinct(color, share, sal, lit & np.array([k == "material" for k in kinds]), faithful)
    # 硬上限跟着色相的种类走：每个占画面 _GROUP_MIN 以上的色相组（中性色算一组）给 _PER_GROUP 种颜色。
    # 两三个色系的画面（暗调单色的骑士、罐子、毛毡狼）不再因为只差明暗的区域多而用满 pal_colors
    hue_groups = sum(1 for v in group_share.values() if v >= _GROUP_MIN)
    hard = int(min(int(opts["pal_colors"]), max(_BUDGET_MIN, _PER_GROUP * hue_groups)))
    budget = int(opts["pal_budget"]) or _auto_budget(distinct, hard)
    budget = min(budget, hard)
    movable = alive & ~cool & ~accent
    # 收紧：明度档、色系定下的颜色离区域自己的颜色可以很远（保真界限是「认得出」，不是「看不出差别」）。
    # 凑总色数之前先让每个区域落在离自己不超过 pal_close 的颜色上，合并从这套细的颜色开始（阴影块的颜色由所属材质推出，不收紧）
    if float(opts["pal_close"]) > 0.0:
        _tighten(entries, entry_of, color, weight, movable & ~is_shade, float(opts["pal_close"]), float(opts["pal_neutral"]))
    entries, entry_of = _budget(entries, entry_of, budget, conflicts + shade_pairs, faithful)
    # 收紧、合并挪过颜色：类别（中性 / 彩色、色系、色相组）按现在的颜色重记，每个色相组收回 pal_steps + 1 档明度（T-4）。
    # 之后的重新分配不许再超过这个档数（_refine），所以组织（色系 × 明度档）从这里起是成立的。
    # 对齐明度不许把提取时分得清、合并后仍分得清的相邻两块配成分不清（保真由之后的重新分配、救回修补）
    tags = _Tags(fam_hue, fam_group, opts)
    tags.settle(entries)
    steps_cap = int(opts["pal_steps"]) + 1
    # 相邻两块提取时明暗分得开（明度差至少 _ORDER_L）的，对齐后明暗方向不许反、也不许变成同一明度
    near: dict[int, list[int]] = {}
    for a, b, _kind, _length in pairs:
        if alive[a] and alive[b] and abs(color[a][0] - color[b][0]) >= _ORDER_L:
            near.setdefault(a, []).append(b)
            near.setdefault(b, []).append(a)

    def ordered(i, lab):
        for j in near.get(int(i), ()):
            other = entries[int(entry_of[j])]["lab"] if entry_of[j] >= 0 else color[j]
            if (float(lab[0]) - float(other[0])) * (color[i][0] - color[j][0]) < _ORDER_L * _ORDER_L * 0.25:
                return False
        return True

    # 对齐也不许把区域的明度挪出救回的界限（_RESCUE_L 倍明度界限）：那样救回会另开颜色，总色数越过硬上限
    _cap_levels(entries, entry_of, steps_cap, tags.key,
                lambda i, lab: ordered(i, lab) and abs(float(lab[0]) - color[i][0]) <= _RESCUE_L * faithful.tol_l[i])
    # 颜色数定下后重新分配：区域改配到最近的颜色、颜色取成员的均值；再把一种用处最小的颜色挪到偏得最远的区域上。
    # 阴影块与所属材质、细节与父区域的关系（related）照样要保住
    gap = float(opts["pal_step_gap"])
    shade_kids: dict[int, list[int]] = {}
    for i in np.where(is_shade & ~cool & alive)[0]:
        shade_kids.setdefault(int(parent[i]), []).append(int(i))
    detail_kids: dict[int, list[int]] = {}
    check_details = [False]

    def assigned(j):
        return entries[int(entry_of[j])]["lab"] if entry_of[j] >= 0 else color[j]

    def related(i, lab):
        i = int(i)
        if is_shade[i] and not cool[i] and not _shade_ok(lab, assigned(parent[i]), gap):
            return False
        if any(not _shade_ok(assigned(c), lab, gap) for c in shade_kids.get(i, ())):
            return False
        if not check_details[0]:
            return True
        # 细节和父区域用严格的保真界限（见九）
        if (is_detail[i] or is_parent[i]) and not faithful(i, lab):
            return False
        if is_detail[i] and not _relation_ok(lab, assigned(dparent[i]), color[i], color[dparent[i]]):
            return False
        return all(_relation_ok(assigned(c), lab, color[c], color[i]) for c in detail_kids.get(i, ()))

    def linked(i):
        i = int(i)
        out = shade_kids.get(i, []) + ([int(parent[i])] if is_shade[i] and not cool[i] else [])
        if check_details[0]:
            out = out + detail_kids.get(i, []) + ([int(dparent[i])] if is_detail[i] else [])
        return out

    def held(i, lab):
        return faithful(i, lab) and related(i, lab) and ordered(i, lab) and keeps.ok(i, lab, entries, entry_of)

    if int(opts["pal_refine"]) > 0:
        _refine(entries, entry_of, color, share, weight, movable, faithful, keeps, family, fam_group, opts, related, linked, tags)
        # 重新分配只看色差，面积很小的白、灰可能被配进别的类别：这样的区域改配到最近的同类、明度在界内的颜色，没有就自成一种
        _rescue(entries, entry_of, color, weight, movable & ~is_shade, faithful, _detail_cap(hard, opts), tags,
                keeps if float(params.get("gen_level", 0.0)) > 0 else None)
        # 救回自成的颜色可能又多出明度档：再收一次，不破坏已经满足的保真、阴影关系和相邻的对比
        _cap_levels(entries, entry_of, steps_cap, tags.key, held)
    # 相邻、提取色几乎相同的两块不因配色多出一条边界
    # （T-4）明暗分得开的相邻两块（ordered）也不同色化：收过明度档之后，两档之间的一对常常正好落在 pal_keep_de 的边上
    _unify(entries, entry_of, color, weight, pairs, alive, faithful, float(opts["pal_keep_de"]), is_shade, parent, keeps, ordered)
    # 九：细节
    detail_info = None
    if np.any(is_detail):
        faithful.strict_details()
        detail_info = _place_details(entries, entry_of, color, weight, is_detail, is_parent & ~cool, dparent, dlevel, faithful, hard, opts, keeps)
        # 细节配好后（颜色数已含细节另开的颜色）再重新分配一遍，细节与父区域的关系（_relation_ok）也要保住
        if int(opts["pal_refine"]) > 0:
            for i in np.where(is_detail)[0]:
                detail_kids.setdefault(int(dparent[i]), []).append(int(i))
            check_details[0] = True
            # 细节另开的颜色按自己的颜色记类别（不提色度：细节的色度有严格界限），明度档再收一次（同上）
            tags.settle(entries, lift=False)
            _cap_levels(entries, entry_of, steps_cap, tags.key, held)
            _refine(entries, entry_of, color, share, weight, movable, faithful, keeps, family, fam_group, opts, related, linked, tags)
            # 重新分配会把同色化并好的相邻两块再分开：再同色化一次（细节、父区域照样要满足关系）
            _unify(entries, entry_of, color, weight, pairs, alive, faithful, float(opts["pal_keep_de"]), is_shade, parent, keeps,
                   lambda i, lab: related(i, lab) and ordered(i, lab))
    if float(params.get("gen_level", 0.0)) > 0:
        _true_up(entries, entry_of, color, share, movable, faithful, keeps)
    fill = color.astype(np.float32)
    for i in np.where(alive)[0]:
        fill[i] = entries[entry_of[i]]["lab"]
    # 八：同色相邻合并
    # 做了去无边色块、又不描轮廓线（材质边上不画线）时，材质边两侧同色的两块也并：画出来本来看不出边，只是多一个形状
    cross = (float(opts["pal_fuse"]) > 0 and params.get("line_mode") != "outline" and extraction is not None
             and any("support" in item for item in extraction["boundaries"]))
    groups = _merge_groups(count, pairs, entry_of, alive, cross, object_ids(extraction, count)) if opts["pal_merge"] else np.arange(count)
    out, remap = _rebuild(partition, fill, groups, extraction)
    design_info = _describe(entries, entry_of, remap, out, fam_hue, fam_group, opts)
    design_info["ms"] = round((time.perf_counter() - started) * 1000.0, 2)
    design_info["merged_regions"] = int(np.count_nonzero(alive)) - int(out["region_count"])
    design_info["hue_shift"] = _hue_shift(color, fill, area, alive)
    # 只看受光（非阴影）区域：阴影的颜色按设计由所属材质推出，色相跟材质走
    design_info["hue_shift"]["lit"] = _hue_shift(color, fill, area, alive & ~is_shade)
    design_info["hue_shift"]["violations"] = int(sum(1 for i in np.where(alive)[0] if not faithful(i, fill[i])))
    design_info["fidelity"] = faithful.report(fill, share, alive)
    design_info["neighbours"] = keeps.report(fill)
    design_info["budget"] = {"distinct": distinct, "budget": budget, "hard": hard, "groups": hue_groups,
                             "hue_groups": [round(v, 4) for v in sorted(group_share.values(), reverse=True)]}
    if detail_info is not None:
        design_info["details"] = {**detail_info, **_detail_report(color, fill, is_detail, dparent)}
    return out, design_info


# ---------------------------------------------------------------------------
# 一：色系


def _families(color: np.ndarray, weight: np.ndarray, cap: int, hue_tol: float, sat_tol: float, group_tol: float):
    """彩色区域的色系。返回 (每个区域的色系号, 每个色系所属的色相组)，色系按权重从大到小编号。

    色系：按色品（a, b 除以明度）做加权的质心凝聚聚类，两类距离是色相差 / hue_tol 与饱和度（C/L）对数比 / ln(sat_tol)
    的平方和开方，超过 1 不并。同一材质的亮部、暗部饱和度相近，落在一起；同色相而饱和度不同的肤色、沙、木头分得开。
    色相组：色系再只按色相（相距不到 group_tol）归组，组内共用明度档；cap 限制的是色相组数（参考插画的「色系」）；
    超出时最轻的色相组并进色相最近的组，其中每个色系并进该组里距离最近的色系。"""
    n = len(color)
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    color = np.asarray(color, np.float64)
    feat = color[:, 1:] / np.maximum(color[:, :1], 0.2)
    k_h = 1.0 / math.radians(max(hue_tol, 1e-3))
    k_s = 1.0 / math.log(max(sat_tol, 1.0 + 1e-3))

    def dist(p, q, sat=True):
        sp, sq = math.hypot(p[0], p[1]), math.hypot(q[0], q[1])
        dh = abs(math.atan2(p[1], p[0]) - math.atan2(q[1], q[0]))
        dh = min(dh, 2.0 * math.pi - dh)
        # 饱和度很低时色相不可靠，色相项按饱和度打折
        trust = min(1.0, min(sp, sq) / 0.08) ** 0.5
        ds = math.log(max(sp, 1e-3) / max(sq, 1e-3)) if sat else 0.0
        return math.hypot(dh * k_h * trust, ds * k_s)

    def tight(idx, centre):
        # 质心链式漂移会把色相差很远的颜色串进同一色系：合并后任意两个成员的距离都不能超过 1.5 倍容差
        return all(dist(feat[i], feat[j]) <= 1.5 for k, i in enumerate(idx) for j in idx[k + 1:])

    members, cent, mass = _agglomerate([[i] for i in range(n)], list(feat), list(np.maximum(weight, 1e-12)), dist, tight)
    # 色相组
    k_g = math.radians(max(hue_tol, 1e-3)) / math.radians(max(group_tol, 1e-3))
    groups, g_cent, g_mass = _agglomerate([[k] for k in range(len(members))], list(cent), list(mass), lambda p, q: dist(p, q, False) * k_g)
    while len(groups) > max(cap, 1):
        light = min(range(len(groups)), key=lambda k: g_mass[k])
        near = min((k for k in range(len(groups)) if k != light), key=lambda k: dist(g_cent[k], g_cent[light], False))
        for fam in groups[light]:
            target = min(groups[near], key=lambda k: dist(cent[k], cent[fam]))
            total = mass[target] + mass[fam]
            cent[target] = (cent[target] * mass[target] + cent[fam] * mass[fam]) / total
            mass[target] = total
            members[target] = members[target] + members[fam]
            members[fam] = []
            mass[fam] = 0.0
        g_cent[near] = (g_cent[near] * g_mass[near] + g_cent[light] * g_mass[light]) / (g_mass[near] + g_mass[light])
        g_mass[near] += g_mass[light]
        for lst in (groups, g_cent, g_mass):
            lst.pop(light)
    group_of = {}
    for g, fams in enumerate(groups):
        for fam in fams:
            group_of[fam] = g
    live = [k for k in range(len(members)) if members[k]]
    order = sorted(live, key=lambda k: -mass[k])
    out = np.zeros(n, np.int64)
    fam_group = np.zeros(len(order), np.int64)
    for rank, k in enumerate(order):
        out[members[k]] = rank
        fam_group[rank] = group_of[k]
    return out, fam_group


def _agglomerate(members, cent, mass, dist, allow=None):
    """加权质心凝聚聚类，最近两类距离超过 1 时停止；allow(成员, 新质心) 为假的合并跳过。距离矩阵缓存，每次合并只重算一行。"""
    cent = [np.asarray(c, np.float64) for c in cent]
    mass = [float(m) for m in mass]
    n = len(members)
    big = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            big[i, j] = big[j, i] = dist(cent[i], cent[j])
    alive = list(range(n))
    while len(alive) > 1:
        sub = big[np.ix_(alive, alive)]
        flat = int(np.argmin(sub))
        ia, ib = divmod(flat, len(alive))
        if sub[ia, ib] > 1.0:
            break
        a, b = alive[min(ia, ib)], alive[max(ia, ib)]
        total = mass[a] + mass[b]
        centre = (cent[a] * mass[a] + cent[b] * mass[b]) / total
        if allow is not None and not allow(members[a] + members[b], centre):
            big[a, b] = big[b, a] = np.inf
            continue
        cent[a] = centre
        mass[a] = total
        members[a] = members[a] + members[b]
        alive.remove(b)
        big[b, :] = big[:, b] = np.inf
        for o in alive:
            if o != a:
                big[a, o] = big[o, a] = dist(cent[a], cent[o])
    return [members[k] for k in alive], [cent[k] for k in alive], [mass[k] for k in alive]


def _shade_ok(shade, lit, gap: float) -> bool:
    """阴影块配到的颜色与所属材质配到的颜色：同一色相（_same_hue），并且暗至少半档（pal_step_gap 的一半）；
    受光部本来就近黑（再暗一档会低于 _DARK_FLOOR）时可以同色。"""
    if not _same_hue(np.asarray(shade, np.float64), np.asarray(lit, np.float64)):
        return False
    return float(shade[0]) <= float(lit[0]) - 0.5 * gap + 1e-9 or float(lit[0]) - gap < _DARK_FLOOR


def _same_hue(shade: np.ndarray, lit: np.ndarray) -> bool:
    """两侧都有明显彩度时色相差不超过 _SHADE_HUE 度；一侧近中性时色相不可靠，只要求饱和度相近。"""
    c_s, c_l = math.hypot(shade[1], shade[2]), math.hypot(lit[1], lit[2])
    if min(c_s, c_l) < 0.04:
        # 一侧近中性：另一侧也不能是明显的彩色（饱和度 C/L 相差三倍以上）
        sat_s, sat_l = c_s / max(shade[0], 0.05), c_l / max(lit[0], 0.05)
        return max(c_s, c_l) < 0.05 or max(sat_s, sat_l) <= 3.0 * max(min(sat_s, sat_l), 1e-3)
    return _hue_gap(math.degrees(math.atan2(shade[2], shade[1])), math.degrees(math.atan2(lit[2], lit[1]))) <= _SHADE_HUE


def _circ_mean(hue: np.ndarray, weight: np.ndarray) -> float:
    rad = np.radians(hue)
    return float(np.degrees(math.atan2(float((np.sin(rad) * weight).sum()), float((np.cos(rad) * weight).sum()))) % 360.0)


def _hue_gap(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


# ---------------------------------------------------------------------------
# 二、三：明度档


def _steps(color, weight, family, use, fam_group, opts, tol=None):
    """按色相组分明度档（组内各色系共用同一组明度），每个（色系, 档）一种颜色。
    档数跟着组里的明度分布走：取使每个成员离所在档的明度差都不超过 tol（每个区域一个值）的最少档数，
    最多 pal_steps 档（中性色系和主色相组多一档），相邻档至少差 pal_step_gap。
    返回 (调色盘条目, 区域 → 条目)。use 为 False 的区域不参与（之后另行指定）。"""
    entries: list[dict] = []
    entry_of = np.full(len(color), -1, np.int64)
    gap = float(opts["pal_step_gap"])
    group = np.array([fam_group[f] if f >= 0 else -1 for f in family.tolist()]) if len(family) else np.zeros(0, int)
    valid = use & (family != -2)
    for g in sorted(set(group[valid].tolist())):
        idx = np.where(valid & (group == g))[0]
        # 中性色系（黑、白之间）和占画面大半的主色相组多给一档
        cap = int(opts["pal_steps"]) + (1 if g == -1 or weight[idx].sum() >= _DOMINANT * weight[valid].sum() else 0)
        steps = _jenks(color[idx, 0], np.maximum(weight[idx], 1e-9), cap, gap, None if tol is None else tol[idx])
        for step, members in enumerate(steps):
            sel = idx[members]
            w_all = np.maximum(weight[sel], 1e-9)
            level = float((color[sel, 0] * w_all).sum() / w_all.sum())
            for fam in sorted(set(family[sel].tolist())):
                part = sel[family[sel] == fam]
                w = np.maximum(weight[part], 1e-9)
                lab = _robust(color[part], w)
                lab[0] = level  # 同组同档同明度
                entries.append({"family": int(fam), "group": int(g), "step": step, "lab": lab, "weight": float(w.sum()), "role": "lit"})
                entry_of[part] = len(entries) - 1
    return entries, entry_of


def _jenks(values: np.ndarray, weight: np.ndarray, cap: int, gap: float, tol: np.ndarray | None = None) -> list[np.ndarray]:
    """一维加权最优分段（动态规划）：段数从 1 往上加，到 cap 为止，相邻段中心差小于 gap 时停在上一个段数；
    给了 tol（每个值的容差）时，一旦每个值离所在段中心都不超过自己的容差就停（够用的最少段数）。
    返回按明度从暗到亮的成员下标。"""
    order = np.argsort(values, kind="stable")
    v, w = values[order], weight[order]
    n = len(v)
    cw = np.concatenate([[0.0], np.cumsum(w)])
    cv = np.concatenate([[0.0], np.cumsum(w * v)])
    cvv = np.concatenate([[0.0], np.cumsum(w * v * v)])

    def sse(i, j):  # [i, j)
        ww = cw[j] - cw[i]
        if ww <= 0:
            return 0.0
        s = cv[j] - cv[i]
        return max(cvv[j] - cvv[i] - s * s / ww, 0.0)

    def mean(i, j):
        return (cv[j] - cv[i]) / max(cw[j] - cw[i], 1e-12)

    best = [np.array([0, n])]
    kmax = min(cap, n)
    # cost[k][j]：前 j 个分 k 段的最小 SSE
    cost = np.full((kmax + 1, n + 1), np.inf)
    back = np.zeros((kmax + 1, n + 1), np.int64)
    cost[0, 0] = 0.0
    for k in range(1, kmax + 1):
        for j in range(k, n + 1):
            for i in range(k - 1, j):
                c = cost[k - 1, i] + sse(i, j)
                if c < cost[k, j]:
                    cost[k, j] = c
                    back[k, j] = i
        cuts = [n]
        j = n
        for kk in range(k, 0, -1):
            j = back[kk, j]
            cuts.append(j)
        cuts = np.array(cuts[::-1])
        centres = [mean(cuts[t], cuts[t + 1]) for t in range(k)]
        if k > 1 and min(np.diff(centres)) < gap:
            break
        best = cuts
        if tol is not None:
            dev = np.abs(v - np.repeat(centres, np.diff(cuts)))
            if np.all(dev <= tol[order]):
                break
    cuts = best if isinstance(best, np.ndarray) else best[0]
    return [order[cuts[t]:cuts[t + 1]] for t in range(len(cuts) - 1)]


def _robust(lab: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """档色：明度取加权均值，色相、色度取加权中位数。"""
    light = float((lab[:, 0] * weight).sum() / weight.sum())
    c = np.hypot(lab[:, 1], lab[:, 2])
    h = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    centre = _circ_mean(h, weight * np.maximum(c, 1e-6))
    rel = (h - centre + 180.0) % 360.0 - 180.0
    hue = math.radians(centre + _wmedian(rel, weight))
    cm = _wmedian(c, weight)
    return np.array([light, cm * math.cos(hue), cm * math.sin(hue)])


def _wmedian(values: np.ndarray, weight: np.ndarray) -> float:
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weight[order])
    return float(values[order][int(np.searchsorted(cum, 0.5 * cum[-1]))])


# ---------------------------------------------------------------------------
# 四：色度整理与色域


def _clean(lab: np.ndarray, lift: float, floor: float) -> np.ndarray:
    """色度提升：越灰提得越多（色度到 _CLEAN_REF 时不再提），并且不低于 floor；本来就鲜艳的颜色基本不动。"""
    c = math.hypot(lab[1], lab[2])
    if c < 1e-6:
        return lab
    target = max(c * (1.0 + lift * max(0.0, 1.0 - c / _CLEAN_REF)), floor)
    out = lab.copy()
    out[1:] *= target / c
    return out


def _in_gamut(lab: np.ndarray) -> bool:
    from color_space import M1_INV, M2_INV

    lms = (np.asarray(lab, np.float32) @ M2_INV.T) ** 3
    lin = lms @ M1_INV.T
    return bool(np.all(lin >= -1e-4) and np.all(lin <= 1.0 + 1e-4))


def _gamut(lab: np.ndarray) -> np.ndarray:
    """超出 sRGB 时保持明度和色相，二分降色度。"""
    lab = np.asarray(lab, np.float64).copy()
    lab[0] = min(max(lab[0], 0.0), 1.0)
    if _in_gamut(lab):
        return lab
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if _in_gamut(np.array([lab[0], lab[1] * mid, lab[2] * mid])):
            lo = mid
        else:
            hi = mid
    return np.array([lab[0], lab[1] * lo, lab[2] * lo])


class _Fidelity:
    """配色保真：区域 i 配到颜色 lab 后是否仍认得出是它自己的颜色。界限（都对提取色量）：
    - 类别：中性 / 彩色不互换，色度以 pal_neutral 为界（与色系划分同一判据）；
    - 明度：|ΔL| ≤ pal_fid_l · s；
    - 色差：OKLab ΔE ≤ pal_fid_de · s；
    - 色相：提取色度 ≥ _HUE_STAT_C 的，色相差 ≤ pal_hue_tol · s、色度不低于一半；所有区域的 ΔH ≤ _FID_DH 倍色差界限；
      阴影块以所属材质的色相为准；
    - 色度：提取色度 ≥ _HUE_STAT_C 的，色度最多掉 pal_fid_c（比例；鲜艳的红不许变成发灰的褐）；
    - 色味（pal_tint > 0 时）：a、b 平面上的距离 ≤ pal_tint · s。
    s 是区域的容差系数（乘在明度、色差、色相、色味这几条界限上）：面积小于 _FID_SMALL 画布时随面积线性放宽到 1 + _FID_RELAX
    （白色不放宽）；主体度高于 0.5 时线性收紧到 1 − _FID_TIGHT。
    check 为假的区域（cool 阴影、空区域）不查。"""

    NAMES = ("category", "light", "de", "hue", "chroma", "tint")

    def __init__(self, color, share, sal, is_shade, parent, check, opts, is_detail=None, is_parent=None):
        self.color = np.asarray(color, np.float64)
        self.chroma = np.hypot(self.color[:, 1], self.color[:, 2])
        hue = np.degrees(np.arctan2(self.color[:, 2], self.color[:, 1])) % 360.0
        self.ref_h = hue.copy()
        for i in np.where(is_shade)[0]:
            self.ref_h[i] = hue[parent[i]]
        self.check = np.asarray(check, bool)
        self.neutral = float(opts["pal_neutral"])
        self.hue_tol = float(opts["pal_hue_tol"])
        small = np.clip(1.0 - np.asarray(share, np.float64) / _FID_SMALL, 0.0, 1.0)
        # 白（亮的中性色：白框、鞋、领子、纸）再小也不放宽，设计上要保持干净的白
        small[(self.chroma < self.neutral) & (self.color[:, 0] >= _WHITE_L)] = 0.0
        salient = np.clip((np.asarray(sal, np.float64) - 0.5) / 0.5, 0.0, 1.0)
        scale = (1.0 + _FID_RELAX * small) * (1.0 - _FID_TIGHT * salient)
        self.detail = np.zeros(len(scale), bool) if is_detail is None else np.asarray(is_detail, bool)
        backdrop = np.zeros(len(scale), bool) if is_parent is None else np.asarray(is_parent, bool) & ~self.detail
        self.strict = False
        self.keep_c = 1.0 - float(opts["pal_fid_c"])
        self._set(scale, opts)
        # 细节是因为与父区域颜色不同才提出来的：不因面积小放宽，界限再收紧（_DET_SCALE），色度也不许往上提太多；
        # 细节的父区域（底色）不因面积小放宽，色度同样不许多提。都在 strict_details 之后生效
        self._detail_scale = np.where(self.detail, (1.0 - _FID_TIGHT * salient) * _DET_SCALE,
                                      np.where(backdrop, 1.0 - _FID_TIGHT * salient, scale))
        self.detail = self.detail | backdrop
        self._opts = opts

    def _set(self, scale, opts):
        self.tol_l = float(opts["pal_fid_l"]) * scale
        self.tol_de = float(opts["pal_fid_de"]) * scale
        self.tol_h = np.minimum(self.hue_tol * scale, 180.0) if self.hue_tol < 180.0 else np.full(len(scale), 180.0)
        tint = float(opts["pal_tint"])
        self.tol_ab = tint * scale if tint > 0.0 else np.full(len(scale), np.inf)

    def strict_details(self) -> None:
        """改用细节的严格界限（调色盘设计时细节按普通区域对待，最后单独给细节配色时才收紧）。"""
        self.strict = True
        self._set(self._detail_scale, self._opts)

    def broken(self, i, lab, first: bool = False) -> tuple:
        """违反的界限名（空元组 = 保真）。first 时查到第一条就返回。"""
        if not self.check[i]:
            return ()
        lab = np.asarray(lab, np.float64)
        ref = self.color[i]
        c = math.hypot(lab[1], lab[2])
        out = []
        if (c < self.neutral) != (self.chroma[i] < self.neutral):
            out.append("category")
        if abs(lab[0] - ref[0]) > self.tol_l[i]:
            out.append("light")
        if math.hypot(lab[1] - ref[1], lab[2] - ref[2]) > self.tol_ab[i]:
            out.append("tint")
        if first and out:
            return tuple(out)
        if math.sqrt(float(((lab - ref) ** 2).sum())) > self.tol_de[i]:
            out.append("de")
            if first:
                return tuple(out)
        # 色相差按 CIE 的 ΔH = 2·√(C1·C2)·sin(Δh/2) 再量一次：弱彩色（暖灰）被配成明显的冷色也算丢了色相
        dh = 2.0 * math.sqrt(self.chroma[i] * c) * abs(math.sin(0.5 * math.radians(_hue_gap(self.ref_h[i], math.degrees(math.atan2(lab[2], lab[1]))))))
        if not _hue_ok(self.ref_h[i], self.chroma[i], lab, self.tol_h[i]) or dh > _FID_DH * self.tol_de[i]:
            out.append("hue")
        if self.chroma[i] >= _HUE_STAT_C and c < self.keep_c * self.chroma[i]:
            out.append("chroma")
        elif self.strict and self.detail[i] and c > self.chroma[i] * (1.0 + _DET_LIFT) + _DET_LIFT_ABS:
            out.append("chroma")
        return tuple(out)

    def __call__(self, i, lab) -> bool:
        return not self.broken(i, lab, first=True)

    def report(self, fill, share, alive) -> dict:
        """最终配色的保真统计：提取色与配到颜色的最大 / 按面积加权平均 ΔE，以及违反每条界限的区域面积（占画布）。"""
        idx = [i for i in np.where(alive)[0]]
        if not idx:
            return {"de_max": 0.0, "de_mean": 0.0, "violations": {name: 0.0 for name in self.NAMES}, "regions": 0}
        fill = np.asarray(fill, np.float64)
        de = np.linalg.norm(fill[idx] - self.color[idx], axis=1)
        w = np.asarray(share, np.float64)[idx]
        bad = {name: 0.0 for name in self.NAMES}
        count = 0
        for i in idx:
            names = self.broken(i, fill[i])
            count += bool(names)
            for name in names:
                bad[name] += float(share[i])
        return {
            "de_max": round(float(de.max()), 4),
            "de_mean": round(float((de * w).sum() / max(w.sum(), 1e-12)), 4),
            "violations": {name: round(value, 5) for name, value in bad.items()},
            "regions": int(count),
        }


def _finish(entry: dict, opts: dict) -> None:
    """条目的色度整理与色域（每个条目只做一次）：彩色档提纯，点睛色、中性色不动。"""
    if entry.get("done"):
        return
    if entry["role"] != "accent" and entry["family"] >= 0:
        entry["lab"] = _clean(entry["lab"], float(opts["pal_chroma"]), float(opts["pal_chroma_floor"]))
    entry["lab"] = _gamut(entry["lab"])
    entry["done"] = True


def _own_entry(entries, i, color, base: dict, faithful, opts, snap: bool = True) -> int:
    """区域 i 自成一档：用自己的颜色（整理后仍保真才整理）；snap 时明度与同组已有的档相差不到 pal_step_gap 就对齐到那一档
    （组内同档同明度），对齐后不保真就不对齐。返回新条目号。"""
    gap = float(opts["pal_step_gap"])
    grp = base.get("group")
    lab = np.asarray(color[i], np.float64).copy()
    levels = [float(entry["lab"][0]) for entry in entries if entry.get("group") == grp and entry["role"] != "accent"]
    if levels and snap:
        near = min(levels, key=lambda v: abs(v - lab[0]))
        if abs(near - lab[0]) < gap:
            snapped = lab.copy()
            snapped[0] = near
            if faithful(i, snapped):
                lab = snapped
    entry = {"family": base["family"], "group": grp, "step": -1, "lab": lab, "weight": 0.0,
             "role": base["role"] if base["role"] in ("lit", "shade") else "lit"}
    _finish(entry, opts)
    if not faithful(i, entry["lab"]):
        entry["lab"] = _gamut(lab)
    entries.append(entry)
    return len(entries) - 1


def _move(entries, entry_of, weight, i, target) -> None:
    e = int(entry_of[i])
    if e >= 0:
        entries[e]["weight"] -= float(weight[i])
    entries[target]["weight"] += float(weight[i])
    entry_of[i] = target


def _repair(entries, entry_of, color, weight, cand, faithful, opts) -> None:
    """保真修补（色相、明度、类别、色差一起查）：配到的档不保真的区域，按权重从大到小，改用最近的保真档——
    同一色相组里的任何一档，或别的组里与它几乎同色（ΔE < _SHARE_DE）的档；都没有就自成一档，之后的违例区域可以共用它。"""
    for i in sorted(np.where(cand & (entry_of >= 0))[0], key=lambda j: -weight[j]):
        e = int(entry_of[i])
        if faithful(i, entries[e]["lab"]):
            continue
        grp = entries[e].get("group")
        best, best_d = -1, math.inf
        for f, entry in enumerate(entries):
            if entry["role"] == "accent":
                continue
            d = _de(color[i], entry["lab"])
            if d >= best_d or (entry.get("group") != grp and d >= _SHARE_DE) or not faithful(i, entry["lab"]):
                continue
            best, best_d = f, d
        if best < 0:
            best = _own_entry(entries, i, color, entries[e], faithful, opts)
        _move(entries, entry_of, weight, i, best)


class _Keeps:
    """相邻区域对：提取时分得清的两块，配色后仍要分得清。
    - 公共边界不短于 _ADJ_LEN 倍对角线、提取色差 d0 不小于 pal_adj_de（主要差在明暗、又没有线稿隔开的两块不小于 pal_keep_de；
      lined 是有线稿隔开、至少一侧是主体的不同材质）的两块：配色后色差不低于
      min(d0, max(pal_adj_keep · d0, _ADJ_FLOOR))；提取时明度差超过 _DET_DIR 的，明暗方向不反（配成同一明度不算反）；
    - parted 里的一对（综合线索有把握是两样东西，见 pal_apart）：提取色差到 _APART_DE 就算分得清，要求同上；
    - conflicts（相邻的不同材质，见 pal_keep_de）至少不许同色。
    每对的权重 = 两块中较轻一块的权重 × _ADJ_LOSS：这一对分不清，等于这一块在画面里消失。check 为假的区域（cool 阴影、空区域）不查；
    阴影块与所属材质的一对不在 _keep_contrast 里拆（阴影色由所属材质推出，见 _darken_shades）。"""

    def __init__(self, color, weight, pairs, conflicts, check, diag, opts, is_shade=None, parent=None, lined=frozenset(),
                 parted=frozenset()):
        color = np.asarray(color, np.float64)
        found: dict[tuple[int, int], tuple[float, bool]] = {}
        adj_de, keep = float(opts["pal_adj_de"]), float(opts["pal_adj_keep"])
        light_de = max(adj_de, float(opts["pal_keep_de"]))
        if adj_de > 0.0:
            for a, b, _kind, length in pairs:
                if a == b or not (check[a] and check[b]) or length < _ADJ_LEN * diag:
                    continue
                d0 = _de(color[a], color[b])
                # 主要差在明暗、线稿上也没有线隔开的两块（同一材质的明暗过渡、厚涂的笔触，原图上没有边）到 pal_keep_de
                # 才算分得清；色相、色度上的差别（金发与皮肤）不小于明度差，或者有线隔开（脸和脖子）时，pal_adj_de 就算
                chromatic = math.hypot(color[a][1] - color[b][1], color[a][2] - color[b][2]) >= abs(color[a][0] - color[b][0])
                need = adj_de if chromatic or (min(a, b), max(a, b)) in lined else light_de
                if (min(a, b), max(a, b)) in parted:
                    need = min(need, _APART_DE)
                if d0 >= need:
                    found[(min(a, b), max(a, b))] = (min(d0, max(keep * d0, _ADJ_FLOOR)), True)
        for a, b, _length in conflicts:
            k = (min(a, b), max(a, b))
            if k not in found and check[a] and check[b]:
                found[k] = (1e-4, False)
        items = sorted(found.items())
        self.a = np.array([k[0] for k, _v in items], np.int64)
        self.b = np.array([k[1] for k, _v in items], np.int64)
        self.req = np.array([v[0] for _k, v in items], np.float64)
        self.dl0 = color[self.a, 0] - color[self.b, 0] if items else np.zeros(0)
        self.d0 = np.linalg.norm(color[self.a] - color[self.b], axis=1) if items else np.zeros(0)
        self.dir = np.array([v[1] for _k, v in items], bool) & (np.abs(self.dl0) > _DET_DIR)
        w = np.asarray(weight, np.float64)
        self.w = _ADJ_LOSS * np.maximum(np.minimum(w[self.a], w[self.b]), 1e-12) if items else np.zeros(0)
        self.shade = np.zeros(len(items), bool)
        if is_shade is not None and items:
            par = np.asarray(parent)
            self.shade = (is_shade[self.a] & (par[self.a] == self.b)) | (is_shade[self.b] & (par[self.b] == self.a))
        self.keys = set(found)
        self.nbrs: dict[int, list[int]] = {}
        for k in range(len(items)):
            self.nbrs.setdefault(int(self.a[k]), []).append(k)
            self.nbrs.setdefault(int(self.b[k]), []).append(k)

    def __len__(self) -> int:
        return len(self.a)

    def ok_arr(self, idx, la, lb) -> np.ndarray:
        """第 idx 对配成 la、lb 时是否仍分得清（逐对）。"""
        la, lb = np.asarray(la, np.float64), np.asarray(lb, np.float64)
        far = np.linalg.norm(la - lb, axis=-1) >= self.req[idx]
        flip = self.dir[idx] & (self.dl0[idx] * (la[..., 0] - lb[..., 0]) < 0.0)
        return far & ~flip

    def ok_pair(self, k, la, lb) -> bool:
        return bool(self.ok_arr(k, la, lb))

    def ok(self, i, lab, entries, entry_of) -> bool:
        """区域 i 配成 lab 时，与它所有这类邻居（按它们现在配到的颜色）都分得清。"""
        for k in self.nbrs.get(int(i), ()):
            other = int(self.b[k]) if self.a[k] == i else int(self.a[k])
            e = int(entry_of[other])
            if e < 0:
                continue
            la, lb = (lab, entries[e]["lab"]) if self.a[k] == i else (entries[e]["lab"], lab)
            if not self.ok_pair(k, la, lb):
                return False
        return True

    def report(self, fill) -> dict:
        """最终配色：这类相邻对的个数、仍分得清的比例（按权重）、提取色差不小于 _ADJ_VISIBLE 而配色后掉到 _ADJ_GONE 以下
        （看不出边界）的对数、明暗反了的对数。"""
        if not len(self):
            return {"pairs": 0, "kept": 1.0, "vanished": 0, "flips": 0}
        fill = np.asarray(fill, np.float64)
        la, lb = fill[self.a], fill[self.b]
        idx = np.arange(len(self))
        good = self.ok_arr(idx, la, lb)
        d1 = np.linalg.norm(la - lb, axis=1)
        flips = (np.abs(self.dl0) > _DET_DIR) & (self.dl0 * (la[:, 0] - lb[:, 0]) < 0.0) & (np.abs(la[:, 0] - lb[:, 0]) > 0.005)
        return {
            "pairs": int(len(self)),
            "kept": round(float(self.w[good].sum() / self.w.sum()), 4),
            "vanished": int(np.count_nonzero((d1 < _ADJ_GONE) & (self.d0 >= _ADJ_VISIBLE))),
            "flips": int(np.count_nonzero(flips)),
        }


def _keep_contrast(entries, entry_of, color, weight, keeps, faithful, opts) -> None:
    """相邻、提取时分得清的两块（keeps）配色后分不清（色差不够或明暗反了）时，按这一对的权重从大到小处理：
    先试拟合得差的一侧，再试另一侧——换到同一色相组里最近的、保真、且与它所有这类邻居都分得清的另一档
    （只在同一色相组里换档，换到别的色相会改掉材质的颜色；离区域的颜色比现在的档远 _ADJ_REUSE 以上的不换：
    保真界限很宽，换到界限边上的颜色会把皮肤配成旁边头发的颜色）；
    两侧都换不了时，拟合得差的一侧用自己的颜色自成一档（明度对齐到组内已有的档后仍与邻居分得清才对齐）。"""
    for k in sorted(range(len(keeps)), key=lambda j: -keeps.w[j]):
        if keeps.shade[k]:
            continue
        a, b = int(keeps.a[k]), int(keeps.b[k])
        ea, eb = int(entry_of[a]), int(entry_of[b])
        if ea < 0 or eb < 0 or keeps.ok_pair(k, entries[ea]["lab"], entries[eb]["lab"]):
            continue
        da, db = _de(color[a], entries[ea]["lab"]), _de(color[b], entries[eb]["lab"])
        first = a if (da, -weight[a]) > (db, -weight[b]) else b
        moved = False
        for r in (first, b if first == a else a):
            e = int(entry_of[r])
            limit = _de(color[r], entries[e]["lab"]) + _ADJ_REUSE
            grp = entries[e].get("group")
            options = [
                (f, _de(color[r], entry["lab"]))
                for f, entry in enumerate(entries)
                if f != e and entry["role"] != "accent" and entry.get("group") == grp
                and faithful(r, entry["lab"]) and keeps.ok(r, entry["lab"], entries, entry_of)
            ]
            pick = min(options, key=lambda item: item[1]) if options else None
            if pick is not None and pick[1] <= limit:
                _move(entries, entry_of, weight, r, pick[0])
                moved = True
                break
        if not moved:
            # 明度能对齐到组内已有的档、对齐后仍保真且与邻居分得清就对齐（组内同档同明度，不多出一档明度）
            def ok(j, lab):
                return faithful(j, lab) and keeps.ok(j, lab, entries, entry_of)

            own = _own_entry(entries, first, color, entries[int(entry_of[first])], ok, opts)
            _move(entries, entry_of, weight, first, own)


def _unify(entries, entry_of, color, weight, pairs, alive, faithful, de_max, is_shade, parent, keeps=None, extra=None) -> None:
    """相邻、提取色几乎相同（ΔE < de_max）的两块配到了不同颜色时，能保真就改成同一种（轻的一块跟重的一块走）：
    同一材质的细微差别不该变成一条看得见的边界。阴影块与所属材质不并；keeps 里要分开的对不并，
    改色也不能让区域与它 keeps 里的邻居分不清、不满足额外条件 extra（细节与父区域的关系），
    也不能离区域自己的颜色超过 _UNIFY_DE（原来就更远的不比原来远）。"""
    keep = keeps.keys if keeps is not None else set()
    for a, b, _kind, _length in sorted(pairs, key=lambda item: -item[3]):
        if not (alive[a] and alive[b]) or entry_of[a] == entry_of[b] or entry_of[a] < 0 or entry_of[b] < 0:
            continue
        if (min(a, b), max(a, b)) in keep:
            continue
        if (is_shade[a] and parent[a] == b) or (is_shade[b] and parent[b] == a):
            continue
        if _de(color[a], color[b]) >= de_max:
            continue
        ea, eb = int(entry_of[a]), int(entry_of[b])
        if entries[ea]["role"] == "accent" or entries[eb]["role"] == "accent":
            continue
        heavy, light = (a, b) if entries[ea]["weight"] >= entries[eb]["weight"] else (b, a)
        for src, dst in ((light, heavy), (heavy, light)):
            lab = entries[int(entry_of[dst])]["lab"]
            # 改配后离区域自己的颜色不超过 _UNIFY_DE（原来就更远的不比原来远）：同色化不许把一大块配走样
            if _de(color[src], lab) > max(_de(color[src], entries[int(entry_of[src])]["lab"]), _UNIFY_DE):
                continue
            if faithful(src, lab) and (keeps is None or keeps.ok(src, lab, entries, entry_of)) and (extra is None or extra(src, lab)):
                _move(entries, entry_of, weight, src, int(entry_of[dst]))
                break


def _relation_ok(d_lab, p_lab, d_ext, p_ext) -> bool:
    """细节与父区域配色后的关系：明暗方向不反；对比不低于提取时的 _DET_KEEP 倍、也不低于 _DET_FLOOR。"""
    c0 = _de(d_ext, p_ext)
    if _de(d_lab, p_lab) < max(_DET_KEEP * c0, min(_DET_FLOOR, c0)):
        return False
    dl0 = float(d_ext[0]) - float(p_ext[0])
    return abs(dl0) <= _DET_DIR or dl0 * (float(d_lab[0]) - float(p_lab[0])) > 0.0


def _place_details(entries, entry_of, color, weight, is_detail, is_parent, dparent, dlevel, faithful, hard, opts, keeps=None) -> dict:
    """细节配色：先父区域（只查严格界限下的保真），再细节，层级浅的、权重大的先。已配的颜色满足条件就不动；条件——自己保真（细节的界限更紧），与父区域配到的颜色保持关系（_relation_ok），
    与 keeps 里的相邻区域仍分得清（凑总色数时被迫合并、分不清了的父区域在这里重新配）。
    满足条件的已有颜色里取最近的一种（尽量复用，不给每个细节开一种颜色）；没有时自成一档：归入色相最近的色系，
    明度能对齐到组内已有的档就对齐，仍要满足条件；自成的颜色之后的细节也可以复用。
    返回统计：复用、新开的颜色数，没能满足条件的细节数。"""
    kept = reused = made = failed = capped = 0
    # 细节另开颜色的余量与大色块的硬上限同比例缩放
    cap = _detail_cap(hard, opts)
    order = sorted(np.where(is_detail | is_parent)[0], key=lambda j: (0 if is_parent[j] else dlevel[j], -weight[j]))
    for i in order:
        p = int(dparent[i]) if is_detail[i] else -1
        p_lab = (entries[int(entry_of[p])]["lab"] if entry_of[p] >= 0 else color[p]) if p >= 0 else None

        def ok(j, lab, p=p, p_lab=p_lab):
            return (faithful(j, lab) and (p < 0 or _relation_ok(lab, p_lab, color[j], color[p]))
                    and (keeps is None or keeps.ok(j, lab, entries, entry_of)))

        own_p = int(entry_of[p]) if p >= 0 else -2
        if entry_of[i] >= 0 and entry_of[i] != own_p and ok(i, entries[int(entry_of[i])]["lab"]):
            kept += 1
            continue

        used = set(entry_of[entry_of >= 0].tolist())
        full = len(used) >= cap
        best, best_d = -1, math.inf
        for f, entry in enumerate(entries):
            # 总色数到顶时只复用正在用的颜色（已经没人用的颜色再拿出来用，等于多开一种）
            if f == own_p or (full and f not in used):
                continue
            d = _de(color[i], entry["lab"])
            if d < best_d and ok(i, entry["lab"]):
                best, best_d = f, d
        if best >= 0:
            reused += 1
        elif full:
            # 总色数到顶：保住与父区域的关系，在满足关系的颜色里取最近的（都不满足就取最近的，但不取父区域的颜色）
            scored = [(p >= 0 and not _relation_ok(entry["lab"], p_lab, color[i], color[p]), _de(color[i], entry["lab"]), f)
                      for f, entry in enumerate(entries) if f != own_p and f in used]
            best = min(scored)[2] if scored else int(entry_of[i])
            failed += 1
            capped += 1
        else:
            base = _nearest_entry(entries, color[i], float(opts["pal_neutral"]))
            best = _own_entry(entries, i, color, base, ok, opts) if base is not None else -1
            if best < 0:
                entries.append({"family": -1, "group": -1, "step": -1, "lab": color[i].copy(), "weight": 0.0, "role": "lit", "done": True})
                best = len(entries) - 1
            if not ok(i, entries[best]["lab"]):
                # 父区域配色后挪向了细节：细节跟着同向挪一部分（保住原来的差），挪动仍要在细节自己的界限内
                shift = np.asarray(p_lab, np.float64) - color[p] if p >= 0 else np.zeros(3)
                trials = [_gamut(color[i] + t * shift) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
                entries[best]["lab"] = next((lab for lab in trials if ok(i, lab)), trials[0])
                failed += int(not ok(i, entries[best]["lab"]))
            made += 1
        _move(entries, entry_of, weight, i, best)
    return {"kept": kept, "reused": reused, "new_colors": made, "capped": capped, "unmet": failed}


def _nearest_entry(entries, lab, neutral: float):
    """与 lab 同类（中性 / 彩色）、色相最近的非点睛色条目（细节自成一档时归入它的色系）。"""
    c = math.hypot(float(lab[1]), float(lab[2]))
    h = math.degrees(math.atan2(float(lab[2]), float(lab[1])))
    best, best_d = None, math.inf
    for entry in entries:
        if entry["role"] == "accent":
            continue
        ce = math.hypot(float(entry["lab"][1]), float(entry["lab"][2]))
        if (ce < neutral) != (c < neutral):
            continue
        d = abs(float(entry["lab"][0]) - float(lab[0])) if c < neutral else _hue_gap(h, math.degrees(math.atan2(float(entry["lab"][2]), float(entry["lab"][1]))))
        if d < best_d:
            best, best_d = entry, d
    return best


def _detail_report(color, fill, is_detail, dparent) -> dict:
    """细节与父区域：配色后对比保住提取时 _DET_KEEP 倍以上的比例、明暗方向翻转数、与父区域同色数。"""
    idx = np.where(is_detail)[0]
    keep = []
    flips = same = 0
    for i in idx:
        p = int(dparent[i])
        c0 = _de(color[i], color[p])
        c1 = _de(fill[i], fill[p])
        keep.append(c1 / max(c0, 1e-6))
        dl0 = float(color[i][0]) - float(color[p][0])
        flips += int(abs(dl0) > _DET_DIR and dl0 * (float(fill[i][0]) - float(fill[p][0])) <= 0.0)
        same += int(c1 < 1e-4)
    keep = np.asarray(keep)
    return {
        "count": int(len(idx)),
        "contrast_kept": round(float((keep >= _DET_KEEP).mean()), 4) if len(idx) else 1.0,
        "contrast_ratio_median": round(float(np.median(keep)), 3) if len(idx) else 1.0,
        "flips": int(flips),
        "same_as_parent": int(same),
    }


def _hue_ok(ref_h: float, ref_c: float, lab, tol: float) -> bool:
    """配色是否保住了色相：参考色度低于 _HUE_STAT_C 的（近中性）不查；否则色度不低于一半、色相差不超过 tol。"""
    if ref_c < _HUE_STAT_C or tol >= 180.0:
        return True
    c = math.hypot(float(lab[1]), float(lab[2]))
    if c < 0.5 * ref_c:
        return False
    return _hue_gap(math.degrees(math.atan2(float(lab[2]), float(lab[1]))), ref_h) <= tol


# ---------------------------------------------------------------------------
# 五：阴影


def _darken_shades(entries, entry_of, color, weight, is_shade, parent, opts) -> None:
    """阴影块的明度档取自它在色相组里落到的那一档；与受光部同档（或更亮）时改用组里更暗的下一档，没有就新建一档
    （比受光部暗 pal_step_gap）。颜色：同一色系在这一档已有受光区域用的颜色就直接用（同色系的下一档），
    否则由受光部的颜色按明度等比压暗（OKLab 里 a、b 与 L 同比缩放，饱和度 C/L 不变）。"""
    gap = float(opts["pal_step_gap"])
    lit_used = {int(entry_of[j]) for j in np.where(~is_shade & (entry_of >= 0))[0]}
    made: dict[tuple[int, float], int] = {}
    for i in np.where(is_shade)[0]:
        lit_e = int(entry_of[parent[i]])
        if lit_e < 0:
            continue
        own = int(entry_of[i])
        base = entries[lit_e]["lab"]
        lit_l = float(base[0])
        fam, grp = entries[lit_e]["family"], entries[lit_e].get("group")
        level = float(entries[own]["lab"][0]) if own >= 0 else float(color[i][0])
        if level >= lit_l - 0.5 * gap:
            lower = [float(entry["lab"][0]) for entry in entries if entry.get("group") == grp and entry["role"] != "accent" and entry["lab"][0] < lit_l - 0.5 * gap]
            if not lower and lit_l - gap < _DARK_FLOOR:
                # 受光部本来就近黑，不再往下压出一档：阴影与受光部同色（之后会被并掉）
                if own >= 0:
                    entries[own]["weight"] -= float(weight[i])
                entries[lit_e]["weight"] += float(weight[i])
                entry_of[i] = lit_e
                continue
            level = max(lower) if lower else max(min(float(color[i][0]), lit_l - gap), 0.02)
        pick = next(
            (e for e in lit_used if entries[e]["family"] == fam and abs(float(entries[e]["lab"][0]) - level) < 1e-6),
            None,
        )
        if pick is None:
            k = (fam, round(level, 6))
            if k not in made:
                lab = np.asarray(base, np.float64) * (level / max(lit_l, 1e-3))
                lab[0] = level
                entries.append({"family": fam, "group": grp, "step": -1, "lab": _gamut(lab), "weight": 0.0, "role": "shade", "done": True})
                made[k] = len(entries) - 1
            pick = made[k]
        if own >= 0:
            entries[own]["weight"] -= float(weight[i])
        entries[pick]["weight"] += float(weight[i])
        entry_of[i] = pick


def _cool_shades(entries, entry_of, color, weight, cool, parent, opts) -> None:
    """阴影明度取自己的明度（不亮于受光部），色度向统一的阴影色相偏移；所有阴影再按明度分档，共用一个阴影色系。"""
    gap = float(opts["pal_step_gap"])
    mix = float(opts["pal_shadow_mix"])
    rad = math.radians(float(opts["pal_shadow_hue"]))
    idx = [i for i in np.where(cool)[0] if entry_of[parent[i]] >= 0]
    if not idx:
        return
    targets = []
    for i in idx:
        base = entries[entry_of[parent[i]]]["lab"]
        light = min(float(color[i][0]), float(base[0]) - gap)
        light = max(light, 0.05)
        scale = light / max(float(base[0]), 1e-3)
        cb = math.hypot(base[1], base[2]) * scale
        cs = max(cb, _SHADOW_CHROMA)
        ab = (1.0 - mix) * np.asarray(base[1:]) * scale + mix * cs * np.array([math.cos(rad), math.sin(rad)])
        targets.append([light, ab[0], ab[1]])
    targets = np.asarray(targets)
    w = np.maximum(weight[idx], 1e-9)
    groups = _jenks(targets[:, 0], w, int(opts["pal_steps"]), gap)
    for step, members in enumerate(groups):
        lab = _gamut(_robust(targets[members], w[members]))
        entries.append({"family": -4, "step": step, "lab": lab, "weight": float(w[members].sum()), "role": "shade"})
        for m in members:
            entry_of[idx[m]] = len(entries) - 1


# ---------------------------------------------------------------------------
# 六：点睛色


def _accents(color, chroma, share, sal, weight, entries, entry_of, cand, opts) -> np.ndarray:
    out = np.zeros(len(color), bool)
    limit = int(opts["pal_accents"])
    if limit <= 0:
        return out
    scored = []
    for i in np.where(cand & (entry_of >= 0))[0]:
        if share[i] > _ACCENT_AREA or not (chroma[i] >= _ACCENT_CHROMA or sal[i] >= 0.6):
            continue
        # 区域自己撑起的档（它占该档权重的一大半）不算「离调色盘近」
        others = [entry for e, entry in enumerate(entries) if e != entry_of[i] or entry["weight"] > 1.5 * weight[i]]
        if not others:
            continue
        dist = min(_de(entry["lab"], color[i]) for entry in others)
        if dist < float(opts["pal_accent_de"]):
            continue
        scored.append((dist * (0.3 + sal[i]) * (0.03 + chroma[i]), i))
    for _score, i in sorted(scored, reverse=True)[:limit]:
        out[i] = True
    return out


def _hue_shift(color, fill, area, alive) -> dict:
    """彩色区域（提取色度 ≥ _HUE_STAT_C）配色前后的色相差（度）：最大值和按面积加权的均值。"""
    c = np.hypot(color[:, 1], color[:, 2])
    idx = np.where(alive & (c >= _HUE_STAT_C))[0]
    if len(idx) == 0:
        return {"max": 0.0, "mean": 0.0, "regions": 0, "worst": -1}
    h0 = np.degrees(np.arctan2(color[idx, 2], color[idx, 1]))
    f = np.asarray(fill, np.float64)
    h1 = np.degrees(np.arctan2(f[idx, 2], f[idx, 1]))
    gap = np.abs((h1 - h0 + 180.0) % 360.0 - 180.0)
    w = area[idx]
    return {"max": round(float(gap.max()), 1), "mean": round(float((gap * w).sum() / max(w.sum(), 1e-9)), 2),
            "regions": int(len(idx)), "worst": int(idx[int(np.argmax(gap))])}


def _de(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64)))


# ---------------------------------------------------------------------------
# 七：总色数


def _class_broken(faithful, i, lab, light: float = 1.0, hue: bool = False) -> bool:
    """区域 i 配成 lab 时中性 / 彩色互换、色味偏了（pal_tint），或明度差超过明度界限的 light 倍；hue 时彩色区域换了色相（_hue_ok）也算。"""
    broken = faithful.broken(int(i), lab, first=True)
    if "category" in broken or "tint" in broken or abs(float(lab[0]) - float(faithful.color[i][0])) > light * float(faithful.tol_l[i]):
        return True
    return hue and not _hue_ok(faithful.ref_h[i], faithful.chroma[i], lab, faithful.tol_h[i])


def _detail_cap(hard: int, opts: dict) -> int:
    """总色数上限：大色块的硬上限，加上细节另开颜色的余量（与硬上限同比例缩放）。"""
    return hard + int(round(int(opts["pal_detail_colors"]) * hard / max(int(opts["pal_colors"]), 1)))


def _rescue(entries, entry_of, color, weight, cand, faithful, cap: int, tags=None, keeps=None) -> None:
    """配到的颜色让区域中性 / 彩色互换、换了色相、或明度差超过界限的 _RESCUE_L 倍时，按权重从大到小改配到最近的、不这样的正在用的颜色；
    没有就用自己的颜色自成一种（之后的区域可以共用），总色数到 cap（_detail_cap，与细节共用余量）为止。
    给了 keeps（重绘时，见 redraw.py）：现在与邻居都分得清的，改配后也要分得清——块已经很大，
    米白的手因为「不够中性」被配成身后浅蓝的天，比微微偏暖更糟；总色数已经到 cap 时，先把两种本来就像的颜色并成一种，
    腾出一个位置（_make_room）。"""
    live = sorted(set(entry_of[entry_of >= 0].tolist()))
    for i in sorted(np.where(cand & (entry_of >= 0))[0], key=lambda j: -weight[j]):
        e = int(entry_of[i])
        if not _class_broken(faithful, int(i), entries[e]["lab"], _RESCUE_L, True):
            continue
        clear = keeps is not None and keeps.ok(int(i), entries[e]["lab"], entries, entry_of)
        options = [(_de(color[i], entries[f]["lab"]), f) for f in live
                   if entries[f]["role"] != "accent" and not _class_broken(faithful, int(i), entries[f]["lab"], _RESCUE_L, True)
                   and (not clear or keeps.ok(int(i), entries[f]["lab"], entries, entry_of))]
        if options:
            best = min(options)[1]
        elif len(set(entry_of[entry_of >= 0].tolist())) >= cap and not (
                keeps is not None and _make_room(entries, entry_of, weight, faithful, keeps)):
            continue
        else:
            e = int(entry_of[i])
            live = sorted(set(entry_of[entry_of >= 0].tolist()))
            role = entries[e]["role"] if entries[e]["role"] in ("lit", "shade") else "lit"
            entries.append({"family": entries[e]["family"], "group": entries[e].get("group"), "step": -1,
                            "lab": _gamut(color[i]), "weight": 0.0, "role": role, "done": True})
            best = len(entries) - 1
            if tags is not None:
                # 自成的颜色按自己的颜色记类别（不沿用救回之前那种颜色的色系），明度对齐到同组最近的一档（仍在明度界限内时），
                # 不为一个区域多开一档明度（T-4）
                lab = tags.lab(entries[best]["lab"])
                if not _class_broken(faithful, int(i), lab, _RESCUE_L, True):
                    entries[best]["lab"] = lab
                entries[best]["family"], entries[best]["group"] = tags.of(entries[best]["lab"], int(entries[e]["family"]))
                grp = _group_of(entries[best])
                levels = [float(entries[f]["lab"][0]) for f in live if entries[f]["role"] != "accent" and _group_of(entries[f]) == grp]
                if levels:
                    lab = entries[best]["lab"].copy()
                    lab[0] = min(levels, key=lambda v: abs(v - lab[0]))
                    if not _class_broken(faithful, int(i), lab, 1.0, True):
                        entries[best]["lab"] = _gamut(lab)
            live.append(best)
        _move(entries, entry_of, weight, i, best)


def _make_room(entries, entry_of, weight, faithful, keeps) -> bool:
    """总色数到顶时腾出一种：同样是受光（或同样是阴影）的两种颜色并成一种，按 _budget 的代价从小到大，取第一对并后
    每个成员的类别、明度、色味都还在界限内，原来与邻居分得清的也仍分得清的。没有这样的一对返回 False。"""
    live = [f for f in sorted(set(entry_of[entry_of >= 0].tolist())) if entries[f]["role"] != "accent"]
    if len(live) < 2:
        return False
    d = _hue_weighted(np.array([entries[f]["lab"] for f in live], np.float64))
    w = np.array([max(entries[f]["weight"], 1e-9) for f in live])
    cost = d * d * (w[:, None] * w[None, :]) / (w[:, None] + w[None, :])
    for flat in np.argsort(cost, axis=None, kind="stable"):
        x, y = divmod(int(flat), len(live))
        if x >= y:
            continue
        a, b = (live[x], live[y]) if w[x] >= w[y] else (live[y], live[x])
        if entries[a]["role"] != entries[b]["role"] or _breaks_class(entries, entry_of, a, b, faithful):
            continue
        members = np.where((entry_of == a) | (entry_of == b))[0]
        clear = [int(i) for i in members if keeps.ok(int(i), entries[int(entry_of[i])]["lab"], entries, entry_of)]
        was, old = entry_of.copy(), entries[a]["lab"]
        wa, wb = max(entries[a]["weight"], 1e-9), max(entries[b]["weight"], 1e-9)
        entries[a]["lab"] = (entries[a]["lab"] * wa + entries[b]["lab"] * wb) / (wa + wb)
        entry_of[was == b] = a
        if all(keeps.ok(i, entries[a]["lab"], entries, entry_of) for i in clear):
            entries[a]["weight"], entries[b]["weight"] = wa + wb, 0.0
            return True
        entries[a]["lab"], entry_of[:] = old, was
    return False


def _breaks_class(entries, entry_of, a, b, faithful) -> bool:
    """条目 a、b 并成加权平均色后，是否有原来保真的成员中性 / 彩色互换或明度出界（_Fidelity 的 category、light 两条）。"""
    wa, wb = max(entries[a]["weight"], 1e-9), max(entries[b]["weight"], 1e-9)
    lab = (entries[a]["lab"] * wa + entries[b]["lab"] * wb) / (wa + wb)
    for i in np.where((entry_of == a) | (entry_of == b))[0]:
        broken = faithful.broken(int(i), lab, first=True)
        if ("category" in broken or "light" in broken or "tint" in broken) and not faithful.broken(int(i), entries[int(entry_of[i])]["lab"], first=True):
            return True
    return False


def _budget(entries, entry_of, limit: int, conflicts=(), faithful=None):
    """总色数超过 limit 时反复合并两种颜色，按 Ward 代价（合并后加权平方误差的增量，w_a·w_b/(w_a+w_b)·d²，
    d 是色相加倍的色差，跨色系再乘 _CROSS_FAMILY）从小到大挑：先并小面积、相近的颜色，大面积的不同档留着；
    先并同一色系里只差明暗的颜色，组织（色系 × 明度档）因此保住。会让相邻的不同材质（或阴影与受光部）同色的合并排到最后。
    （D-8 之前合并先按「会不会让成员不保真」挑，代价只在不保真的合并之间比较：保真界限很宽，界内的合并再远也算免费，
    挑出来的常常不是最近的一对。现在保真与相邻对比交给之后的 _refine。）"""
    used = sorted(set(entry_of[entry_of >= 0].tolist()))
    remap = {e: k for k, e in enumerate(used)}
    entries = [entries[e] for e in used]
    entry_of = np.array([remap.get(int(e), -1) for e in entry_of], np.int64)
    while len(entries) > max(limit, 1):
        lab = np.array([entry["lab"] for entry in entries], np.float64)
        d = _hue_weighted(lab)
        fam = np.array([entry["family"] for entry in entries])
        # 先并同一色系里的相邻档，跨色系（会改掉一种材质的色相）的合并代价加大
        d = np.where(fam[:, None] != fam[None, :], d * _CROSS_FAMILY, d)
        w = np.array([max(entry["weight"], 1e-9) for entry in entries])
        cost = d * d * (w[:, None] * w[None, :]) / (w[:, None] + w[None, :])
        for x, y, _len in conflicts:
            ex, ey = entry_of[x], entry_of[y]
            if ex >= 0 and ey >= 0 and ex != ey:
                cost[ex, ey] = cost[ey, ex] = cost[ex, ey] + 1e3
        accent = np.array([entry["role"] == "accent" for entry in entries])
        cost[accent, :] = np.inf
        cost[:, accent] = np.inf
        np.fill_diagonal(cost, np.inf)
        if not np.isfinite(cost).any():
            break
        a, b = divmod(int(np.argmin(cost)), len(entries))
        if faithful is not None:
            # 按代价从小到大，取第一对不让任何成员换了类别（中性 / 彩色）或明度出界的合并（白框不被并进浅色、灰不被并进彩色）；
            # 都会时仍取代价最小的一对
            for flat in np.argsort(cost, axis=None, kind="stable"):
                x, y = divmod(int(flat), len(entries))
                if x >= y or not np.isfinite(cost[x, y]):
                    continue
                if not _breaks_class(entries, entry_of, x, y, faithful):
                    a, b = x, y
                    break
        keep, drop = (a, b) if entries[a]["weight"] >= entries[b]["weight"] else (b, a)
        wa, wb = max(entries[keep]["weight"], 1e-9), max(entries[drop]["weight"], 1e-9)
        entries[keep]["lab"] = (entries[keep]["lab"] * wa + entries[drop]["lab"] * wb) / (wa + wb)
        entries[keep]["weight"] = wa + wb
        entry_of[entry_of == drop] = keep
        entry_of[entry_of > drop] -= 1
        entries.pop(drop)
    return entries, entry_of


def _tighten(entries, entry_of, color, weight, cand, tol: float, neutral: float) -> None:
    """收紧（D-8）：配到的颜色离区域自己的颜色超过 tol 的区域，按权重从大到小，改配到 tol 以内最近的颜色
    （中性 / 彩色同类、不是点睛色）；没有就用自己的颜色自成一种（色系、色相组跟原来的档走），之后的区域可以共用。"""
    for i in sorted(np.where(cand & (entry_of >= 0))[0], key=lambda j: -weight[j]):
        e = int(entry_of[i])
        if _de(color[i], entries[e]["lab"]) <= tol:
            continue
        grey = math.hypot(color[i][1], color[i][2]) < neutral
        best, best_d = -1, tol
        for f, entry in enumerate(entries):
            if entry["role"] == "accent" or (math.hypot(entry["lab"][1], entry["lab"][2]) < neutral) != grey:
                continue
            d = _de(color[i], entry["lab"])
            if d <= best_d:
                best, best_d = f, d
        if best < 0:
            role = entries[e]["role"] if entries[e]["role"] in ("lit", "shade") else "lit"
            entries.append({"family": entries[e]["family"], "group": entries[e].get("group"), "step": -1,
                            "lab": _gamut(color[i]), "weight": 0.0, "role": role, "done": True})
            best = len(entries) - 1
        _move(entries, entry_of, weight, i, best)


def _refine(entries, entry_of, color, share, weight, cand, faithful, keeps, family, fam_group, opts, extra=None, linked=None,
            tags=None) -> None:
    """颜色数定下后重新分配（D-8），颜色数不变：
    - 分配：区域（按面积从大到小）改配到离自己最近的颜色；原来保真的，只能换到保真的颜色；原来与 keeps 里的邻居
      分得清的，换了也要分得清（不把提取时分开的相邻两块配成一样）；
    - 更新：每种颜色取成员按面积的均值，色度取成员色度的均值（不因色相平均而发灰）；
    两步轮流做，到没有区域再换或 pal_refine 轮为止（k-means 的 Lloyd 迭代，从组织好的调色盘出发）。
    然后挪颜色：用处最小的一种（去掉后成员改配到次近的颜色，面积加权的平方误差增得最少）挪到偏得最远的区域上，
    再分配、更新；Σ 面积 × min(色差, _SWAP_CAP)² 没有变小就撤回，换下一种候选（最多三种）。挪过去不许让那个色相组的
    明度档数（_LEVEL_DE 内算一档）超过 pal_steps + 1，也不超过原来（组织不被挪乱）；最多挪 pal_swaps 次。
    extra(i, lab) 是额外的条件（细节与父区域的关系），原来满足的，换色、改色后也要满足；linked(i) 是与 i 有这种关系的区域。"""
    iters = int(opts["pal_refine"])
    cap = int(opts["pal_steps"]) + 1
    _lloyd(entries, entry_of, color, share, weight, cand, faithful, keeps, iters, extra, linked, cap, tags)
    idx = np.where(cand & (entry_of >= 0))[0]
    if len(idx) == 0:
        return

    def labs_of():
        return np.array([entries[int(e)]["lab"] for e in entry_of[idx]], np.float64)

    def cost():
        d2 = ((color[idx] - labs_of()) ** 2).sum(1)
        return float((share[idx] * np.minimum(d2, _SWAP_CAP ** 2)).sum())

    def unmet():
        return 0 if extra is None else sum(1 for j in idx if not extra(int(j), entries[int(entry_of[j])]["lab"]))

    swaps = 0
    while swaps < int(opts["pal_swaps"]):
        before = cost()
        broken = unmet()
        used = [f for f in sorted(set(entry_of[idx].tolist())) if entries[f]["role"] != "accent"]
        if len(used) < 2:
            break
        pal = np.array([entries[f]["lab"] for f in used], np.float64)
        dist = ((color[idx][:, None] - pal[None]) ** 2).sum(-1)
        pos = {f: k for k, f in enumerate(used)}
        cur = np.array([pos.get(int(e), -1) for e in entry_of[idx]])
        loss = []
        for k in range(len(used)):
            m = cur == k
            other = np.delete(dist[m], k, axis=1)
            loss.append(float((share[idx][m] * (other.min(1) - dist[m, k])).sum()) if m.any() else 0.0)
        own = ((color[idx] - labs_of()) ** 2).sum(1) * share[idx]
        done = False
        for k in np.argsort(loss, kind="stable")[:3]:
            f = used[int(k)]
            pick = None
            for j in np.argsort(-np.where(entry_of[idx] == f, 0.0, own), kind="stable")[:30]:
                i = int(idx[int(j)])
                fam = int(family[i])
                grp = int(fam_group[fam]) if fam >= 0 else -1
                if tags is not None:
                    fam, grp = tags.of(tags.lab(color[i]), fam)
                gkey = _group_of if tags is None else tags.key
                here = gkey({"family": fam, "group": grp})
                levels = [float(entries[u]["lab"][0]) for u in used if u != f and gkey(entries[u]) == here]
                if _levels(levels + [float(color[i][0])]) > max(cap, _levels(levels)):
                    continue
                pick = (i, fam, grp)
                break
            if pick is None:
                continue
            saved = (copy.deepcopy(entries), entry_of.copy())
            i, fam, grp = pick
            lab = _gamut(color[i]) if tags is None else tags.lab(_gamut(color[i]))
            entries[f].update({"lab": lab, "family": fam, "group": grp, "step": -1})
            _move(entries, entry_of, weight, i, f)
            _lloyd(entries, entry_of, color, share, weight, cand, faithful, keeps, iters, extra, linked, cap, tags)
            if cost() < before - 1e-12 and unmet() <= broken:
                done = True
                break
            entries[:] = saved[0]
            entry_of[:] = saved[1]
        if not done:
            break
        swaps += 1


def _lloyd(entries, entry_of, color, share, weight, cand, faithful, keeps, iters: int, extra=None, linked=None, cap: int = 0,
           tags=None) -> None:
    """见 _refine：分配、更新轮流做 iters 轮（没有区域再换就停）。点睛色不参与。tags（_Tags）给了时改色后类别跟着颜色走。"""
    idx = sorted(np.where(cand & (entry_of >= 0))[0].tolist(), key=lambda j: -share[j])
    # 只在正在用的颜色之间换（没人用的颜色再拿出来用，等于多开一种）
    live = sorted(set(entry_of[entry_of >= 0].tolist()))
    for _round in range(iters):
        moved = 0
        for i in idx:
            e = int(entry_of[i])
            best, best_d = e, _de(color[i], entries[e]["lab"])
            # 原来满足的条件（保真、与 keeps 里的邻居分得清、额外条件），换了颜色也要满足；原来就不满足的不强求
            # （保真界限不随色差单调：色相差、色度差的界限会挡住色差很小的颜色，强求反而配得更远）
            was_faithful = faithful(i, entries[e]["lab"])
            was_apart = keeps.ok(i, entries[e]["lab"], entries, entry_of)
            was_related = extra is None or extra(i, entries[e]["lab"])
            for f in live:
                entry = entries[f]
                if f == e or entry["role"] == "accent":
                    continue
                d = _de(color[i], entry["lab"])
                if d >= best_d - 1e-9:
                    continue
                if was_faithful and not faithful(i, entry["lab"]):
                    continue
                if was_apart and not keeps.ok(i, entry["lab"], entries, entry_of):
                    continue
                if was_related and extra is not None and not extra(i, entry["lab"]):
                    continue
                best, best_d = f, d
            if best != e:
                _move(entries, entry_of, weight, i, best)
                moved += 1
        for f, entry in enumerate(entries):
            if entry["role"] == "accent":
                continue
            m = np.where(entry_of == f)[0]
            m = m[cand[m]]
            if len(m) == 0:
                continue
            w = np.maximum(share[m], 1e-12)
            lab = (color[m] * w[:, None]).sum(0) / w.sum()
            c0 = math.hypot(lab[1], lab[2])
            if c0 > 1e-6:
                lab[1:] *= float((np.hypot(color[m, 1], color[m, 2]) * w).sum() / w.sum()) / c0
            lab = _gamut(lab)
            tag = (entry["family"], entry.get("group"))
            if tags is not None and entry["family"] >= -1:
                # 类别跟着成员走（_Tags）：成员按面积多半是中性色的，颜色仍是中性色（色度压回 pal_neutral 以内）；
                # 否则是彩色，色度不低于下限，原来记作中性的归入色相最近的色系
                grey = float(w[np.hypot(color[m, 1], color[m, 2]) < tags.neutral].sum()) >= 0.5 * float(w.sum())
                lab = tags.grey(lab) if grey else tags.lab(lab)
                tag = tags.of(lab, int(entry["family"]))
            if cap:
                # 改色不许让所在色相组的明度档数超过 cap（也不超过原来）；换了色相组的，按新组算
                gkey = _group_of if tags is None else tags.key
                grp = gkey({"family": tag[0], "group": tag[1]})
                others = [float(entries[u]["lab"][0]) for u in live if u != f and entries[u]["role"] != "accent" and gkey(entries[u]) == grp]
                now = others + [float(entry["lab"][0])] if grp == gkey(entry) else others
                if _levels(others + [float(lab[0])]) > max(cap, _levels(now)):
                    continue
            old = (entry["lab"], entry["family"], entry.get("group"))
            entry["lab"], entry["family"], entry["group"] = lab, tag[0], tag[1]
            if extra is None:
                continue
            # 有额外条件时：改了颜色后，原来满足条件的成员（及与它们相连的细节、父区域）都还要满足，否则不改
            touched = set(int(j) for j in np.where(entry_of == f)[0])
            for j in list(touched):
                touched.update(linked(j))
            entry["lab"] = old[0]
            held = [j for j in touched if extra(j, entries[int(entry_of[j])]["lab"])]
            entry["lab"] = lab
            if not all(extra(j, entries[int(entry_of[j])]["lab"]) for j in held):
                entry["lab"], entry["family"], entry["group"] = old
        if not moved and _round > 0:
            break


def _group_of(entry) -> int:
    """颜色所属的色相组（中性色记为 -1）。"""
    return int(entry.get("group", -1)) if entry["family"] >= 0 else -1


class _Tags:
    """颜色的类别跟着颜色走（T-4）。收紧、合并、重新分配都会挪颜色：合并后的颜色留着较重一方的色系号，
    取成员均值后中性色带上了彩度、彩色掉到 pal_chroma_floor 以下，色相组的明度档数于是记在错的组上，
    中性 / 彩色的界线附近的颜色在两类之间来回（暗调的骑士：占画面三成的暗褐在色度 0.028 与 0.035 之间，
    明度档的统计跟着在 4.9 与 6.7 之间跳）。规则（即四）：色度低于 pal_neutral 的是中性色；否则是彩色，
    色度不低于 pal_chroma_floor；原来记作中性的彩色颜色归入色相最近的色系。"""

    def __init__(self, fam_hue, fam_group, opts):
        self.fam_hue = np.asarray(fam_hue, np.float64)
        self.fam_group = np.asarray(fam_group, np.int64)
        self.neutral = float(opts["pal_neutral"])
        self.floor = float(opts["pal_chroma_floor"])
        self.hue_tol = float(opts["pal_family_hue"])
        # 数明度档用的色相片：色系的色相从小到大，相邻两个差不超过 _LINK_HUE 的色相组连成一片
        self.patch = {int(g): int(g) for g in self.fam_group.tolist()}
        order = np.argsort(self.fam_hue, kind="stable")
        for k in range(len(order)):
            f1, f2 = int(order[k]), int(order[(k + 1) % len(order)])
            if f1 != f2 and _hue_gap(self.fam_hue[f1], self.fam_hue[f2]) <= _LINK_HUE:
                a, b = self._root(int(self.fam_group[f1])), self._root(int(self.fam_group[f2]))
                if a != b:
                    self.patch[b] = a

    def _root(self, g: int) -> int:
        while self.patch[g] != g:
            g = self.patch[g]
        return g

    def key(self, entry) -> int:
        """数明度档时颜色归哪一片（中性色 -1）。"""
        g = _group_of(entry)
        return self._root(g) if g in self.patch else g

    def lab(self, lab) -> np.ndarray:
        """彩色的色度托到 pal_chroma_floor（中性色不动）。"""
        lab = np.asarray(lab, np.float64)
        c = math.hypot(lab[1], lab[2])
        if c < self.neutral or c >= self.floor:
            return lab
        out = lab.copy()
        out[1:] *= self.floor / c
        return _gamut(out)

    def grey(self, lab) -> np.ndarray:
        """中性色：色度压到 pal_neutral 以内（不改明度、色相）。"""
        lab = np.asarray(lab, np.float64)
        c = math.hypot(lab[1], lab[2])
        if c < self.neutral:
            return lab
        out = lab.copy()
        out[1:] *= 0.9 * self.neutral / c
        return out

    def of(self, lab, family: int) -> tuple[int, int]:
        """(色系, 色相组)；中性色为 (-1, -1)。没有彩色色系的画面里彩色颜色保持原来的标记。"""
        if math.hypot(lab[1], lab[2]) < self.neutral:
            return -1, -1
        if len(self.fam_hue) == 0:
            return family, (int(self.fam_group[family]) if 0 <= family < len(self.fam_group) else -1)
        hue = math.degrees(math.atan2(lab[2], lab[1])) % 360.0
        if not 0 <= family < len(self.fam_hue):
            # 原来记作中性（或没有色系）的：归入色相最近的色系；原来就是彩色的保留原色系（合并、取均值挪不远色相）
            family = int(min(range(len(self.fam_hue)), key=lambda f: _hue_gap(hue, self.fam_hue[f])))
        return family, int(self.fam_group[family])

    def settle(self, entries, lift: bool = True) -> None:
        """按现在的颜色重记类别；lift 时彩色先托到色度下限。"""
        for entry in entries:
            if entry["role"] == "accent" or entry["family"] < -1:
                continue
            if lift:
                entry["lab"] = self.lab(entry["lab"])
            entry["family"], entry["group"] = self.of(entry["lab"], int(entry["family"]))


def _true_up(entries, entry_of, color, share, cand, faithful, keeps) -> None:
    """重绘时（redraw.py）最后校正一遍：每种颜色取自己成员按面积的平均（色度取成员色度的平均，不发灰）。
    之前的更新受明度档数的限制，常有一种颜色留着旧成员的样子（帽子独占一种颜色，却比自己灰一截）。
    校正后成员原来的保真、与邻居的分别都要还在，否则不动。"""
    for f in sorted(set(entry_of[cand & (entry_of >= 0)].tolist())):
        if entries[f]["role"] == "accent":
            continue
        members = np.where((entry_of == f) & cand)[0]
        w = np.maximum(share[members], 1e-12)
        lab = (color[members] * w[:, None]).sum(0) / w.sum()
        c = math.hypot(lab[1], lab[2])
        if c > 1e-6:
            lab[1:] *= float((np.hypot(color[members, 1], color[members, 2]) * w).sum() / w.sum()) / c
        old, lab = entries[f]["lab"], _gamut(lab)
        held = [(int(i), faithful(int(i), old), keeps.ok(int(i), old, entries, entry_of)) for i in np.where(entry_of == f)[0]]
        entries[f]["lab"] = lab
        if any((was and not faithful(i, lab)) or (clear and not keeps.ok(i, lab, entries, entry_of)) for i, was, clear in held):
            entries[f]["lab"] = old


def _cap_levels(entries, entry_of, cap: int, key=_group_of, cond=None) -> None:
    """每个色相组（中性色算一组）正在用的颜色最多 cap 档明度（T-4）。收紧（_tighten）为不保真的区域各开一种颜色，
    凑总色数（_budget）只按色差合并，不看明度档，合并完常常一组七八档；救回（_rescue）、细节（_place_details）自成的颜色
    又各带一档；之后的重新分配只保证不再变多。超出的组把组里颜色的明度按权重做一维最优分段（_jenks）分成 cap 档，
    每种颜色的明度取所在档的加权均值，色相、色度不动（组内各色系共用这几档明度，与二相同）。
    cond(i, lab) 给了时（救回、细节之后再收）：一种颜色对齐后，原来满足 cond 的成员（保真、阴影 / 细节关系、与邻居分得清）
    必须仍满足，否则这种颜色不对齐——这时救回、细节自成的颜色可以多占一档。"""
    used = sorted(set(int(e) for e in entry_of if e >= 0))
    groups: dict[int, list[int]] = {}
    for e in used:
        if entries[e]["role"] != "accent" and entries[e]["family"] >= -1:
            groups.setdefault(key(entries[e]), []).append(e)
    for members in groups.values():
        values = np.array([float(entries[e]["lab"][0]) for e in members])
        if _levels(values) <= cap:
            continue
        w = np.array([max(float(entries[e]["weight"]), 1e-9) for e in members])
        for seg in _jenks(values, w, cap, _LEVEL_DE):
            level = float((values[seg] * w[seg]).sum() / w[seg].sum())
            for k in seg:
                e = members[k]
                lab = np.asarray(entries[e]["lab"], np.float64).copy()
                lab[0] = level
                if cond is None:
                    entries[e]["lab"] = _gamut(lab)
                    continue
                held = [int(i) for i in np.where(entry_of == e)[0] if cond(int(i), entries[e]["lab"])]
                old = entries[e]["lab"]
                entries[e]["lab"] = _gamut(lab)
                if not all(cond(i, entries[e]["lab"]) for i in held):
                    entries[e]["lab"] = old


def _levels(values, tol: float = _LEVEL_DE) -> int:
    """明度档数：从暗到亮，与上一档差不到 tol 的算同一档。"""
    count, last = 0, -math.inf
    for v in sorted(values):
        if v - last >= tol:
            count, last = count + 1, v
    return count


def _distinct(color, share, sal, use, faithful) -> int:
    """画面里有几种「不同的固有色」：受光的材质区域按权重从大到小做领头聚类，能被已有领头色保真地代表
    （faithful：色差、明度、类别、色相都在界内）的并入，否则自成一类；只数面积不小于 _FID_SMALL 的类。
    同一种颜色的许多块（两张脸的肤色）只算一种，所以它跟着画面内容走，不跟着区域数走。"""
    idx = sorted(np.where(use)[0], key=lambda j: -share[j] * (0.25 + sal[j]))
    leaders: list[int] = []
    mass: list[float] = []
    for i in idx:
        home = next((k for k, j in enumerate(leaders) if faithful(i, color[j])), None)
        if home is None:
            leaders.append(int(i))
            mass.append(float(share[i]))
        else:
            mass[home] += float(share[i])
    return int(sum(1 for m in mass if m >= _FID_SMALL))


def _group_shares(family, fam_group, share, use) -> dict:
    """每个色相组（中性色系算一组，记为 -1）占画布的面积比例（只数大色块）。"""
    out: dict[int, float] = {}
    for i in np.where(use & (family != -2))[0]:
        g = int(fam_group[family[i]]) if family[i] >= 0 else -1
        out[g] = out.get(g, 0.0) + float(share[i])
    return out


def _auto_budget(distinct: int, hard: int) -> int:
    return int(min(max(distinct + _BUDGET_EXTRA, _BUDGET_MIN), hard))


def _hue_weighted(lab: np.ndarray) -> np.ndarray:
    """两两色差，色相分量（ΔH = 2√(C1·C2)·sin(Δh/2)）加倍：凑色数时宁可并明度、彩度相近的，也不换色相。"""
    c = np.hypot(lab[:, 1], lab[:, 2])
    h = np.arctan2(lab[:, 2], lab[:, 1])
    dl = lab[:, None, 0] - lab[None, :, 0]
    dc = c[:, None] - c[None, :]
    dh = 2.0 * np.sqrt(c[:, None] * c[None, :]) * np.sin(0.5 * (h[:, None] - h[None, :]))
    return np.sqrt(dl * dl + dc * dc + (_HUE_WEIGHT * dh) ** 2)


# ---------------------------------------------------------------------------
# 去无边色块（T-3）

_FUSE_SUPPORT = 0.35  # 两块之间的边界有真实边缘支持的长度占比低于它，才算「没有边」（渐变被切开的色带）
_FUSE_TEX_SUPPORT = 0.9  # 纹理强度满的两块之间（pal_tex > 0 时），支持占比低于它就算没有边（T-4：厚涂的骑士，纹理里的分界 35–90% 有支持）
_FUSE_SMALL = 0.003  # 面积小于画布这么多的区域才按代价并给邻居（碎块）
_FUSE_REF = 0.004  # 碎块的代价预算 = pal_fuse² × 它（面积 × 色差² 的单位）：面积占画布 0.4% 的碎块与邻居差 pal_fuse 以内才并，越小的放得越宽
_FUSE_SAL = 4.0  # 碎块的代价按主体度加权（× 1 + 它 · 主体度）：脸、手上的小块难并
_FUSE_EDGE = 1.0  # 碎块的代价按周边的边缘支持加权（× 1 + 它 · 支持比例）：轮廓清楚的小东西难并


class _Fuser:
    """去无边色块的并查集：每组记成员、面积、颜色和（成员颜色 × 面积）、主体度和；每组对每个邻居组记
    [边界像素对数, 其中有真实边缘支持的个数, 「两侧是两样东西」的把握 × 像素对数]。"""

    def __init__(self, partition: dict, limit: float, tex_gain: float = 0.0, apart: float = 0.0):
        extraction = partition["extraction"]
        self.area = np.asarray(partition["area"], np.float64)
        count = len(self.area)
        alive = self.area > 0
        self.limit = limit
        # 纹理强度（提取记在区域上，没有记的当作 0）× 面积，并组时相加
        self.tex_gain = float(tex_gain)
        self.apart = float(apart)
        strength = np.zeros(count, np.float64)
        for item in extraction["regions"]:
            if 0 <= int(item["id"]) < count:
                strength[int(item["id"])] = float(item.get("tex", 0.0))
        self.tex = strength * self.area
        self.tonal_structure = {
            int(item["id"]) for item in extraction["regions"] if item.get("tonal_structure")
        }
        self.fill = np.asarray(partition["fill"], np.float64)
        self.root = np.arange(count)
        self.members = {i: [i] for i in np.where(alive)[0].tolist()}
        self.mass = self.area.copy()
        self.total = self.fill * self.area[:, None]
        self.sal = np.clip(np.asarray(partition["saliency"], np.float64), 0.0, 1.0) * self.area
        self.canvas = max(float(self.area.sum()), 1.0)
        self.version = np.zeros(count, np.int64)
        self.adj: list[dict[int, list]] = [dict() for _ in range(count)]
        for item in extraction["boundaries"]:
            a, b = int(item["a"]), int(item["b"])
            if a == b or not (alive[a] and alive[b]) or "edge_px" not in item:
                continue
            rec = self.adj[a].get(b)
            if rec is None:
                rec = [0.0, 0.0, 0.0]
                self.adj[a][b] = rec
                self.adj[b][a] = rec
            rec[0] += float(item["edge_px"])
            rec[1] += float(item["supported_px"])
            rec[2] += float(item.get("apart_px", 0.0))

    def colour(self, r: int) -> np.ndarray:
        return self.total[r] / max(self.mass[r], 1e-9)

    def stale(self, r: int, vr: int) -> bool:
        return self.root[r] != r or vr != self.version[r]

    def drift(self, group: list, lab: np.ndarray) -> float:
        return float(np.max(np.linalg.norm(self.fill[group] - lab, axis=1)))

    def mixed(self, r: int, s: int) -> np.ndarray:
        return (self.total[r] + self.total[s]) / max(self.mass[r] + self.mass[s], 1e-9)

    def unite(self, r: int, s: int) -> int:
        """并 s 组和 r 组，留下较大一组的那一块。返回留下的组。"""
        if self.mass[s] > self.mass[r]:
            r, s = s, r
        self.root[self.members[s]] = r
        self.members[r] = self.members[r] + self.members.pop(s)
        self.mass[r] += self.mass[s]
        self.total[r] += self.total[s]
        self.sal[r] += self.sal[s]
        self.tex[r] += self.tex[s]
        self.version[r] += 1
        self.version[s] += 1
        self.adj[r].pop(s, None)
        for other, rec in self.adj[s].items():
            if other == r:
                continue
            self.adj[other].pop(s, None)
            prev = self.adj[r].get(other)
            merged = list(rec) if prev is None else [x + y for x, y in zip(prev, rec)]
            self.adj[r][other] = merged
            self.adj[other][r] = merged
        self.adj[s] = {}
        return r

    def parted(self, rec) -> bool:
        """有把握是两样东西（pal_apart）：不并。"""
        return self.apart > 0.0 and rec[2] >= self.apart * rec[0]

    # -- 一：没有边的相邻两块

    def _edgeless(self, rec, tex: float = 0.0) -> bool:
        """边界有支持的长度不到 _FUSE_SUPPORT（纹理区按两侧纹理强度的较小者 t 提高到 _FUSE_TEX_SUPPORT）算没有边。"""
        need = _FUSE_SUPPORT + (_FUSE_TEX_SUPPORT - _FUSE_SUPPORT) * tex
        return rec[0] > 0 and rec[1] < need * rec[0] and not self.parted(rec)

    def _push_pairs(self, heap, r: int) -> None:
        for s, rec in self.adj[r].items():
            # 纹理区（pal_tex > 0 时）：两侧都是纹理时，笔触、绒毛的起伏在边界上处处留下「支持」，
            # 只有几乎整条都有支持的才是轮廓（T-4）
            tex = min(self.texture(r), self.texture(s)) if self.tex_gain > 0 else 0.0
            if r not in self.tonal_structure and s not in self.tonal_structure and self._edgeless(rec, tex):
                heapq.heappush(heap, (_de(self.colour(r), self.colour(s)), r, s, int(self.version[r]), int(self.version[s])))

    def bands(self) -> None:
        """从颜色最近的一对开始；并后的颜色离每个成员自己的颜色不超过 limit 才并。"""
        heap: list = []
        for r in list(self.members):
            self._push_pairs(heap, r)
        while heap:
            _d, r, s, vr, vs = heapq.heappop(heap)
            if self.stale(r, vr) or self.stale(s, vs):
                continue
            group = self.members[r] + self.members[s]
            if self.drift(group, self.mixed(r, s)) > self.limit:
                continue
            self._push_pairs(heap, self.unite(r, s))

    # -- 二：碎块

    def texture(self, r: int) -> float:
        return float(self.tex[r] / max(self.mass[r], 1e-9))

    def _small(self, r: int):
        """碎块 r 的 (代价, 并给哪个邻居)；不是碎块或没有邻居时 None。代价 = 面积占比 × 与邻居的色差²，
        按主体度、周边的边缘支持加权；邻居取色差 / √(共享边界占周长的比例 + 0.05) 最小的（与 tonesplit 的碎块并法相同）。
        纹理区（pal_tex，T-4）：t = 碎块与邻居纹理强度的较小者（纹理材质里的一块，周围也是纹理），面积门槛乘 1 + pal_tex·t、
        代价除以它；周边的边缘支持按 1 − t 打折——纹理里的边缘支持是笔触、绒毛的起伏，不是轮廓。"""
        share = self.mass[r] / self.canvas
        if r in self.tonal_structure or share >= _FUSE_SMALL * (1.0 + self.tex_gain) or not self.adj[r]:
            return None
        perim = sum(rec[0] for rec in self.adj[r].values())
        held = sum(rec[1] for rec in self.adj[r].values())
        lab = self.colour(r)
        best, best_key, best_de = None, math.inf, 0.0
        for s, rec in self.adj[r].items():
            if s in self.tonal_structure or self.parted(rec):
                continue
            de = _de(lab, self.colour(s))
            key = de / math.sqrt(rec[0] / max(perim, 1.0) + 0.05)
            if key < best_key:
                best, best_key, best_de = s, key, de
        if best is None:
            return None
        tex = min(self.texture(r), self.texture(best)) if self.tex_gain > 0 else 0.0
        scale = 1.0 + self.tex_gain * tex
        if share >= _FUSE_SMALL * scale:
            return None
        sal = self.sal[r] / max(self.mass[r], 1e-9)
        cost = share * best_de * best_de * (1.0 + _FUSE_SAL * sal) * (1.0 + _FUSE_EDGE * (1.0 - tex) * held / max(perim, 1.0)) / scale
        return cost, best

    def specks(self) -> None:
        """代价从小到大，不超过 limit² × _FUSE_REF 的碎块并给它的邻居；邻居（大块）并后的颜色离它的成员不超过 limit。"""
        budget = self.limit * self.limit * _FUSE_REF
        heap = []
        for r in list(self.members):
            found = self._small(r)
            if found is not None:
                heap.append((found[0], r, int(self.version[r])))
        heapq.heapify(heap)
        while heap:
            cost, r, vr = heapq.heappop(heap)
            if cost > budget:
                break
            if self.stale(r, vr):
                continue
            found = self._small(r)
            if found is None:
                continue
            if found[0] > cost + 1e-15:
                heapq.heappush(heap, (found[0], r, vr))
                continue
            s = found[1]
            if self.drift(self.members[s], self.mixed(r, s)) > self.limit:
                continue
            keep = self.unite(r, s)
            for item in [keep, *self.adj[keep]]:
                again = self._small(item)
                if again is not None:
                    heapq.heappush(heap, (again[0], item, int(self.version[item])))


def fuse(partition: dict, limit: float, tex_gain: float = 0.0, apart: float = 0.0) -> dict:
    """去无边色块，在配色之前（palette_mode=off 时也做）：
    一、相邻两块之间的边界（两块之间全部边界段合起来）有真实边缘支持的长度不到 _FUSE_SUPPORT 时并成一块：
       天空、墙面、桌面这类缓渐变上被切开的色带没有边，并回去；物体的轮廓即使很淡（浅色皮肤对浅色墙），大部分长度上有边，不并。
       从颜色最近的一对开始，并后的颜色（成员颜色按面积的均值）离每个成员自己的颜色不超过 limit 才并——
       长渐变并成几条宽色带，而不是一个两头都不像的颜色。
    二、碎块：面积不到 _FUSE_SMALL 的区域按代价（面积 × 与邻居的色差²，主体上、轮廓有边的加重）从小到大并给邻居，
       代价预算 limit² × _FUSE_REF：小而与周围差不多的色块（纹理、杂斑）不单独画，小而醒目的（眼镜框、樱桃、嘴）留下。
    纹理区（tex_gain = pal_tex > 0，T-4）：两侧都是纹理的边界，支持占比要到 _FUSE_TEX_SUPPORT 才算有边（一里的门槛按纹理强度提高）；
       纹理里的碎块面积门槛、代价预算放宽（见 _small）。纹理强度由提取记在区域上（tonesplit.mark_texture）。
    apart（pal_apart > 0，C-1）：提取有把握认为是两样东西的相邻两块，两步都不并。
    边缘支持由提取记在边界上（tonesplit.mark_support），没有记的分区（material、rd）原样返回。区域编号不变：
    并掉的区域面积记 0（与 detail.at_level 相同），留下的是较大一组的那一块（它的种类、所属材质）。不修改传入的分区。"""
    extraction = partition.get("extraction")
    if limit <= 0 or extraction is None or not any("support" in item for item in extraction["boundaries"]):
        return partition
    work = _Fuser(partition, limit, tex_gain, apart)
    before = len(work.members)
    work.bands()
    work.specks()
    if len(work.members) == before:
        return partition
    target = work.root.copy()
    return _fused(partition, target, {r: work.colour(r) for r in work.members})


def _fused(partition: dict, target: np.ndarray, colours: dict) -> dict:
    """按 target（旧区域 → 留下的区域）重建分区，编号不变，并掉的区域面积记 0；留下的区域颜色取 colours。"""
    area = np.asarray(partition["area"], np.float64)
    count = len(area)
    labels = target.astype(np.int32)[partition["labels"]]
    new_area = np.bincount(target, weights=area, minlength=count)
    safe = np.maximum(new_area, 1e-9)

    def pooled(values):
        values = np.asarray(values, np.float64)
        if values.ndim == 1:
            return np.bincount(target, weights=area * values, minlength=count) / safe
        return np.stack([np.bincount(target, weights=area * values[:, c], minlength=count) for c in range(values.shape[1])], 1) / safe[:, None]

    fill = np.asarray(partition["fill"], np.float32).copy()
    for r, lab in colours.items():
        fill[r] = lab
    alive = new_area > 0
    hexes = list(partition["hex"])
    for r in colours:
        hexes[r] = lab_to_hex(fill[r])
    buckets: dict[str, float] = {}
    for i in np.where(alive)[0]:
        buckets[hexes[i]] = buckets.get(hexes[i], 0.0) + float(new_area[i])
    tot = float(new_area.sum()) + 1e-6
    palette = [{"hex": key, "ratio": round(value / tot, 4)} for key, value in sorted(buckets.items(), key=lambda item: -item[1])]
    extraction = partition["extraction"]
    regions = []
    for item in extraction["regions"]:
        i = int(item["id"])
        if not alive[i]:
            continue
        new = dict(item)
        new["area"] = float(new_area[i])
        if i in colours:
            new["lab"] = [round(float(v), 4) for v in fill[i]]
            new["hex"] = hexes[i]
        material = int(target[int(item.get("material", i))])
        new["material"] = material
        if material == i and new.get("kind") == "shade":
            new["kind"] = "material"
        parent = int(item.get("parent", -1))
        if parent >= 0:
            parent = int(target[parent])
            new["parent"] = parent if parent != i else -1
        regions.append(new)
    bounds: dict[tuple[int, int], dict] = {}
    for item in extraction["boundaries"]:
        a, b = int(target[item["a"]]), int(target[item["b"]])
        if a == b:
            continue
        pair = (min(a, b), max(a, b))
        prev = bounds.get(pair)
        if prev is None:
            new = dict(item)
            new["a"], new["b"] = pair
            bounds[pair] = new
            continue
        prev["length"] = float(prev.get("length", 0.0)) + float(item.get("length", 0.0))
        if item["type"] == "material":
            prev["type"] = "material"
        if item.get("lined"):
            prev["lined"] = True
        if "edge_px" in item:
            prev["edge_px"] = float(prev.get("edge_px", 0.0)) + float(item["edge_px"])
            prev["supported_px"] = float(prev.get("supported_px", 0.0)) + float(item["supported_px"])
            prev["support"] = round(prev["supported_px"] / max(prev["edge_px"], 1e-9), 4)
            if "apart_px" in item:
                prev["apart_px"] = float(prev.get("apart_px", 0.0)) + float(item["apart_px"])
                prev["apart"] = round(prev["apart_px"] / max(prev["edge_px"], 1e-9), 4)
    out = dict(partition)
    out.update(
        {
            "labels": labels,
            "fill": fill,
            "mean": pooled(partition["mean"]).astype(np.float32),
            "area": new_area,
            "saliency": pooled(partition["saliency"]).astype(np.float32),
            "chroma": pooled(partition["chroma"]).astype(np.float32),
            "hex": hexes,
            "palette": palette,
            "region_count": int(np.count_nonzero(alive)),
            "previews": {**partition["previews"], "l1": _paint(labels, fill)},
            "extraction": {
                **extraction,
                "regions": regions,
                "boundaries": list(bounds.values()),
                "materials": int(sum(1 for item in regions if item["kind"] == "material")),
                "shade_parts": int(sum(1 for item in regions if item["kind"] == "shade")),
                "details": int(sum(1 for item in regions if item.get("layer") == "detail")),
                "fused": int(count - np.count_nonzero(alive) - np.count_nonzero(np.asarray(partition["area"]) <= 0)),
            },
        }
    )
    return out


# ---------------------------------------------------------------------------
# 八：同色相邻合并


def _parted(extraction: dict | None, limit: float) -> frozenset:
    """综合线索有把握（≥ limit）是两样东西的相邻两块；没开或没有记的为空。"""
    if limit <= 0.0 or extraction is None:
        return frozenset()
    return frozenset((min(int(item["a"]), int(item["b"])), max(int(item["a"]), int(item["b"])))
                     for item in extraction["boundaries"] if item.get("apart", 0.0) >= limit)


def _pairs(labels: np.ndarray, extraction: dict | None) -> list[tuple[int, int, str, float]]:
    """相邻区域对、边界类型和长度（像素）；没有提取信息（rd 分区）时类型记为 none。"""
    if extraction is not None:
        return [(int(item["a"]), int(item["b"]), item["type"], float(item.get("length", 0.0))) for item in extraction["boundaries"]]
    count = int(labels.max()) + 1
    keys = []
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        mask = a != b
        keys.append(np.minimum(a[mask], b[mask]).astype(np.int64) * count + np.maximum(a[mask], b[mask]))
    if not keys:
        return []
    uniq, num = np.unique(np.concatenate(keys), return_counts=True)
    return [(int(k // count), int(k % count), "none", float(c)) for k, c in zip(uniq.tolist(), num.tolist())]


def _merge_groups(count: int, pairs, entry_of, alive, cross: bool = False, owner=None) -> np.ndarray:
    """同色相邻的区域并成一组；材质边两侧不并，除非 cross（不描轮廓线、做了去无边色块时：同色的两块画出来本来就看不出边）。
    owner：每个区域的物体编号（可选），跨物体的不并。"""
    root = np.arange(count)

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    for a, b, kind, _length in pairs:
        if (kind == "material" and not cross) or not (alive[a] and alive[b]):
            continue
        if entry_of[a] != entry_of[b] or entry_of[a] < 0 or (owner is not None and owner[a] != owner[b]):
            continue
        ra, rb = find(a), find(b)
        if ra != rb:
            root[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(count)])


def _rebuild(partition: dict, fill: np.ndarray, groups: np.ndarray, extraction: dict | None):
    """按合并组重建分区（新数组、新提取信息，不改原分区）。返回 (新分区, 旧 id → 新 id)。"""
    area = np.asarray(partition["area"], np.float64)
    count = len(area)
    alive = area > 0
    roots = sorted(set(groups[alive].tolist()))
    remap = np.full(count, -1, np.int64)
    new_id = {r: k for k, r in enumerate(roots)}
    for i in range(count):
        if alive[i]:
            remap[i] = new_id[int(groups[i])]
    n = len(roots)
    if n == int(np.count_nonzero(alive)) and np.all(remap[alive] == np.arange(count)[alive]):
        labels = partition["labels"]
    else:
        lut = np.where(remap >= 0, remap, 0).astype(np.int32)
        labels = lut[partition["labels"]]
    w = np.zeros(n)
    sal = np.zeros(n)
    chroma = np.zeros(n)
    mean = np.zeros((n, 3))
    new_fill = np.zeros((n, 3), np.float32)
    src_sal = np.asarray(partition["saliency"], np.float64)
    src_chroma = np.asarray(partition["chroma"], np.float64)
    src_mean = np.asarray(partition["mean"], np.float64)
    biggest = np.full(n, -1, np.int64)
    for i in np.where(alive)[0]:
        k = remap[i]
        w[k] += area[i]
        sal[k] += area[i] * src_sal[i]
        chroma[k] += area[i] * src_chroma[i]
        mean[k] += area[i] * src_mean[i]
        if biggest[k] < 0 or area[i] > area[biggest[k]]:
            biggest[k] = i
            new_fill[k] = fill[i]
    safe = np.maximum(w, 1e-9)
    hexes = [lab_to_hex(new_fill[k]) for k in range(n)]
    buckets: dict[str, float] = {}
    for k in range(n):
        buckets[hexes[k]] = buckets.get(hexes[k], 0.0) + float(w[k])
    total = float(w.sum()) + 1e-6
    palette = [{"hex": h, "ratio": round(v / total, 4)} for h, v in sorted(buckets.items(), key=lambda item: -item[1])]
    out = dict(partition)
    out.update(
        {
            "labels": labels,
            "fill": new_fill,
            "mean": (mean / safe[:, None]).astype(np.float32),
            "area": w,
            "saliency": (sal / safe).astype(np.float32),
            # 分层（前景 / 背景、z 序）沿用提取出的色度，配色不改变叠纸结构
            "chroma": (chroma / safe).astype(np.float32),
            "hex": hexes,
            "palette": palette,
            "region_count": n,
            "previews": {**partition["previews"], "palette": _paint(labels, new_fill)},
        }
    )
    if extraction is not None:
        out["extraction"] = _remap_extraction(extraction, remap, biggest, w, new_fill, hexes)
    return out, remap


def _remap_extraction(extraction: dict, remap, biggest, w, fill, hexes) -> dict:
    by_id = {item["id"]: item for item in extraction["regions"]}
    regions = []
    for k in range(len(biggest)):
        members = [i for i in range(len(remap)) if remap[i] == k]
        src = dict(by_id[int(biggest[k])])
        kinds = {by_id[i]["kind"] for i in members if i in by_id}
        parent_old = int(src["material"])
        src.update(
            {
                "id": k,
                "kind": "material" if "material" in kinds else src["kind"],
                "material": int(remap[parent_old]) if remap[parent_old] >= 0 else k,
                "area": float(w[k]),
                "fill": [round(float(v), 4) for v in fill[k]],
                "fill_hex": hexes[k],
                "merged_from": [int(i) for i in members],
            }
        )
        if src["kind"] == "material":
            src["material"] = k
        regions.append(src)
    bounds: dict[tuple[int, int], dict] = {}
    for item in extraction["boundaries"]:
        a, b = int(remap[item["a"]]), int(remap[item["b"]])
        if a < 0 or b < 0 or a == b:
            continue
        pair = (min(a, b), max(a, b))
        prev = bounds.get(pair)
        if prev is None:
            new = dict(item)
            new["a"], new["b"] = pair
            bounds[pair] = new
        else:
            prev["length"] = float(prev.get("length", 0.0)) + float(item.get("length", 0.0))
            if item["type"] == "material":
                prev["type"] = "material"
    return {
        **extraction,
        "regions": regions,
        "boundaries": list(bounds.values()),
        "materials": int(sum(1 for item in regions if item["kind"] == "material")),
        "shade_parts": int(sum(1 for item in regions if item["kind"] == "shade")),
    }


def _paint(labels: np.ndarray, fill: np.ndarray) -> np.ndarray:
    rgb = np.clip(np.round(oklab_to_srgb(np.asarray(fill, np.float32).reshape(1, -1, 3))[0] * 255.0), 0, 255).astype(np.uint8)
    return rgb[labels]


def _describe(entries, entry_of, remap, out, fam_hue, fam_group, opts) -> dict:
    regions_of: dict[int, list[int]] = {}
    for old, e in enumerate(entry_of.tolist()):
        if e >= 0 and remap[old] >= 0:
            regions_of.setdefault(e, set()).add(int(remap[old]))
    area = out["area"]
    total = float(area.sum()) or 1.0
    names = {-1: "neutral", -3: "accent", -4: "shadow"}
    families: dict[int, dict] = {}
    items = []
    for e, entry in enumerate(entries):
        regs = sorted(regions_of.get(e, ()))
        fam = int(entry["family"])
        info = families.setdefault(
            fam,
            {
                "id": fam,
                "kind": names.get(fam, "chromatic"),
                "hue": round(float(fam_hue[fam]), 1) if 0 <= fam < len(fam_hue) else None,
                # 色相组：同色相、饱和度不同的色系（如肤色和木头）同组
                "hue_group": int(fam_group[fam]) if 0 <= fam < len(fam_group) else None,
                "entries": [],
            },
        )
        info["entries"].append(e)
        lab = entry["lab"]
        items.append(
            {
                "id": e,
                "family": fam,
                "role": entry["role"],
                # 来源：明度档（step）、保真修补或拆开相邻材质时自成的一档（own）
                "origin": "step" if entry.get("step", 0) >= 0 else "own",
                "lab": [round(float(v), 4) for v in lab],
                "hex": lab_to_hex(lab),
                "chroma": round(float(math.hypot(lab[1], lab[2])), 4),
                "area": round(float(area[regs].sum()) / total, 4) if regs else 0.0,
                "regions": regs,
            }
        )
    # 每个色系内按明度从暗到亮编档号
    for info in families.values():
        info["entries"].sort(key=lambda e: items[e]["lab"][0])
        for step, e in enumerate(info["entries"]):
            items[e]["step"] = step
        info["steps"] = len(info["entries"])
    region_entry = [-1] * int(out["region_count"])
    for item in items:
        for r in item["regions"]:
            region_entry[r] = item["id"]
    return {
        "mode": "design",
        "shade": opts["pal_shade"],
        "families": sorted(families.values(), key=lambda f: (f["id"] < 0, f["id"])),
        "entries": items,
        "region_entry": region_entry,
        "colors": len(items),
    }

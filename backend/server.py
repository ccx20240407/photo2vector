"""阶段一实验台 API。默认 127.0.0.1:8765，存在 web/dist 时同时托管前端。"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pipeline import StageCache, get_diagnosis, load_rgb, public_diagnosis, resize_max, run_phase1
from presets import ROOT, merge_params, preset_payloads, workbench_samples
import auto_focus
import closeup
import find_faces
import local_sketch
import segment_objects
import stage3
from stage2 import parse_params as parse_stage2_params
from stage2 import vectorize as run_vectorize
from stage3 import _RANGES as STAGE3_RANGES
from stage3 import DRAW_KEYS, EXTRACT_KEYS, PRESETS
from stage3 import draw as run_draw
from stage3 import extract as run_extract
from stage3 import grade, inks
from stage3 import parse_params as parse_stage3_params

HOST = "127.0.0.1"
PORT = 8765
UPLOAD_DIR = ROOT / "outputs" / "uploads"
DIST_DIR = ROOT / "web" / "dist"

_LOCK = threading.Lock()
_STAGE_CACHE = StageCache(limit=3)
_FILE_CACHE: dict[str, tuple[float, np.ndarray]] = {}
_PNG_CACHE: OrderedDict[str, bytes] = OrderedDict()
_SVG_CACHE: OrderedDict[str, tuple[str, str]] = OrderedDict()
_SOURCE_CACHE: OrderedDict[str, dict] = OrderedDict()
_SCENE_CACHE: OrderedDict[str, dict] = OrderedDict()  # 阶段三提取层的场景，键含提取参数
_SCENE_LIMIT = 3
_UPLOADS: dict[str, dict] = {}
SAMPLES = workbench_samples()  # 四张内置 + samples/manifest.json 里的其余样张


class ExtractBody(BaseModel):
    image_id: str
    params: dict = Field(default_factory=dict)
    auto_mode: bool = False


class DiagnoseBody(BaseModel):
    image_id: str


class VectorizeBody(BaseModel):
    image_id: str
    params: dict = Field(default_factory=dict)
    auto_mode: bool = False
    stage2: dict = Field(default_factory=dict)


class IllustrateBody(BaseModel):
    image_id: str
    params: dict = Field(default_factory=dict)
    auto_mode: bool = False
    stage2: dict = Field(default_factory=dict)
    stage3: dict = Field(default_factory=dict)
    # 重点区域的框：[[x0, y0, x1, y1], …]，相对坐标 0–1（左上在前）；空 = 不用
    focus: list[list[float]] = Field(default_factory=list)


# 阶段三面板的可调参数（精选）。layer 与范围、默认值都从 stage3 取，这里只写界面文字、步长和显示条件。
# requires：{参数: [取值…]}，按当前预设与用户改动算出的生效值满足全部条件才起作用，否则界面应置灰或隐藏；"*" = 不为空就行。
# advanced：收进折叠的「高级」组。
_STAGE3_PRESET_META = {
    "faithful": ("写实", "忠于照片的色块，阶段二笔画描线。"),
    "illustration": ("勾线平涂", "色调分离分区 + 重新设计配色 + 轮廓线，扁平插画。"),
    "flat": ("无线平涂", "与勾线平涂同一套分区和配色，不描线。适合主体干净、颜色分明的图。"),
    "poster": ("概括平涂", "以无线平涂为底稿再画一遍：碎块并成大块，每样东西只留两档明暗，轮廓按直线、尖角、长弧重画。"),
}
_STAGE3_CONTROLS = [
    {
        "key": "ink_ref", "label": "照参考图画", "kind": "style",
        "hint": "选一张喜欢的插画，照它的画法重画：只用它那几种颜色，按它的配比和明暗反差派给每一块，直线多的用直刀切明暗，"
                "有描线的照它的粗细描线。图片只用来量，不会保存。",
        "requires": {"palette_mode": ["design"]},
    },
    {
        "key": "sketch", "label": "先认东西再画（实验）", "kind": "toggle",
        "hint": "先用两个很小的模型（共 60 MB，只用 CPU，每张约一秒）认出画面里有什么，写成一份草稿，再由原来的算法照着画：碎块并成大块，"
                "挨着的两样黑的分得开，脸上画简单的眉、眼、嘴，导出的 SVG 一样东西一个图层。照片不会发出去。"
                "打开后，概括、理边这些不再起作用。默认关闭。",
        "requires": {"preset": ["illustration", "flat", "poster"], "photo_detail": [0]},
    },
    {
        "key": "sk_zoom", "label": "自动放大脸和字", "kind": "toggle",
        "hint": "自己找到画面里的脸和读得出的字，放大了细画，不用框选；头发、衣服仍是大块。每放大一处多花几秒。"
                "找字的两个小模型共 16 MB，也只用 CPU。",
        "requires": {"sketch": [1], "preset": ["illustration", "flat", "poster"], "photo_detail": [0]},
    },
    {
        "key": "sk_bold", "label": "轮廓重画", "kind": "range", "step": 0.1,
        "hint": "每样东西的外形整条重画成几段长弧和直线，圆的画圆，像剪纸；里面零碎的小块并掉，条纹、格子留着。"
                "越大越概括，0 关闭，边跟着照片走。原图本身就是线稿的不重画。",
        "requires": {"sketch": [1], "preset": ["illustration", "flat", "poster"], "photo_detail": [0]},
    },
    {
        "key": "sk_tones", "label": "颜色收拢", "kind": "range", "step": 1,
        "hint": "每样东西用几档颜色：1 只有一个底色，2 是底色加一档影子，3 再多一档；特别深的投影另算。皮肤、头发全画面各用一套，"
                "脸、手、腿同一套肤色。0 关闭，颜色跟着照片走。",
        "requires": {"sketch": [1], "preset": ["illustration", "flat", "poster"], "photo_detail": [0]},
    },
    {
        "key": "sk_flat", "label": "扁平", "kind": "range", "step": 0.1,
        "hint": "天空、墙、脸上慢慢变的明暗抹平成一整块，只留照片里真有边界的影子和亮面，像扁平矢量插画。越大抹得越多，影子越少，0 关闭。"
                "再传一张喜欢的扁平插画当参考图，颜色和描线也照它画，那时会自动多抹一些。",
        "requires": {"sketch": [1], "preset": ["illustration", "flat", "poster"], "photo_detail": [0]},
    },
    {
        "key": "sk_broad", "label": "概括乱处", "kind": "range", "step": 0.1,
        "hint": "石头、树叶、皱布、机器这样满是碎块的东西，画成两三种颜色的几大块；红十字、灯这样扎眼的留着，本来就干净的东西不动。"
                "越大越容易算作乱，0 关闭。原图本身就是线稿的不概括。",
        "requires": {"sketch": [1], "preset": ["illustration", "flat", "poster"], "photo_detail": [0]},
    },
    {
        "key": "sk_color", "label": "重新配色", "kind": "range", "step": 0.1,
        "hint": "照插画的办法把整幅画的颜色和明暗重新设计一遍：拉开明暗，说不清的灰定成一种颜色，背景让开，把主体衬出来，挨着的两样东西分得清。"
                "肤色跟着照片。1 全用新配的，0 关闭，用照片的颜色提纯一点。照参考图画、跟参考图的用色时不起作用。",
        "requires": {"sketch": [1], "ink_ref": [""], "grade_ref": [""], "preset": ["illustration", "flat", "poster"], "photo_detail": [0]},
    },
    {
        "key": "photo_detail", "label": "照片细节档", "kind": "toggle",
        "hint": "保留照片中的更多色面，导出的可编辑色块会更多。勾线平涂使用阶段二笔画，无线平涂仍不描线。",
        "requires": {"preset": ["illustration", "flat"]},
    },
    {
        "key": "gen_level", "label": "概括程度", "kind": "range", "step": 0.05,
        "hint": "在分好的色块上再画一遍，并成更大的块。越大，块越少、轮廓越简单；0 关闭，就是无线平涂的底稿。"
                "压着线稿的边、分得清的两样东西最后才并，没有线稿的明暗过渡先并。",
        "requires": {"sketch": [0], "palette_mode": ["design"]},
    },
    {
        "key": "gen_tones", "label": "明暗档数", "kind": "range", "step": 1, "max": 3,
        "hint": "概括时每样东西最多用几档明暗：1 只有一个底色，2 是底色加阴影。概括程度为 0 时不起作用。",
        "requires": {"sketch": [0], "palette_mode": ["design"]},
    },
    {
        "key": "geo_fit", "label": "规整轮廓", "kind": "toggle",
        "hint": "把轮廓重新画一遍：像圆的画成真椭圆（被挡住一段也认得出），直的画直，拐角保持尖，圆角用切线相接。"
                "关闭时用旧的画法，直线容易发弯。",
    },
    {
        "key": "gen_neat", "label": "理边", "kind": "toggle",
        "hint": "去掉边缘上一两个像素宽的碎条，把没有真实边缘的明暗交界抹顺。不并块，颜色不变。"
                "概括程度大于 0 时自带这一步。",
        "requires": {"sketch": [0], "palette_mode": ["design"]},
    },
    {
        "key": "gen_spots", "label": "收碎斑", "kind": "range", "step": 0.05,
        "hint": "卷发、格子布、石头、毛绒这类有纹理的地方，常被切成一片迷彩似的碎块。越大，收成的块越大；0 关闭。"
                "边缘清楚的（牙、眼镜、栏杆）和不碎的地方不动，颜色从原来那几块里挑。",
        "requires": {"sketch": [0], "palette_mode": ["design"]},
    },
    {
        "key": "gen_shade", "label": "重切明暗", "kind": "range", "step": 0.05,
        "hint": "每样东西只留一个底色加干脆的一两刀影子：里面没有清楚边缘的明暗块全部丢掉，按大的受光面重切。越大，丢掉的越多；0 关闭。"
                "胡子、牙齿、眼睛这种有清楚边的，和脸上零星几处高光不动。概括程度大于 0 时不起作用。",
        "requires": {"sketch": [0], "palette_mode": ["design"]},
    },
    {
        "key": "gen_blade", "label": "直刀", "kind": "range", "step": 0.1,
        "hint": "重切明暗时用什么刀法：0 是顺着受光面的弧线，1 是一刀直线，像百叶窗投下的影子。照参考图画时按参考图的直线多少自动定，这里只能再加。",
        "requires": {"palette_mode": ["design"]},
    },
    {
        "key": "objects", "label": "分物体（实验）", "kind": "toggle",
        "hint": "用一个小模型（MobileSAM，约 45 MB，只用 CPU，每张约 3 秒）认出哪些像素是一样东西：手臂不会和同色的地面并成一块，"
                "勾线只画物体的轮廓。色块、颜色、线条仍由原来的算法画。默认关闭。",
        "requires": {"preset": ["illustration", "flat", "poster"], "photo_detail": [0]},
    },
    {
        "key": "faces", "label": "自动画脸（实验）", "kind": "toggle",
        "hint": "用两个小模型（共 3 MB，只用 CPU）找到画面里的脸和眉、眼、唇的位置，不用手画框：每张脸自动放大，皮肤理成一块底色加至多一块阴影，"
                "眉、眼、鼻、唇用几块干净的形状画出来，自成一组，照样能编辑。看不清的不画：墨镜后面的眼睛、口罩后面的嘴、全侧脸、太小的脸。"
                "第一次打开每张脸多算约五秒。默认关闭。",
        "requires": {"sketch": [0], "preset": ["illustration", "flat", "poster"], "photo_detail": [0]},
    },
    {
        "key": "grade_vivid", "label": "提纯", "kind": "range", "step": 0.1,
        "hint": "发闷的颜色提一点彩，暗部偏冷、亮部偏暖，压得太黑的彩色抬亮一点；本来就鲜艳的、灰的不动。"
                "只换颜色，形状和分块不变。0 就是照片原来的颜色。先认东西再画时，用了「重新配色」就不再提纯。",
        "requires": {"ink_ref": [""]},
    },
    {
        "key": "grade_ref", "label": "跟参考图的用色", "kind": "palette",
        "hint": "选一张喜欢的插画，取出它主要的几种颜色，画面里的颜色就往这几种上靠。只换颜色，形状和分块不变。"
                "图片只用来取色，不会保存。",
        "requires": {"ink_ref": [""]},
    },
    {
        "key": "grade_mix", "label": "跟参考图的程度", "kind": "range", "step": 0.05,
        "hint": "越大越像参考图的用色；0 等于不跟。画面里本来鲜艳的、参考图里没有相近颜色的，会自动少动一些。",
        "requires": {"grade_ref": ["*"], "ink_ref": [""]},
    },
    {
        "key": "partition_mode", "label": "分区方式", "kind": "choice",
        "choices": [("material", "固有色分区"), ("tone", "色调分离分区"), ("auto", "自动（按图选择）"), ("rd", "率失真合并"),
                    ("legacy", "旧分区")],
        "hint": "找色块的算法。固有色分区适合线条清楚、颜色平整的图；色调分离分区先把图分成色阶细块再合并相近的颜色，"
                "适合过渡柔和的照片；自动按图的边缘多靠颜色还是多靠明暗在两者之间选（判断不一定对，选错了可以手动改）。"
                "改它会换一套算法，相关控件随之切换。",
    },
    {
        "key": "ts_merge", "label": "颜色差多少才分开", "kind": "range", "step": 0.005, "min": 0.02, "max": 0.15,
        "hint": "色调分离分区里，相邻两块的颜色（OKLab 色差，色相、彩度的差别算得重一些）至少差这么多才保持分开，"
                "差得更少就并成一块。调小，颜色接近的东西也分得开，色块更多；调大，更概括，色块更少。"
                "块数跟着画面走：颜色简单的图块少，复杂的图块多。",
        "requires": {"partition_mode": ["tone", "auto"]},
    },
    {
        "key": "ts_max_regions", "label": "色块数量上限", "kind": "range", "step": 5, "min": 20, "max": 300,
        "hint": "色调分离分区最多留多少个色块。块数本身由上面的颜色门槛定，这里只是上限：超过时先并背景上、颜色最接近的块；"
                "调低就强制更概括，调高不会凭空多出色块。",
        "requires": {"partition_mode": ["tone", "auto"]},
    },
    {
        "key": "ts_diffuse_strength", "label": "分区时的光照校正", "kind": "range", "step": 0.01, "advanced": True,
        "hint": "按估计的平缓光照调整分区。0 关闭，1 使用完整估计。可观察同一材质在明暗变化处如何分块。",
        "requires": {"preset": ["illustration", "flat", "poster"], "partition_mode": ["tone", "auto"]},
    },
    {
        "key": "ts_barrier", "label": "材质边界阈值", "kind": "range", "step": 0.001, "advanced": True,
        "hint": "寻找两个尺度上都存在的颜色边界。较小的正值可保留较弱的材质交界，0 关闭。",
        "requires": {"preset": ["illustration", "flat", "poster"], "partition_mode": ["tone", "auto"]},
    },
    {
        "key": "pal_fuse", "label": "平滑处并色", "kind": "range", "step": 0.005, "min": 0.0, "max": 0.15,
        "hint": "天空、墙面、桌面这类缓渐变上没有真实边缘的色带并成一块，小而与周围差不多的杂斑也并掉；"
                "数值是并后的颜色最多偏离原来几块的颜色多少（OKLab 色差）。调大更平、色块更少，颜色更概括；0 关闭。"
                "只改绘制，不必重新提取。",
        "requires": {"sketch": [0], "partition_mode": ["tone", "auto"]},
    },
    {
        "key": "gradients", "label": "连续光照渐变组数", "kind": "range", "step": 1, "advanced": True,
        "hint": "用可编辑的双色 SVG 渐变表达天空、桌面等处的平缓光照。0 使用纯色，2 最多拟合两组。",
        "requires": {"preset": ["illustration"], "line_mode": ["outline"]},
    },
    {
        "key": "pal_tex", "label": "纹理处并色", "kind": "range", "step": 0.5, "min": 0.0, "max": 6.0,
        "hint": "厚涂的笔触、毛毡、碎石这类有纹理的地方，纹理里的小块和分界处处「有边」，但那是纹理，不是物体的轮廓："
                "两边都是纹理时，分界要几乎整条都有清楚的边才保留，纹理里与周围差不多的小块并掉。数值越大，纹理里的小块并得越多；0 关闭。"
                "只改绘制，不必重新提取。",
        "requires": {"partition_mode": ["tone", "auto"]},
    },
    {
        "key": "mt_rate", "label": "区域合并门槛", "kind": "range", "step": 0.0005, "scale": "log", "min": 0.0001, "max": 0.3,
        "hint": "固有色分区的合并门槛（对数刻度）。越小，保留的区域越多越细；越大，合成越少的大块。",
        "requires": {"partition_mode": ["material", "auto"]},
    },
    {
        "key": "shade_levels", "label": "阴影档数", "kind": "range", "step": 1,
        "hint": "每个固有色区域里最多切出几块阴影。0 是纯平涂。",
        "requires": {"partition_mode": ["material", "tone", "auto"]},
    },
    {
        "key": "rd_regions", "label": "区域数", "kind": "range", "step": 1, "max": 600,
        "hint": "写实分区保留的区域数量。越多越接近原图，越少越概括。",
        "requires": {"partition_mode": ["rd"]},
    },
    {
        "key": "dt_budget", "label": "细节数量上限", "kind": "range", "step": 5, "max": 100,
        "hint": "每张图最多提多少个细节色块（嘴、眼、高光这类叠在大色块上的小块）。0 关闭细节层。",
        "requires": {"partition_mode": ["material", "tone", "auto"]},
    },
    {
        "key": "detail_level", "label": "细节层", "kind": "range", "step": 1,
        "hint": "0 只画大色块；1 加上细节；2 再加细节里的细节。去掉的细节露出下面大色块的颜色。",
        "requires": {"partition_mode": ["material", "tone", "auto"]},
    },
    {
        "key": "tidy_scale", "label": "轮廓光滑度", "kind": "range", "step": 0.5, "max": 12,
        "hint": "抹平锯齿状轮廓的力度。越大越光滑，形状离原图也越远；0 不处理。",
        "requires": {"sketch": [0]},
    },
    {
        "key": "geo_scale", "label": "轮廓概括度", "kind": "range", "step": 0.1,
        "hint": "色块边界的概括尺度（长边 1024 时的像素）。越大，轮廓越规整、越几何；0 保持原样。",
        "requires": {"sketch": [0]},
    },
    {
        "key": "palette_mode", "label": "配色", "kind": "choice",
        "choices": [("off", "沿用分区颜色"), ("design", "重新设计配色")],
        "hint": "重新设计配色会按色系与明度档整理颜色。",
    },
    {
        "key": "pal_colors", "label": "配色数上限", "kind": "range", "step": 1,
        "hint": "大色块最多用几种颜色，超出时先合并最接近的两种；小细节还可以再加两三成（默认 18 + 5，总共不到 24 种）。",
        "requires": {"palette_mode": ["design"]},
    },
    {
        "key": "pal_shade", "label": "阴影色", "kind": "choice",
        "choices": [("darken", "同色变暗"), ("cool", "偏冷色相")],
        "hint": "阴影块的上色方式：把所属颜色变暗，或换成偏蓝的冷色。",
        "requires": {"palette_mode": ["design"]},
    },
    {
        "key": "line_mode", "label": "描线方式", "kind": "choice",
        "choices": [("strokes", "阶段二笔画"), ("outline", "色块轮廓线")],
        "hint": "笔画取阶段二的线稿；轮廓线沿色块的共享边界画，粗细一致。",
    },
    {
        "key": "line_width", "label": "线宽", "kind": "range", "step": 0.1,
        "hint": "轮廓线宽度（长边 1024 时的像素），所有轮廓线同宽。",
        "requires": {"line_mode": ["outline"]},
    },
    {
        "key": "line_color", "label": "线色", "kind": "choice",
        "choices": [("black", "纯黑"), ("tinted", "染色近黑"), ("auto", "自动（暗处用中灰）")],
        "hint": "轮廓线的颜色。自动：两侧都很暗的线改用中灰，其余用黑色。",
        "requires": {"line_mode": ["outline"]},
    },
    {
        "key": "line_color_mode", "label": "笔画配色", "kind": "choice", "advanced": True,
        "choices": [("colored", "同色系深色线"), ("black", "炭黑线"), ("none", "不描线")],
        "hint": "阶段二笔画的颜色。",
        "requires": {"line_mode": ["strokes"]},
    },
    {
        "key": "solid_line_gate", "label": "虚边退线力度", "kind": "range", "advanced": True, "step": 0.01,
        "hint": "实度低于这里的笔画撤掉，交给色块自己显形。",
    },
    {
        "key": "shape_fit_tol", "label": "曲线拟合容差", "kind": "range", "advanced": True, "step": 0.1,
        "hint": "贝塞尔拟合容差。越大，锚点越少、边缘越利落。",
    },
    {
        "key": "dust_scale", "label": "蒙尘拔除力度", "kind": "range", "advanced": True, "step": 0.01,
        "hint": "旧分区：面积开闭的力度。", "requires": {"partition_mode": ["legacy"]},
    },
    {
        "key": "albedo_group", "label": "抗光影聚拢度", "kind": "range", "advanced": True, "step": 0.01,
        "hint": "旧分区：越高越无视明暗。", "requires": {"partition_mode": ["legacy"]},
    },
    {
        "key": "shade_threshold", "label": "块内阴影门槛", "kind": "range", "advanced": True, "step": 0.01,
        "hint": "旧分区：每个大部件最多切一块暗面。", "requires": {"partition_mode": ["legacy"]},
    },
    {
        "key": "palette_k", "label": "调色盘色数", "kind": "range", "advanced": True, "step": 1,
        "hint": "旧分区：主体加权归纳出的色卡数量。", "requires": {"partition_mode": ["legacy"]},
    },
    {
        "key": "bg_simplify", "label": "背景概括力度", "kind": "range", "advanced": True, "step": 0.005,
        "hint": "旧分区：越大，背景越少、越大块。", "requires": {"partition_mode": ["legacy"]},
    },
    {
        "key": "fg_detail", "label": "主体部件精细度", "kind": "range", "advanced": True, "step": 0.002,
        "hint": "旧分区：越小，主体里的固有色部件越多。", "requires": {"partition_mode": ["legacy"]},
    },
]


def _missing(key: str) -> str:
    """靠模型的开关（分物体、自动画脸、先认东西再画）现在能不能用；不能用时写明缺什么。"""
    checks = {"objects": segment_objects.status, "faces": find_faces.status, "sketch": local_sketch.status, "sk_zoom": auto_focus.status}
    state = checks[key]() if key in checks else {"ready": True, "reason": ""}
    if state["ready"]:
        return f"缺一样模型，只找得到另一样。{state['reason']}" if state["reason"] else ""  # 脸和字的模型是两份
    return f"现在用不了，打开也不起作用：{state['reason']}"


def stage3_meta() -> dict:
    presets = []
    defaults_by_preset = {}
    photo_detail_by_preset = {}
    for preset_id in PRESETS:
        name, note = _STAGE3_PRESET_META.get(preset_id, (preset_id, ""))
        resolved = parse_stage3_params({"preset": preset_id})
        defaults_by_preset[preset_id] = resolved
        photo_detail = parse_stage3_params({"preset": preset_id, "photo_detail": 1})
        if photo_detail["photo_detail"]:
            photo_detail_by_preset[preset_id] = photo_detail
        presets.append({"id": preset_id, "name": name, "description": note, "params": dict(PRESETS[preset_id])})
    controls = []
    for spec in _STAGE3_CONTROLS:
        key = spec["key"]
        if key in EXTRACT_KEYS:
            layer = "extract"
        elif key in DRAW_KEYS:
            layer = "draw"
        else:
            raise KeyError(f"{key} 不在阶段三的提取层或绘制层参数里")
        item = {
            "key": key,
            "label": spec["label"],
            "hint": spec["hint"],
            "missing": _missing(key),  # 不为空时直接显示在开关下面
            "kind": spec["kind"],
            "layer": layer,
            "advanced": bool(spec.get("advanced")),
            "requires": spec.get("requires") or {},
            "defaults": {pid: resolved[key] for pid, resolved in defaults_by_preset.items()},
        }
        if key != "photo_detail":
            detail_defaults = {
                pid: resolved[key] for pid, resolved in photo_detail_by_preset.items()
                if resolved[key] != defaults_by_preset[pid][key]
            }
            if detail_defaults:
                item["photo_detail_defaults"] = detail_defaults
        if spec["kind"] == "range":
            lo, hi = STAGE3_RANGES[key]
            item.update(
                min=max(lo, spec.get("min", lo)),
                max=min(hi, spec.get("max", hi)),
                step=spec["step"],
                scale=spec.get("scale", "linear"),
            )
        elif spec["kind"] == "choice":
            item["choices"] = [{"value": value, "label": text} for value, text in spec["choices"]]
        controls.append(item)
    return {"default_preset": stage3.DEFAULTS["preset"], "presets": presets, "params": controls}


def _builtin_path(image_id: str) -> Path | None:
    for sample in SAMPLES:
        if sample["id"] == image_id:
            return Path(sample["path"])
    return None


def _resolve_path(image_id: str) -> Path:
    builtin = _builtin_path(image_id)
    if builtin is not None and builtin.exists():
        return builtin
    uploaded = _UPLOADS.get(image_id)
    if uploaded is not None:
        return Path(uploaded["path"])
    raise HTTPException(404, "找不到这张图")


def _load_cached(image_id: str) -> np.ndarray:
    path = _resolve_path(image_id)
    stamp = path.stat().st_mtime
    found = _FILE_CACHE.get(image_id)
    if found is not None and found[0] == stamp:
        return found[1]
    rgb = load_rgb(path)
    # 交互分辨率到 1024，原图先收到 2560，避免超大图把内存撑满。
    rgb = resize_max(rgb, 2560)
    _FILE_CACHE[image_id] = (stamp, rgb)
    return rgb


def _thumb(rgb: np.ndarray, longest: int = 160) -> bytes:
    small = resize_max(rgb, longest)
    return _encode_png(small)


def _encode_png(array: np.ndarray) -> bytes:
    if array.ndim == 2:
        image = array
    elif array.shape[2] == 4:
        image = cv2.cvtColor(array, cv2.COLOR_RGBA2BGRA)
    else:
        image = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise HTTPException(500, "PNG 编码失败")
    return buf.tobytes()


def _png_url(key: str, array: np.ndarray) -> str:
    cached = _PNG_CACHE.get(key)
    if cached is None:
        cached = _encode_png(array)
        _PNG_CACHE[key] = cached
        while len(_PNG_CACHE) > 160:
            _PNG_CACHE.popitem(last=False)
    else:
        _PNG_CACHE.move_to_end(key)
    return f"/api/cache/{key}.png"


def _image_token(image_id: str, rgb: np.ndarray) -> str:
    path = _resolve_path(image_id)
    return f"{image_id}:{path.stat().st_mtime}:{rgb.shape}"


def _resolve_extract_params(body: ExtractBody, diag: dict) -> dict:
    raw = dict(body.params or {})
    preset = raw.get("preset")
    auto = bool(body.auto_mode) or preset == "auto"
    if not auto:
        return merge_params(raw)
    params = dict(diag["recommended_params"])
    for key, value in raw.items():
        if key == "preset" or key not in params:
            continue
        params[key] = value
    return merge_params(params)


def _sample_record(sample: dict, rgb: np.ndarray, builtin: bool) -> dict:
    return {
        "id": sample["id"],
        "filename": sample["filename"],
        "short": sample.get("short") or "上传",
        "title": sample.get("title") or sample["filename"],
        "scene": sample.get("scene") or "本地上传",
        "scene_preset": sample.get("scene_preset"),
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "builtin": builtin,
        # 手标的重点框（样张清单的 focus 字段），工作台拿来当示例；上传的图没有
        "focus": [list(box) for box in sample.get("focus") or []],
        "thumb_url": f"/api/samples/{sample['id']}/thumb",
        "image_url": f"/api/samples/{sample['id']}/image",
    }


def _restore_uploads() -> None:
    if not UPLOAD_DIR.exists():
        return
    for path in sorted(UPLOAD_DIR.glob("up_*.png")):
        image_id = path.stem
        _UPLOADS[image_id] = {
            "id": image_id,
            "filename": path.name,
            "short": "上传",
            "title": "本地图片",
            "scene": "本地上传",
            "scene_preset": None,
            "path": str(path),
        }


app = FastAPI(title="Photo2Vector Phase 1", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/samples")
def list_samples():
    records = []
    for sample in SAMPLES:
        rgb = _load_cached(sample["id"])
        records.append(_sample_record(sample, rgb, True))
    for uploaded in _UPLOADS.values():
        rgb = _load_cached(uploaded["id"])
        records.append(_sample_record(uploaded, rgb, False))
    return {"samples": records}


@app.get("/api/samples/{image_id}/image")
def sample_image(image_id: str):
    path = _resolve_path(image_id)
    media = "image/webp" if path.suffix.lower() == ".webp" else "image/jpeg"
    if path.suffix.lower() == ".png":
        media = "image/png"
    return FileResponse(path, media_type=media)


@app.get("/api/samples/{image_id}/thumb")
def sample_thumb(image_id: str):
    rgb = _load_cached(image_id)
    return Response(content=_thumb(rgb), media_type="image/png")


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "空文件")
    if len(raw) > 30 * 1024 * 1024:
        raise HTTPException(413, "图片超过 30MB")
    decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(400, "无法解码这张图片")
    rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    rgb = resize_max(rgb, 2560)
    image_id = "up_" + hashlib.sha1(raw).hexdigest()[:12]
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{image_id}.png"
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    record = {
        "id": image_id,
        "filename": file.filename or f"{image_id}.png",
        "short": "上传",
        "title": file.filename or "本地图片",
        "scene": "本地上传",
        "scene_preset": None,
        "path": str(path),
    }
    with _LOCK:
        _UPLOADS[image_id] = record
        _FILE_CACHE[image_id] = (path.stat().st_mtime, rgb)
    return _sample_record(record, rgb, False)


@app.get("/api/presets")
def list_presets():
    return {"presets": preset_payloads()}


@app.post("/api/phase1/diagnose")
def diagnose(body: DiagnoseBody):
    with _LOCK:
        rgb = _load_cached(body.image_id)
        token = _image_token(body.image_id, rgb)
        diag = get_diagnosis(rgb, token)
        public = public_diagnosis(diag)
    return {
        "image_id": body.image_id,
        "diagnosis": public,
        "recommended_params": public["recommended_params"],
    }


@app.post("/api/phase1/extract")
def extract(body: ExtractBody):
    with _LOCK:
        rgb = _load_cached(body.image_id)
        token = _image_token(body.image_id, rgb)
        diag = get_diagnosis(rgb, token)
        params = _resolve_extract_params(body, diag)
        result = run_phase1(rgb, params, cache=_STAGE_CACHE, token=token, diagnosis=diag)
        images = {
            "original": _png_url(result.keys["original"], result.original),
            "smoothed": _png_url(result.keys["smoothed"], result.smoothed),
            "energy": _png_url(result.keys["energy"], result.energy),
            "soft_ink": _png_url(result.keys["soft_ink"], result.soft),
            "final_line": _png_url(result.keys["final_line"], result.final),
            "final_rgba": _png_url(result.keys["final_rgba"], result.rgba),
            "w_tex": _png_url(result.keys["w_tex"], result.w_tex),
        }
        if result.single_line is not None:
            images["single_line"] = _png_url(result.keys["single_line"], result.single_line)
        if result.band_images:
            for name, array in result.band_images.items():
                images[name] = _png_url(result.keys[name], array)
    return {
        "image_id": body.image_id,
        "timings_ms": result.timings_ms,
        "cache": result.cache_hits,
        "stats": result.stats,
        "params": params,
        "diagnosis": result.diagnosis,
        "images": images,
    }


def _source_key(token: str, params: dict) -> str:
    blob = json.dumps({"token": token, "params": params}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:20]


def _vector_filename(image_id: str) -> str:
    for sample in SAMPLES:
        if sample["id"] == image_id:
            return f"{sample['short']}_vector_stage2.svg"
    return "上传_vector_stage2.svg"


def _illustration_filename(image_id: str) -> str:
    for sample in SAMPLES:
        if sample["id"] == image_id:
            return f"{sample['short']}_illustration.svg"
    return "上传_illustration.svg"


@app.post("/api/stage2/vectorize")
def vectorize_api(body: VectorizeBody):
    with _LOCK:
        rgb = _load_cached(body.image_id)
        token = _image_token(body.image_id, rgb)
        diag = get_diagnosis(rgb, token)
        params = _resolve_extract_params(
            ExtractBody(image_id=body.image_id, params=body.params, auto_mode=body.auto_mode),
            diag,
        )
        key = _source_key(token, params)
        found = _SOURCE_CACHE.get(key)
        phase_ms = 0.0
        if found is None:
            started = time.perf_counter()
            result = run_phase1(rgb, params, cache=_STAGE_CACHE, token=token, diagnosis=diag)
            phase_ms = (time.perf_counter() - started) * 1000.0
            if result.ink is None or result.oklab is None:
                raise HTTPException(500, "阶段一没有留下可矢量化的墨线")
            found = {
                "ink": result.ink,
                "oklab": result.oklab,
                "energy_norm": result.energy_norm,
                "w_tex": diag.get("w_tex_256"),
                "width": int(result.stats["width"]),
                "height": int(result.stats["height"]),
            }
            _SOURCE_CACHE[key] = found
            _SOURCE_CACHE.move_to_end(key)
            while len(_SOURCE_CACHE) > 4:
                _SOURCE_CACHE.popitem(last=False)
        else:
            _SOURCE_CACHE.move_to_end(key)
        out = run_vectorize(
            found["ink"],
            found["oklab"],
            body.stage2,
            (found["width"], found["height"]),
            source_key=key,
        )
        filename = _vector_filename(body.image_id)
        svg_blob = json.dumps({"src": key, "stage2": out["params"]}, sort_keys=True, default=str)
        svg_key = hashlib.sha1(svg_blob.encode("utf-8")).hexdigest()[:20]
        _SVG_CACHE[svg_key] = (filename, out["svg_text"])
        _SVG_CACHE.move_to_end(svg_key)
        while len(_SVG_CACHE) > 24:
            _SVG_CACHE.popitem(last=False)
    return {
        "image_id": body.image_id,
        "svg_text": out["svg_text"],
        "svg_url": f"/api/cache/{svg_key}.svg",
        "filename": filename,
        "vector_data": out["vector_data"],
        "vector_stats": out["vector_stats"],
        "timings_ms": {
            "stage2": out["vector_stats"]["stage2_ms"],
            "phase1": round(phase_ms, 2),
        },
        "cache": {"phase1": phase_ms == 0.0},
        "params": out["params"],
    }


async def _reference_image(file: UploadFile) -> np.ndarray:
    """上传的参考图 → RGB。只在内存里用，不保存。"""
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "空文件")
    if len(raw) > 30 * 1024 * 1024:
        raise HTTPException(413, "图片超过 30MB")
    decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(400, "无法解码这张图片")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


@app.post("/api/stage3/palette")
async def reference_palette(file: UploadFile = File(...)):
    """参考图 → 主要的几种颜色（十六进制，从多到少），给 grade_ref 用。图片不保存。"""
    return {"colors": grade.read_palette(await _reference_image(file))}


@app.post("/api/stage3/style")
async def reference_style(file: UploadFile = File(...)):
    """参考图 → 画法（有哪几种墨、各占多少、直线多少、描不描线），给 ink_ref 用。图片不保存。"""
    style = inks.read_style(await _reference_image(file))
    if len(style["inks"]) < 2:
        raise HTTPException(422, "这张图里没有找到两种以上平涂的颜色，换一张色块清楚的插画试试")
    return {"style": inks.pack(style), **style}


@app.get("/api/stage3/meta")
def stage3_meta_api():
    return stage3_meta()


@app.post("/api/stage3/illustrate")
def illustrate_api(body: IllustrateBody):
    with _LOCK:
        rgb = _load_cached(body.image_id)
        token = _image_token(body.image_id, rgb)
        diag = get_diagnosis(rgb, token)
        params = _resolve_extract_params(
            ExtractBody(image_id=body.image_id, params=body.params, auto_mode=body.auto_mode),
            diag,
        )
        key = _source_key(token, params)
        found = _SOURCE_CACHE.get(key)
        phase_ms = 0.0
        if found is None:
            started = time.perf_counter()
            result = run_phase1(rgb, params, cache=_STAGE_CACHE, token=token, diagnosis=diag)
            phase_ms = (time.perf_counter() - started) * 1000.0
            if result.ink is None or result.oklab is None:
                raise HTTPException(500, "阶段一没有留下可矢量化的墨线")
            found = {
                "ink": result.ink,
                "oklab": result.oklab,
                "energy_norm": result.energy_norm,
                "w_tex": diag.get("w_tex_256"),
                "width": int(result.stats["width"]),
                "height": int(result.stats["height"]),
            }
            _SOURCE_CACHE[key] = found
            _SOURCE_CACHE.move_to_end(key)
            while len(_SOURCE_CACHE) > 4:
                _SOURCE_CACHE.popitem(last=False)
        else:
            _SOURCE_CACHE.move_to_end(key)
        stage2_params = parse_stage2_params(body.stage2)
        paths_blob = json.dumps({"src": key, "stage2": stage2_params}, sort_keys=True, default=str)
        paths_key = hashlib.sha1(paths_blob.encode("utf-8")).hexdigest()[:20]
        user3 = parse_stage3_params(body.stage3)
        extract_params = {name: user3[name] for name in EXTRACT_KEYS}
        # 分物体（可选）：没开、或缺模型时为 None，说明写进返回值；标签图按图缓存
        objects, objects_note = segment_objects.for_params(rgb, user3)
        scene_blob = json.dumps({"paths": paths_key, "extract": extract_params, **({"objects": True} if objects is not None else {})},
                                sort_keys=True, default=str)
        scene_key = hashlib.sha1(scene_blob.encode("utf-8")).hexdigest()[:20]
        scene = _SCENE_CACHE.get(scene_key)
        stage2_ms = 0.0
        extract_ms = 0.0
        if scene is None:
            # 场景不在缓存里：阶段二出笔画，再提取
            stage2_started = time.perf_counter()
            vector = run_vectorize(
                found["ink"],
                found["oklab"],
                stage2_params,
                (found["width"], found["height"]),
                source_key=key,
            )
            stage2_ms = (time.perf_counter() - stage2_started) * 1000.0
            extract_started = time.perf_counter()
            scene = run_extract(
                found["oklab"],
                vector["vector_data"]["paths"],
                user3,
                display_size=(found["width"], found["height"]),
                source_key=key,
                paths_key=paths_key,
                w_tex=found.get("w_tex"),
                energy_norm=found.get("energy_norm"),
                source_rgb=rgb,
                objects=objects,
            )
            extract_ms = (time.perf_counter() - extract_started) * 1000.0
            _SCENE_CACHE[scene_key] = scene
            while len(_SCENE_CACHE) > _SCENE_LIMIT:
                _SCENE_CACHE.popitem(last=False)
        else:
            _SCENE_CACHE.move_to_end(scene_key)
        # 先认东西再画（可选）：本地写一份草稿，再找出要放大细画的脸和字；没开、或缺模型时为 None，说明写进返回值
        sketch_started = time.perf_counter()
        plan, sketch_note = local_sketch.for_params(rgb, user3)
        spots, zoom_note = auto_focus.for_params(rgb, user3, (found["width"], found["height"]), plan) if plan is not None else (None, {"status": "off"})
        sketch_ms = (time.perf_counter() - sketch_started) * 1000.0 if plan is not None else 0.0
        # 重点区域、自动找到的脸和字：每处放大后单独提取（按窗口缓存，挪一个框只重算那一个），挂到全图场景上
        focus_started = time.perf_counter()
        faces, faces_note = find_faces.for_params(rgb, user3) if plan is None else (None, {"status": "off"})
        if body.focus or faces or spots:
            scene = closeup.add_focus(scene, rgb, body.focus, user3, stage2=stage2_params, objects=objects, faces=faces, spots=spots)
        focus_ms = (time.perf_counter() - focus_started) * 1000.0 if body.focus or faces or spots else 0.0
        if plan is not None:
            scene = {**scene, "sketch": plan}
        # 场景里的绘制层参数是提取时那套预设的默认值，这里把当前的整套绘制参数都传给 draw
        draw_started = time.perf_counter()
        illustrated = run_draw(scene, {name: user3[name] for name in DRAW_KEYS})
        draw_ms = (time.perf_counter() - draw_started) * 1000.0
        illustrated["params"] = user3
        illustrated["illustration_stats"]["stage3_ms"] = round(extract_ms + focus_ms + sketch_ms + draw_ms, 2)
        filename = _illustration_filename(body.image_id)
        svg_blob = json.dumps(
            {"src": key, "paths": paths_key, "stage3": user3, "focus": body.focus},
            sort_keys=True,
            default=str,
        )
        svg_key = hashlib.sha1(svg_blob.encode("utf-8")).hexdigest()[:20]
        _SVG_CACHE[svg_key] = (filename, illustrated["svg_text"])
        _SVG_CACHE.move_to_end(svg_key)
        while len(_SVG_CACHE) > 24:
            _SVG_CACHE.popitem(last=False)
        preview_key = hashlib.sha1((svg_key + ":preview").encode("utf-8")).hexdigest()[:20]
        images = {
            "p0_flat": _png_url(preview_key + "-p0", illustrated["previews"]["p0"]),
            "l0_layout": _png_url(preview_key + "-l0", illustrated["previews"]["l0"]),
            "l1_parts": _png_url(preview_key + "-l1", illustrated["previews"]["l1"]),
            "l2_final": _png_url(preview_key + "-l2", illustrated["previews"]["final"]),
            "saliency_map": _png_url(preview_key + "-sal", illustrated["previews"]["l0"]),
            "flat_regions": _png_url(preview_key + "-flat", illustrated["previews"]["l1"]),
            "routed_strokes": _png_url(preview_key + "-strokes", illustrated["previews"]["strokes"]),
        }
    return {
        "image_id": body.image_id,
        "svg_text": illustrated["svg_text"],
        "svg_url": f"/api/cache/{svg_key}.svg",
        "filename": filename,
        "images": images,
        "palette": illustrated["palette"],
        "illustration_stats": illustrated["illustration_stats"],
        "shapes": illustrated["shapes"],
        "size": illustrated["size"],
        "timings_ms": {
            **illustrated["timings_ms"],
            "stage3": round(extract_ms + focus_ms + sketch_ms + draw_ms, 2),
            "stage2": round(stage2_ms, 2),
            "phase1": round(phase_ms, 2),
            "extract": round(extract_ms, 2),
            "focus": round(focus_ms, 2),
            "sketch": round(sketch_ms, 2),
            "draw": round(draw_ms, 2),
        },
        "cache": {"phase1": phase_ms == 0.0, **illustrated["cache"], "scene": extract_ms == 0.0},
        # 这一次算了哪几层：提取层（慢）只在提取参数变了时重算，否则复用场景只重画
        "layers": {
            "extract": {"ran": extract_ms > 0.0, "ms": round(extract_ms, 2)},
            "focus": {"ran": focus_ms > 0.0, "ms": round(focus_ms, 2), "windows": len(scene.get("focus") or [])},
            "draw": {"ran": True, "ms": round(draw_ms, 2)},
        },
        "params": illustrated["params"],
        # 分物体：off / used / unavailable（带原因），见 segment_objects.for_params
        "objects": objects_note,
        # 自动画脸：off / used（找到几张、画了几张）/ unavailable（带原因），见 closeup.report_faces；said 是一句话版本
        "faces": {**(faces_report := closeup.report_faces(faces_note, scene)), "said": closeup.describe_faces(faces_report)},
        # 先认东西再画：off / used（几样东西、几张脸、耗时）/ unavailable（带原因），见 local_sketch.for_params
        "sketch": {**sketch_note, "said": local_sketch.describe(sketch_note)},
        # 自动放大：off / used（几张脸、哪些字、放大了几处）/ unavailable（带原因），见 auto_focus.for_params
        "zoom": {**(zoom_report := auto_focus.report(zoom_note, scene)), "said": auto_focus.describe(zoom_report)},
        # 每个重点框怎么样了，与请求里的 focus 同序，见 closeup.report
        "focus": closeup.report(body.focus, scene, illustrated["illustration_stats"]),
    }


@app.get("/api/stage2/export_svg")
def export_svg(key: str):
    return cached_svg(key)


@app.get("/api/cache/{key}.svg")
def cached_svg(key: str):
    item = _SVG_CACHE.get(key)
    if item is None:
        raise HTTPException(404, "SVG 缓存已过期，请重新概括")
    filename, text = item
    disposition = f"attachment; filename=\"vector_stage2.svg\"; filename*=UTF-8''{quote(filename)}"
    return Response(
        content=text.encode("utf-8"),
        media_type="image/svg+xml",
        headers={"Content-Disposition": disposition, "Cache-Control": "no-cache"},
    )


@app.get("/api/cache/{key}.png")
def cached_png(key: str):
    data = _PNG_CACHE.get(key)
    if data is None:
        raise HTTPException(404, "缓存已过期，请重新提取")
    return Response(
        content=data,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


def _mount_frontend() -> None:
    if not DIST_DIR.exists():
        return
    app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="web")


_restore_uploads()
_mount_frontend()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()

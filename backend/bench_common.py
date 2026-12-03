"""基准脚本共用：对比图标题字体回退，以及与机器有关的耗时门槛。"""

from __future__ import annotations

import os
from pathlib import Path

from PIL import ImageFont

_CJK_FONT_PATHS = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/wenquanyi/wqy-zenhei/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto/NotoSansCJK-Regular.ttc",
)
# 没有中日韩字体时，面板标题退回英文，避免画成方框。
_CJK_OK = False
_TITLE_EN = {
    "原图": "Original",
    "单层未分带对照": "Single-layer control",
    "暗部层线稿": "Shadow band lines",
    "中调层线稿": "Midtone band lines",
    "高光层线稿": "Highlight band lines",
    "三色分带叠看": "Band overlay",
    "多层合成线稿": "Multi-band composite",
    "PS 减淡基线": "PS dodge baseline",
    "纹理蒙版": "Texture mask",
    "分区去纹理图": "Zoned de-textured",
    "全自动线稿": "Auto lines",
    "阶段一位图线稿": "Stage 1 raster lines",
    "阶段二锚点显微镜": "Stage 2 anchor microscope",
    "阶段二最终 SVG 矢量线稿": "Stage 2 final SVG lines",
    "形态学平涂底稿": "morphological flat base",
    "固有色完整大部件 (无碎光影)": "intrinsic-colour parts (no shading bits)",
    "纯叠纸递归色块 (含单层暗面)": "recursive paper-stack shapes (one shade layer)",
    "最终线面矢量插画 SVG": "Final line+shape SVG",
    "忠实预设 (faithful)": "Faithful preset",
    "插画预设 (illustration)": "Illustration preset",
    "插画预设 ΔE 热图": "Illustration dE heat-map",
}


def load_font(size: int) -> ImageFont.ImageFont:
    global _CJK_OK
    for path in _CJK_FONT_PATHS:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, size=size)
            except OSError:
                continue
            _CJK_OK = True
            return font
    _CJK_OK = False
    return ImageFont.load_default()


def display_title(title: str) -> str:
    if _CJK_OK:
        return title
    for zh, en in sorted(_TITLE_EN.items(), key=lambda item: -len(item[0])):
        title = title.replace(zh, en)
    return "".join(ch for ch in title if ord(ch) < 128 or ch in "·").strip()


_STRICT_TIMING = os.environ.get("P2V_STRICT_TIMING") == "1"


def timing_issue(message: str, failures: list[str]) -> None:
    """耗时门槛与机器有关：默认只告警，P2V_STRICT_TIMING=1 时才算失败。"""
    if _STRICT_TIMING:
        failures.append(message)
    else:
        print(f"  [警告] {message}（设 P2V_STRICT_TIMING=1 可转为失败）", flush=True)

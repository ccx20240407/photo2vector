"""照用户的分区规则画成品（原型，2026-12-27，说明见 ../zones.md）：不用认东西的大模型，只在主线的分块上接着并，再重画轮廓、配色。

用法：python docs/research/zones/draw.py 场景.npz 输出.svg [--scratch] [--no-face]
场景：流程存下的场景文件（stage3.save_scene）。--scratch 从头分块，不用主线的；--no-face 不画脸。
脸：场景里带着研究分支的草稿时，借它里面的脸廓和五官（3 MB 的找脸模型找的），别的一概不借。

正式接进流程时要改的：主线的分块直接拿绘制层手里的，不必画出来再认回去；partition 不必照抄 sketch.partition 的后半。"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[3] / "backend"), str(HERE.parent)]

import stage3  # noqa: E402
from blocks import DUST, blocks, family, far_to_near, packed, pairs, refine, tint  # noqa: E402
from metrics import objects, render  # noqa: E402
from stage3 import silhouette, sketch, swatches  # noqa: E402
from stage3.edge_routing import lab_to_hex  # noqa: E402
from stage3.focus import palette_shares  # noqa: E402


def options(**more) -> dict:
    full = stage3.parse_params({"preset": "flat", **more})
    return {name: full[name] for name in stage3.DRAW_KEYS}


# ====================== 分块 ======================


def main_blocks(scene: dict) -> np.ndarray:
    """主线成品（无线平涂）里的色块：同色又相连的一片算一块，太小的并进共有的边最长的邻居。"""
    plain = {name: value for name, value in scene.items() if name not in ("sketch", "faces", "focus", "focus_photo")}
    svg = stage3.draw(plain, options())["svg_text"]
    height, width = np.asarray(scene["lab"]).shape[:2]
    labels = packed(objects.blocks(render.render(render.shapes_only(svg), crisp=True), (width, height)))
    for _ in range(12):
        area = np.bincount(labels.ravel())
        small = area < DUST * labels.size
        if not small.any():
            break
        to, best = np.arange(len(area)), np.zeros(len(area))
        a, b, length, _edge = pairs(labels, np.zeros(labels.shape))
        for i, j, n in zip(a.tolist(), b.tolist(), length.tolist()):
            for p, q in ((i, j), (j, i)):
                if small[p] and (area[q], q) > (area[p], p) and n > best[p]:
                    best[p], to[p] = n, q
        for _hop in range(8):
            to = to[to]
        labels = packed(to[labels])
    return labels


def as_plan(labels: np.ndarray, thing: np.ndarray, lab: np.ndarray) -> dict:
    """把「第几样东西」写成草稿的样子，后面的步骤只认草稿。东西没有名字，只有编号。"""
    height, width = labels.shape
    owner, things = thing[labels], []
    for k in range(int(thing.max()) + 1):
        y, x = np.nonzero(owner == k)
        corners = [[float(x.min()), float(y.min())], [float(x.max()), float(y.min())], [float(x.max()), float(y.max())]]
        things.append({"name": f"东西 {k + 1}", "color": lab_to_hex(np.median(lab[owner == k], axis=0)), "fill": "auto",
                       "kind": "smooth", "width": 0.0, "polys": [corners]})
    return {"w": float(width), "h": float(height), "things": things}


# ====================== 脸 ======================


def with_faces(labels: np.ndarray, thing: np.ndarray, plan: dict, draft: dict, lab: np.ndarray):
    """从草稿里借脸廓和五官：脸收成一整块，五官叠在上面，颜色和脸差不多的那几样东西认成皮肤。返回新的 (分块, 东西, 草稿)。"""
    height, width = labels.shape
    scale = np.array([width / draft["w"], height / draft["h"]])
    ovals = [item for item in draft["things"] if item["name"] == "脸" or item["name"].endswith("-脸")]
    features = [item for item in draft["things"] if item.get("kind") == "fixed"]
    if not ovals:
        return labels, thing, plan

    def mask(item: dict) -> np.ndarray:
        out = np.zeros((height, width), np.uint8)
        cv2.fillPoly(out, [np.round(np.asarray(p) * scale * 16).astype(np.int32) for p in item["polys"]], 1, cv2.LINE_8, 4)
        return out > 0

    hue, labels, things, owner = tint(lab), labels.copy(), list(plan["things"]), thing.tolist()
    flesh = []  # 每张脸的（色味, 颜色）
    for oval in ovals:
        inside = mask(oval)
        core = cv2.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if not any((mask(item) & inside).any() for item in features):  # 没画五官的（戴墨镜、太小）：只借肤色
            lit = lab[core][:, 0] > np.percentile(lab[core][:, 0], 35)
            flesh.append((np.median(hue[core][lit], axis=0), np.median(lab[core][lit], axis=0)))
            continue
        tone = np.median(hue[core], axis=0)
        size, share = np.bincount(labels.ravel()), np.bincount(labels[inside], minlength=int(labels.max()) + 1)
        own = [z for z in np.flatnonzero(share / np.maximum(size, 1) > 0.45)
               if np.hypot(*(np.median(hue[labels == z], axis=0) - tone)) < 0.2 or share[z] / size[z] > 0.85]
        keep = max(own if own else np.flatnonzero(share > 0), key=lambda z: share[z])
        for z in own:
            labels[(labels == z) & inside] = keep
        fresh = int(labels.max()) + 1
        labels[(labels == keep) & inside] = fresh
        owner.append(len(things))
        color = np.median(lab[core], axis=0)
        things.append({"name": "脸", "color": lab_to_hex(color), "fill": "flat", "kind": "smooth", "width": 0.0, "polys": [[[0, 0], [1, 0], [1, 1]]]})
        flesh.append((tone, color))
    count = int(labels.max()) + 1
    size = np.bincount(labels.ravel(), minlength=count)
    middle = [(np.median(hue[labels == z], axis=0), float(np.median(lab[labels == z][:, 0]))) if size[z] else None for z in range(count)]
    for q in range(len(plan["things"])):
        parts = [middle[z] for z in range(count) if owner[z] == q and size[z]]
        if parts and all(min(np.hypot(*(t - tone)) for tone, _ in flesh) < 0.11 and min(abs(light - color[0]) for _, color in flesh) < 0.24
                         for t, light in parts):
            things[q] = {**things[q], "name": f"皮肤 {q + 1}"}
    for item in features:
        spot = mask(item)
        if spot.sum() < 6:
            continue
        labels[spot] = int(labels.max()) + 1
        owner.append(len(things))
        things.append({**item, "polys": [(np.asarray(p) * scale).tolist() for p in item["polys"]]})
    left, labels = np.unique(labels, return_inverse=True)
    return labels.reshape(height, width), np.array(owner)[left], {**plan, "things": things}


# ====================== 画 ======================


def partition(scene: dict, source: dict, params: dict) -> dict:
    """代替 sketch.partition：东西和里面的块都现成，只做轮廓重画、取色、抹平柔光、收拢颜色（照抄原函数的后半）。"""
    pieces, thing = scene["_zones"]
    plan, lab = scene["sketch"], np.asarray(scene["lab"], np.float32)
    height, width = pieces.shape
    evidence = sketch._clearness(np.asarray(source["labels"]), lab)
    owner, pieces = thing[pieces].astype(np.int64), pieces.astype(np.int64)
    bold, flat, tones = float(params.get("sk_bold", 0.0)), float(params.get("sk_flat", 0.0)), int(params.get("sk_tones", 0))
    if silhouette.inked(lab):
        bold = 0.0
    clear = None
    if bold > 0:
        clear = np.clip(evidence / sketch._SEEN, 0, 1)
        count = len(plan["things"])
        room = silhouette.rooms(np.bincount(owner.ravel(), minlength=count), owner.shape, bold)
        room[[item["kind"] == "fixed" for item in plan["things"]]] = 0  # 五官不动
        fresh = sketch._swept(silhouette.redraw(owner, np.arange(count), room, clear))
        pieces, lab, evidence, clear = silhouette.carried(fresh != owner, fresh, pieces, lab, evidence, clear)
        owner = fresh
    pair, labels = np.unique(owner * (pieces.max() + 1) + pieces, return_inverse=True)
    labels = labels.reshape(height, width)
    whose = (pair // (pieces.max() + 1)).tolist()
    kin, fill = [(k, 0) for k in whose], []
    for i in range(len(pair)):  # 颜色取靠里面的，边上混了邻居
        mask = labels == i
        deep = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        solid = deep > min(2.5, 0.5 * float(deep.max()))
        fill.append(np.median(lab[solid if solid.sum() >= 12 else mask], axis=0).astype(np.float64))
    swatch, notes = [], {}
    if flat > 0:
        labels, fill, whose, kin = sketch._calmed(labels, fill, whose, kin, plan, lab, flat)
    if tones > 0:
        labels, fill, whose, kin, swatch, notes = sketch._gathered(labels, fill, whose, kin, plan, tones, scene.get("book"), lab if flat > 0 else None, flat)
    if bold > 0:
        labels = silhouette.inner(labels, np.array(whose), bold, clear, sketch._BIT * labels.size)
        left, labels = np.unique(labels, return_inverse=True)
        labels = labels.reshape(height, width)
        fill, whose, kin, swatch = ([item[i] for i in left.tolist()] if item else [] for item in (fill, whose, kin, swatch))
    count, colors = len(fill), np.array(fill)
    area = np.bincount(labels.ravel(), minlength=count).astype(float)
    saliency = np.bincount(labels.ravel(), np.asarray(source["saliency"], float)[np.asarray(source["labels"])].ravel(), count) / area
    hexes = [lab_to_hex(color) for color in colors]
    regions = [{"id": i, "kind": "material", "material": i, "shade_level": 0, "layer": "base", "parent": -1, "detail_level": 0,
                "area": float(area[i]), "lab": [round(float(v), 4) for v in colors[i]], "hex": hexes[i]} for i in range(count)]
    extraction = {**(source.get("extraction") or {}), "regions": regions,
                  "boundaries": sketch._boundaries(labels, np.array(whose), [sorted(set(kin)).index(item) for item in kin]),
                  "materials": len(set(whose)), "shade_parts": count - len(set(whose)), "details": 0}
    extraction.pop("cues", None)
    return {**source, "labels": labels.astype(np.int32), "fill": colors.astype(np.float32), "mean": colors.astype(np.float32), "area": area,
            "saliency": saliency.astype(np.float32), "chroma": np.hypot(colors[:, 1], colors[:, 2]).astype(np.float32), "hex": hexes,
            "palette": palette_shares(hexes, area), "region_count": count, "extraction": extraction, "thing": np.array(whose, np.int64),
            **(swatches.kept(swatch, notes) if tones > 0 else {})}


def picture(scene: dict, scratch: bool = False, face: bool = True) -> dict:
    """场景 → stage3.draw 的返回值。"""
    scene = {name: value for name, value in scene.items() if name not in ("focus", "focus_photo")}
    lab = np.asarray(scene["lab"], np.float32)
    labels, seen = blocks(scene) if scratch else refine(main_blocks(scene), scene)
    thing = far_to_near(labels, family(labels, seen), np.asarray(scene["saliency"], np.float32))
    plan = as_plan(labels, thing, lab)
    if face and scene.get("sketch"):
        labels, thing, plan = with_faces(labels, thing, plan, scene["sketch"], lab)
    scene.update(_zones=(labels, thing), sketch=plan, source_key="", paths_key="")
    own, sketch.partition = sketch.partition, partition
    try:
        return stage3.draw(scene, options(sketch=1, sk_zoom=0, sk_broad=0))
    finally:
        sketch.partition = own


if __name__ == "__main__":
    names = [item for item in sys.argv[1:] if not item.startswith("--")]
    made = picture(stage3.load_scene(names[0]), "--scratch" in sys.argv, "--no-face" not in sys.argv)
    Path(names[1]).write_text(made["svg_text"], encoding="utf-8")

"""特写（重点区域，F-3）：把框出的几处从原图裁出来放大，各自从头跑一遍阶段一、阶段二和提取，再挂到全图的场景上。

为什么要从阶段一重跑：线稿的粗细、去纹理的强度也按画面长边定。全图里一张小脸的线稿只剩一个圈加一道竖线，
从那里往后怎么调都找不回五官；放大之后同样的算法就有了。拼接、绘制在 stage3/focus.py。

用法：scene = add_focus(stage3.extract(...), rgb, [(x0, y0, x1, y1), …], stage3 参数)；之后照常 stage3.draw(scene)。
框是相对坐标（0–1）。没有可用的框时原样返回场景。不含任何学习模型：框由用户给，或来自 samples/manifest.json 的 focus 字段。"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict

import numpy as np
from PIL import Image

import auto_focus
import stage3
from pipeline import get_diagnosis, run_phase1
from stage2 import vectorize
from stage3 import faces as face_layer
from stage3 import focus as focus_layer
from stage3 import objectmap

# 窗口的色块数上限是全图的多少倍，按放大倍数定：放大不多的窗口（大半张脸、半个人）画的东西不少，与全图同一上限；
# 放大得多的窗口只有一张小脸，头发、格子布却分得出一丝一缕，照全图的上限留会碎，减到一半五官、手指都还在。（倍数, 比例），中间插值
_BUDGET = ((1.8, 1.0), (3.6, 0.5))
_BUDGET_MIN, _BUDGET_AUTO = 40, 0.4

# 局部场景的缓存：挪动、增减一个框时，别的窗口不必重新提取
_LOCK = threading.Lock()
_SCENES: OrderedDict[tuple, dict] = OrderedDict()
_LIMIT = 12
_STUDIES: OrderedDict[tuple, list] = OrderedDict()  # 量过的脸：一张合照几十张，不必每换一个绘制参数都重量
_STUDY_LIMIT = 4


def add_focus(scene: dict, rgb: np.ndarray, boxes, params: dict | None = None, *, stage2: dict | None = None,
              zoom_max: float | None = None, objects=None, faces: list[dict] | None = None, spots: list[dict] | None = None) -> dict:
    """rgb：原图（未去纹理，uint8 RGB，任意尺寸，与全图场景同一张）。params：阶段三参数（与全图提取时相同的那一套）。
    objects：可选的物体标签图（与 stage3.extract 的同一张）：每个窗口取自己的那一块，局部与全图用同样的墙。
    faces：可选的脸（find_faces.find 的结果）：在原图上量好五官存进 scene["faces"]，用户没有框到的脸各加一个窗口，排在 boxes 之后。
    spots：可选，自动放大要细画的脸和字（auto_focus.find 的结果）：隔得近的并成窗口，排在最后；落在用户的框里的不另加窗口，记在那个窗口上。
    返回带 scene["focus"] 的新场景。"""
    size = (scene["size"]["width"], scene["size"]["height"])
    extra = {} if zoom_max is None else {"zoom_max": zoom_max}
    scene = {key: value for key, value in scene.items() if key != "faces"}
    boxes = list(boxes or [])
    seen = _studied(rgb, faces, size) if faces else []
    if seen:
        scene["faces"] = seen
    faced = [*boxes, *face_layer.boxes(seen, boxes)]
    windows = focus_layer.plan(faced, size, **extra)
    for window in windows:
        if window["order"] >= len(boxes):
            window["face"] = True
    if spots:
        windows += [{**group, "order": len(faced) + k, "auto": True}
                    for k, group in enumerate(auto_focus.windows(spots, size, faced, focus_layer.MAX_WINDOWS - len(windows)))]
    items = []
    for window in windows:
        image, exact = enlarge(rgb, window["window"], window["zoom"], size)
        if image is None:
            continue
        auto = bool(window.get("auto"))  # 照草稿画不用照片里的笔画，省下找笔画的时间
        local = _scene(image, _window_params(params, window["zoom"], auto), stage2, None if objects is None else objectmap.crop(objects, exact),
                       **({"strokes": False} if auto else {}))
        if local is not None:
            mine = window.get("spots") or [spot for spot in spots or [] if auto_focus.inside(spot, window["box"])]
            items.append({**window, "window": exact, "scene": local, **auto_focus.place(mine, exact, auto)})
    if not items:
        return focus_layer.attach(scene, [], np.zeros((1, 1, 3), np.float32))
    work = (scene["work_size"]["width"], scene["work_size"]["height"])
    return focus_layer.attach(scene, items, stage3._source_lab(rgb, work))


def report(boxes, scene: dict, stats: dict) -> list[dict]:
    """给界面看的：每个给进来的框怎么样了（与 boxes 同序）。stats 是 draw 返回的 illustration_stats。status：
    used 用上了（另带放大倍数、色块数、平均比全图近原图多少）；no_gain 局部并不比全图更接近原图，没有画；
    skipped 框太大（放大不出东西）、太小、无效，或超过个数上限；off 重点区域被关掉（focus_level=0）。"""
    windows = {item["order"]: index for index, item in enumerate(scene.get("focus") or [])}
    shown = stats.get("focus")
    used = {item["index"]: item for item in shown or []}
    out = []
    for order in range(len(boxes or [])):
        index = windows.get(order)
        if index is None:
            out.append({"status": "skipped"})
            continue
        entry = {"status": "off" if shown is None else "no_gain", "zoom": round(float(scene["focus"][index]["zoom"]), 2)}
        if index in used:
            entry.update({"status": "used", "shapes": used[index]["shapes"], "gain": used[index]["gain"]})
        out.append(entry)
    return out


def report_faces(note: dict, scene: dict) -> dict:
    """给界面和命令行看的：自动画脸怎么样了。note 是 find_faces.for_params 的说明；用上时另带 drawn 画了五官的张数、
    enlarged 只放大的（全侧脸）、left 没管的（太小、失焦）、parts 五官一共几个形状。"""
    if note["status"] != "used":
        return note
    faces = scene.get("faces") or []
    drawn = sum(1 for face in faces if face["parts"])
    calm = sum(1 for face in faces if face["skin"] is not None and not face["parts"])
    return {**note, "drawn": drawn, "calmed": calm, "enlarged": len(faces) - drawn - calm, "left": note["found"] - len(faces),
            "parts": sum(len(face["parts"]) for face in faces)}


def describe_faces(report: dict) -> str:
    """上面的一句话版本；没开时为空。"""
    if report["status"] == "unavailable":
        return f"自动画脸用不了，按不画脸继续：{report['reason']}"
    if report["status"] != "used":
        return ""
    if not report["found"]:
        return "自动画脸：没有找到脸"
    told = [(report["drawn"], "张画了五官"), (report["calmed"], "张五官看不清、只理顺皮肤"), (report["enlarged"], "张侧脸只放大"),
            (report["left"], "张太小或失焦、没有动")]
    return f"自动画脸：找到 {report['found']} 张，" + "，".join(f"{count} {text}" for count, text in told if count)


def _studied(rgb: np.ndarray, faces: list[dict], size: tuple[int, int]) -> list[dict]:
    key = (size, rgb.shape, hashlib.sha1(np.ascontiguousarray(rgb).tobytes()).hexdigest(),
           hashlib.sha1(b"".join(np.asarray(face["points"]).tobytes() for face in faces)).hexdigest())
    with _LOCK:
        found = _STUDIES.get(key)
        if found is not None:
            _STUDIES.move_to_end(key)
            return found
    found = face_layer.study(rgb, faces, size)
    with _LOCK:
        _STUDIES[key] = found
        while len(_STUDIES) > _STUDY_LIMIT:
            _STUDIES.popitem(last=False)
    return found


def _window_params(params: dict | None, zoom: float, auto: bool = False) -> dict:
    """窗口用的阶段三参数：与全图同一套，只按放大倍数收紧色块数上限（只减不增）。auto：自动放大的只装一张脸、几个字，更紧。"""
    user = stage3.parse_params(params)
    share = _BUDGET_AUTO if auto else float(np.interp(zoom, *zip(*_BUDGET)))
    for name in ("ts_max_regions", "rd_regions") if user["photo_detail"] else ("ts_max_regions",):
        user[name] = min(user[name], max(_BUDGET_MIN, int(round(share * user[name]))))
    return user


def enlarge(rgb: np.ndarray, window, zoom: float, size: tuple[int, int]):
    """裁出窗口并放大到全图显示尺寸的 zoom 倍。返回 (图, 对齐到原图像素的窗口)；窗口在原图里不到 8 像素时返回 (None, window)。"""
    height, width = rgb.shape[:2]
    x0, y0 = int(np.floor(window[0] * width)), int(np.floor(window[1] * height))
    x1, y1 = int(np.ceil(window[2] * width)), int(np.ceil(window[3] * height))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, window
    scale = zoom * size[0] / width
    target = (max(16, int(round((x1 - x0) * scale))), max(16, int(round((y1 - y0) * scale))))
    crop = np.asarray(rgb)[y0:y1, x0:x1, :3]
    if crop.dtype != np.uint8:
        crop = np.clip(np.round(crop * 255.0), 0, 255).astype(np.uint8)
    image = np.asarray(Image.fromarray(np.ascontiguousarray(crop)).resize(target, Image.LANCZOS))
    return image, (x0 / width, y0 / height, x1 / width, y1 / height)


def _scene(image: np.ndarray, params: dict, stage2: dict | None, objects: dict | None = None, strokes: bool = True) -> dict | None:
    """一张放大图的完整提取。阶段一的参数按这一块自己的诊断来定（亮度、纹理、噪点都和全图不同）。strokes：要不要阶段二的笔画。
    各阶段的缓存都按标识认图，标识取自图像内容：不同的窗口不会拿到彼此的结果，同一个窗口重跑能复用。"""
    token = "closeup:" + hashlib.sha1(repr(image.shape).encode() + image.tobytes()).hexdigest()[:20]
    paths_key = hashlib.sha1(json.dumps(stage2 or {}, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12] if strokes else "none"
    # 只看提取层的参数（和预设）：换绘制参数不必重新提取，绘制时会把当前的整套绘制参数传进来
    chosen = {name: params[name] for name in sorted(stage3.EXTRACT_KEYS)}
    key = (token, paths_key, params["preset"] == "faithful", json.dumps(chosen, sort_keys=True, default=str),
           "" if objects is None else objectmap.digest(objects))
    with _LOCK:
        found = _SCENES.get(key)
        if found is not None:
            _SCENES.move_to_end(key)
            return found
    diagnosis = get_diagnosis(image, token)
    result = run_phase1(image, diagnosis["recommended_params"], token=token, diagnosis=diagnosis)
    if result.ink is None or result.oklab is None:
        return None
    size = (int(result.stats["width"]), int(result.stats["height"]))
    paths = vectorize(result.ink, result.oklab, stage2 or None, source_key=token, display_size=size)["vector_data"]["paths"] if strokes else []
    scene = stage3.extract(
        result.oklab,
        paths,
        params,
        display_size=size,
        source_key=token,
        paths_key=paths_key,
        w_tex=diagnosis.get("w_tex_256"),
        energy_norm=result.energy_norm,
        source_rgb=image,
        objects=objects,
    )
    with _LOCK:
        _SCENES[key] = scene
        while len(_SCENES) > _LIMIT:
            _SCENES.popitem(last=False)
    return scene


def parse_box(text: str) -> tuple[float, float, float, float]:
    """命令行里的框："x0,y0,x1,y1"，相对坐标 0–1。"""
    parts = [float(value) for value in str(text).split(",")]
    if len(parts) != 4 or not (0 <= parts[0] < parts[2] <= 1 and 0 <= parts[1] < parts[3] <= 1):
        raise ValueError(f"框要写成 x0,y0,x1,y1（0–1 的相对坐标，左上在前）：{text!r}")
    return tuple(parts)

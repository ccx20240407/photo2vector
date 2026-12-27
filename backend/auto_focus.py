"""自动放大（可选，研究分支，跟着「先认东西再画」一起开）：自己找到画面里的脸和字，把那几处放大了细画，不用手工画框。

分区的精细程度按画面长边定，小脸、小字永远低于它的分辨力；裁出来放大再跑同一套算法就有了（重点区域，F-3，backend/closeup.py）。
这里只回答「放大哪几处」：
- 脸：backend/find_faces.py（3 MB）。只要不太小、不失焦的；
- 字：backend/find_text.py（15 MB）。只要真读得出来、至少两个字的。
两样模型缺一样就只找另一样。隔得近的并进一个窗口，最多 focus.MAX_WINDOWS 个，从大的排起；本来就很大的（特写的脸）不用放大。

放大之后只换脸和字本身和旁边一小圈（stage3/focus.py 的 held），头发、衣服、桌子仍用全图画好的大块；窗口用全图草稿裁下来的
那一块（stage3/sketch.py 的 closer），五官照量好的关键点画几个简单的形状。
只在照草稿画时用：没有草稿时放大了只是切得更细，头发、脸会碎成迷彩（试过）。"""

from __future__ import annotations

import hashlib
import threading
import time

import numpy as np

_SCORE, _LETTERS = 0.60, 2  # 读的把握；至少几个字母、数字或汉字（棕榈树会被读成「米」）
_TALL = 0.006  # 字高不到画面长边这么多的不管：放大四倍也画不清
_GROW_FACE, _GROW_TEXT = 0.12, 0.35  # 框在脸廓、字外面放宽多少（脸宽、字高的倍数）
# 放大到脸有这么多像素宽、字有这么多像素高就够，不必放到手工框那么大：提取、绘制的时间都随像素数涨。倍数的范围
_PIXELS, _ZOOM = {"face": 340.0, "text": 56.0}, (1.25, 4.0)
_PAD = 0.12  # 窗口比框每边外扩这么多：只换脸和字本身，不用带多少旁边的东西
_WHOLE = 0.62  # 窗口长边占到画面长边这么多的不放大：全图的精细程度已经够了
_MERGE = 1.15  # 并成一个窗口之后，像素总数不超过分开时的这么多倍才并

_LOCK = threading.Lock()
_DONE: dict[str, tuple[list, dict]] = {}


def status() -> dict:
    """{"ready": 能不能用, "reason": 缺什么}。脸和字的模型有一样就能用。"""
    import find_faces
    import find_text

    states = [("脸", find_faces.status()), ("字", find_text.status())]
    missing = "；".join(f"找{name}：{state['reason']}" for name, state in states if not state["ready"])
    return {"ready": any(state["ready"] for _name, state in states), "reason": missing}


def find(rgb: np.ndarray, size: tuple[int, int]) -> tuple[list[dict], dict]:
    """照片（uint8 RGB）→ (要细画的几处, 说明 {"faces", "texts", "ms", "missing"})。size：全图的显示尺寸。每一处（坐标都相对画面）：
    {"kind": "face", "box", "oval", "features"} 或 {"kind": "text", "box", "quad", "text"}，另有 wide（脸宽、字高，显示像素），从大到小。"""
    import find_faces
    import find_text
    import local_sketch
    from stage3 import faces as layer

    rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3])
    key = hashlib.sha1(repr((rgb.shape, size)).encode() + rgb.tobytes()).hexdigest()
    with _LOCK:
        if key in _DONE:
            return _DONE[key]
    started = time.perf_counter()
    out, missing = [], []
    try:
        for face in layer.study(rgb, find_faces.find(rgb), size):
            oval = np.asarray(face["oval"], np.float64)
            out.append({"kind": "face", "oval": oval, "sure": face["sure"], "features": local_sketch.features(face), "box": _around(oval, size, _GROW_FACE),
                        "wide": float(np.ptp(oval * size, axis=0).min())})
    except find_faces.Unavailable as error:
        missing.append(f"找脸：{error}")
    try:
        for item in find_text.find(rgb):
            tall = float(min(np.hypot(*((item["quad"][k] - item["quad"][0]) * size)) for k in (1, 3)))
            if item["score"] >= _SCORE and sum(letter.isalnum() for letter in item["text"]) >= _LETTERS and tall >= _TALL * max(size):
                quad = np.asarray(item["quad"], np.float64)
                out.append({"kind": "text", "quad": quad, "text": item["text"], "box": _around(quad, size, _GROW_TEXT), "wide": tall})
    except find_text.Unavailable as error:
        missing.append(f"找字：{error}")
    out.sort(key=lambda spot: -(spot["box"][2] - spot["box"][0]) * (spot["box"][3] - spot["box"][1]))
    note = {"faces": sum(spot["kind"] == "face" for spot in out), "texts": [spot["text"] for spot in out if spot["kind"] == "text"],
            "ms": round((time.perf_counter() - started) * 1000.0), "missing": "；".join(missing)}
    with _LOCK:
        _DONE[key] = (out, note)
        while len(_DONE) > 4:
            _DONE.pop(next(iter(_DONE)))
    return out, note


def _around(points: np.ndarray, size: tuple[int, int], grow: float) -> tuple[float, float, float, float]:
    low, high = points.min(axis=0), points.max(axis=0)
    more = grow * float(((high - low) * size).min()) / np.array(size, np.float64)
    return tuple(float(v) for v in np.clip(np.concatenate([low - more, high + more]), 0.0, 1.0))


def windows(spots: list[dict], size: tuple[int, int], given=(), most: int | None = None) -> list[dict]:
    """要细画的几处 → 窗口 [{"box", "window", "zoom", "spots"}]。given：用户自己画的框，中心已经在里面的不再加；most：最多几个。"""
    from stage3 import focus

    def zoomed(box, zoom: float) -> dict | None:
        more = _PAD * (np.array(box[2:]) - box[:2])
        window = tuple(float(v) for v in np.clip(np.concatenate([box[:2] - more, box[2:] + more]), 0.0, 1.0))
        wide, tall = (window[2] - window[0]) * size[0], (window[3] - window[1]) * size[1]
        return None if max(wide, tall) > _WHOLE * max(size) else {"box": tuple(box), "window": window, "zoom": zoom, "pixels": wide * tall * zoom * zoom}

    groups: list[dict] = []
    for spot in spots:
        if any(inside(spot, box) for box in given or []):
            continue
        window = zoomed(spot["box"], float(np.clip(_PIXELS[spot["kind"]] / spot["wide"], *_ZOOM)))
        if window is not None:
            groups.append({**window, "spots": [spot]})
    while True:  # 隔得近的并进一个窗口：并完放大倍数差不了多少才并
        best = None
        for i, a in enumerate(groups):
            for j, b in enumerate(groups[:i]):
                box = tuple(float(f(p, q)) for f, p, q in zip((min, min, max, max), a["box"], b["box"]))
                both = zoomed(box, max(a["zoom"], b["zoom"]))
                more = np.inf if both is None else both["pixels"] / (a["pixels"] + b["pixels"])
                if more <= _MERGE and (best is None or more < best[3]):
                    best = (both, j, i, more)
        if best is None:
            return groups[: focus.MAX_WINDOWS if most is None else max(most, 0)]
        both, j, i, _more = best
        groups[j] = {**both, "spots": groups[j]["spots"] + groups[i]["spots"]}
        groups.pop(i)


def inside(spot: dict, box) -> bool:
    """这一处的中心在不在框里。"""
    x, y = 0.5 * (np.array(spot["box"][:2]) + spot["box"][2:])
    return min(box[0], box[2]) <= x <= max(box[0], box[2]) and min(box[1], box[3]) <= y <= max(box[1], box[3])


def place(spots: list[dict], window, only: bool = True) -> dict:
    """窗口里要细画的几处换成窗口的坐标，挂到窗口上（stage3/focus.py 的 attach、stage3/sketch.py 的 closer 用）。
    only：窗口只许换脸和字本身；用户自己框的整个都可以换。"""
    low, size = np.array(window[:2]), np.array(window[2:]) - window[:2]
    local = lambda points: ((np.asarray(points, np.float64) - low) / size).round(5).tolist()  # noqa: E731
    faces = [{"oval": local(spot["oval"]), "features": [{**part, "polys": [local(points) for points in part["polys"]]} for part in spot["features"]]}
             for spot in spots if spot["kind"] == "face"]
    texts = [local(spot["quad"]) for spot in spots if spot["kind"] == "text"]
    return {"faces": faces, "texts": texts, "hold": [face["oval"] for face in faces] + texts if only else []}


def for_params(rgb: np.ndarray, params: dict | None, size: tuple[int, int], plan: dict | None = None) -> tuple[list[dict] | None, dict]:
    """按阶段三参数决定要不要自动放大。返回 (要细画的几处或 None, 说明)；说明的 status：off 没开（sketch=0 或 sk_zoom=0）；
    used 找过了（faces 几张脸、texts 哪些字，missing 缺了哪样模型）；unavailable 开了但两样模型都没有。
    plan：写好的草稿，给了就把动物的脸去掉（见 local_sketch.on_beast）。"""
    from stage3 import parse_params

    user = parse_params(params)
    if not (int(user["sketch"]) and int(user["sk_zoom"])):
        return None, {"status": "off"}
    state = status()
    if not state["ready"]:
        return None, {"status": "unavailable", "reason": state["reason"]}
    spots, note = find(rgb, size)
    if plan is not None:
        import local_sketch

        spots = [spot for spot in spots if not (spot["kind"] == "face" and local_sketch.on_beast(plan, spot))]
        note = {**note, "faces": sum(spot["kind"] == "face" for spot in spots)}
    return spots, {"status": "used", **note}


def report(note: dict, scene: dict) -> dict:
    """用上时另带 windows：放大了几处。"""
    return note if note["status"] != "used" else {**note, "windows": sum(1 for item in scene.get("focus") or [] if item.get("auto"))}


def describe(note: dict) -> str:
    """说明的一句话版本；没开时为空。"""
    if note["status"] == "unavailable":
        return f"自动放大用不了，按不放大画：{note['reason']}"
    if note["status"] != "used":
        return ""
    words = "、".join(note["texts"][:6]) + ("……" if len(note["texts"]) > 6 else "")
    told = [text for text in (f"{note['faces']} 张脸" if note["faces"] else "", f"{len(note['texts'])} 处字（{words}）" if words else "") if text]
    text = "自动放大：找到 " + "，".join(told) if told else "自动放大：没有找到脸和字"
    return text + (f"；放大了 {note['windows']} 处" if note.get("windows") else "") + (f"（{note['missing']}）" if note["missing"] else "")

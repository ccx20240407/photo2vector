"""本地写草稿（可选，研究分支，默认关闭）：不请云端模型，用两个很小的模型圈出画面里的东西，整理成一份草稿，交给 stage3/sketch.py 画。

草稿本来是请看得懂图的大模型写的，写得好，但它跑在云端。能写字的模型放到普通电脑的 CPU 上，一份草稿要等好几分钟；
换成不写字、只圈东西的小模型，两个加起来不到 70 MB，每张零点几秒：
- YOLOE（无提示词版）：圈出东西，带一个名字。名字时有离谱的（黑头盔叫成保龄球），画的时候用不着，只当图层名；
- MediaPipe 的人像分割：把人分成头发、脸、皮肤、衣服、配饰。
另外可以带上找脸的结果（backend/find_faces.py，3 MB）：脸够大时，眉、眼、嘴各画一两个简单的形状，鼻子、眼皮这些不画。

这里做的是把它们圈的东西整理成草稿（compose），全部是传统的图像处理：
1. 去重：几乎一样的只留把握大的；和已收下的互相咬一半的不要；被模型的方框切出直边的降级。
2. 叠放：大的在下、小的在上，每个像素归最小的那一样；人再按头发、脸、皮肤、配饰分开，剩下的是衣服。
3. 没人要的：窄条归旁边；大块自成一样，叫背景。背景被圈成几块、颜色又差不多的，并回去。
4. 概括：边缘抹平，取少数几个点；颜色取受光面的固有色。里面怎么画写成 auto——边缘清楚的块留着，所以没圈到的东西也不会丢。"""

from __future__ import annotations

import hashlib
import math
import threading
import time

import cv2
import numpy as np
from scipy import ndimage

from color_space import srgb_to_oklab
from stage3.words import is_animal

SIDE = 640  # 整理时的长边；草稿的坐标也按它写

_LEAST = 0.0006  # 不到画面这么多的不要
_SMOOTH = 0.004  # 圈出来的边缘先抹平（长边的倍数）
_SAME, _BITE = 0.72, (0.25, 0.80)  # 交并比过了前者算同一样；小的一方有这么多落在别人里面（不是套着，也不是分开）算互相咬
_CUT = 2.2  # 轮廓被模型的方框切断的比例，乘它就是扣掉的把握
_SCORE = 0.10  # 扣完之后把握至少这么多
_STRIP = 0.012  # 没人要的地方，半宽不到这么多（长边的倍数）的归旁边
# 画布边上没人要的一条，不到第一个那么宽（长边的倍数）的归里面那样东西；不到第二个、颜色又对得上（差不到 _BLEND）、占这条边第三个以上的，是圈的时候切掉的，也归它
_SLIT, _SLICED, _SLICED_WIDE = 0.022, 0.08, 0.25
_LOOSE = 0.006  # 没人要的一块至少占画面这么多，才自成一样
_BLEND = 0.055  # 都挨着画布边、颜色差不到这么多的两块背景并成一块
_PART = 0.0008  # 人身上的一处至少占画面这么多
_SURE = 0.35  # 人像分割的把握不到这么多的，算衣服
_POINTS = 0.0035  # 取点时允许偏离多少（长边的倍数）
_AUTO = 0.004  # 占画面这么多以上的，里面照 auto 画；更小的一个颜色

_FACE, _FACE_NEAR = 0.07, 0.035  # 脸廓高过画面这么多才画五官；放大过的地方画得下更小的
_CLOSE = 0.30  # 高过这么多算特写：眼白、眼珠分开画；更小的一只眼睛就是一个深色的形状

PARTS = {1: "头发", 2: "皮肤", 3: "脸", 5: "配饰"}  # 人像分割的类别；4 是衣服，0 是背景
_GADGETS = {"record player", "cd player", "mp3 player", "aircraft model", "automobile model", "scale model"}
# 最后一个词是这些的当成人，再细分
PEOPLE = frozenset((
    "person man woman boy girl child kid baby toddler teenager adult lady gentleman daughter son nanny people human individual actor actress singer "
    "musician pianist guitarist dancer entertainer celebrity artist athlete player student teacher doctor nurse police soldier knight samurai warrior "
    "airman astronaut pilot sailor welder worker farmer biker cyclist swimmer surfer runner boxer photographer cameraman spectator audience model "
    "mascot joker clown superhero figurine doll santa claus bride groom couple king queen princess prince "
    "angel animator astronomer author baker barber bartender bassist batman beekeeper bodybuilder bridesmaid builder businessman businesswoman butcher "
    "carpenter chef chemist client climber commentator commuter competitor composer conductor craftsman cricketer cowboy customer dentist designer diver "
    "driver drummer duchess educator electrician engineer equestrian explorer father mother grandfather grandmother grandparent parent brother sister "
    "fireman firefighter fisherman florist gardener gladiator goalkeeper golfer guard gymnast hacker hero hiker historian journalist judge lawyer leader "
    "lifeguard magician maid manager mannequin matador mermaid miner minister monk motorcyclist mountaineer neighbor nun officer painter paratrooper "
    "participant passenger patient pedestrian performer philosopher physicist plumber politician preacher president priest professor protester racer rapper "
    "rescuer researcher rider rower saxophonist scientist sculptor shirtless shopper skateboarder skater skier snowboarder socialite supermodel supporter "
    "tailor technician tourist trainer ultraman vendor violinist violist volunteer waiter waitress witch wrestler writer zombie").split())


# 找脸的模型有时把小狗也当成人脸，画上人的眼睛和嘴：底下圈出来的是动物、又没有这么大把握是人脸的（见 find_faces.find 的 sure；
# 人脸多在 8 以上，被认成狗的老人脸是 12，小狗是 7），不当人脸
_DOUBT = 10.0


_LOCK = threading.Lock()
_DONE: dict[str, tuple[dict, dict]] = {}  # 同一张图的草稿留几份：换参数重画时不重写


def status() -> dict:
    """{"ready": 能不能用, "reason": 不能用时缺什么}。"""
    import find_things

    return find_things.status()


def write(rgb: np.ndarray) -> tuple[dict, dict]:
    """照片（uint8 RGB）→ (草稿, 说明 {"things", "found", "faces", "ms"})。缺模型时抛 find_things.Unavailable；
    找脸的模型是另外一份，缺了就不画五官，说明里 faces 为 None。"""
    import find_faces
    import find_things
    from stage3 import faces as layer

    rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3])
    key = hashlib.sha1(repr(rgb.shape).encode() + rgb.tobytes()).hexdigest()
    with _LOCK:
        if key in _DONE:
            return _DONE[key]
    started = time.perf_counter()
    found = find_things.find(rgb)
    try:
        faces = layer.study(rgb, find_faces.find(rgb), (rgb.shape[1], rgb.shape[0]))
    except find_faces.Unavailable:
        faces = None
    plan = compose(rgb, found, lambda item: find_things.split(rgb, item["found"]), faces)
    note = {"things": len(plan["things"]), "found": len(found), "faces": None if faces is None else len(faces),
            "ms": round((time.perf_counter() - started) * 1000.0)}
    with _LOCK:
        _DONE[key] = (plan, note)
        while len(_DONE) > 4:
            _DONE.pop(next(iter(_DONE)))
    return plan, note


def for_params(rgb: np.ndarray, params: dict | None, given=None) -> tuple[dict | None, dict]:
    """按阶段三参数决定要不要草稿。given：现成的草稿（贴进来的、文件里的），有就用它，不跑模型。返回 (检查过的草稿或 None, 说明)；
    说明的 status：off 没开（sketch=0）；used 用上了（source 是 given 或 local，things 几样东西，本地写的另带耗时）；
    unavailable 开了但用不了（reason 说明原因），照常画。"""
    import find_things
    from stage3 import parse_params, sketch

    if not int(parse_params(params)["sketch"]):
        return None, {"status": "off"}
    try:
        if given:
            plan = sketch.check(given)
            return plan, {"status": "used", "source": "given", "things": len(plan["things"])}
        plan, note = write(rgb)
        return sketch.check(plan), {"status": "used", "source": "local", **note}
    except (find_things.Unavailable, ValueError) as error:
        return None, {"status": "unavailable", "reason": str(error)}


def describe(note: dict) -> str:
    """说明的一句话版本；没开时为空。"""
    if note["status"] == "unavailable":
        return f"照草稿画用不了，照常画：{note['reason']}"
    if note["status"] != "used":
        return ""
    if note["source"] == "given":
        return f"照草稿画：{note['things']} 样东西"
    faces = "没装找脸的模型，不画五官" if note["faces"] is None else f"{note['faces']} 张脸"
    return f"照草稿画：本地写的草稿，{note['things']} 样东西，{faces}，{note['ms'] / 1000.0:.1f} 秒"


def is_person(name: str) -> bool:
    """看最后一个词：jazz artist 是人，cowboy boot、police car 不是。"""
    words = name.lower().replace("-", " ").split()
    return bool(words) and words[-1] in PEOPLE and " ".join(words) not in _GADGETS


def on_beast(plan: dict, face: dict) -> bool:
    """这张脸其实是动物的：没有把握，脸廓里占得最多的又是动物。plan：草稿；face：带 oval（相对坐标）和 sure。"""
    if float(face.get("sure", math.inf)) >= _DOUBT:
        return False
    scale = 256.0 / max(plan["w"], plan["h"])
    size = np.array([plan["w"], plan["h"]]) * scale
    owner = np.zeros((math.ceil(size[1]), math.ceil(size[0])), np.int32)
    for k, thing in enumerate(plan["things"]):
        cv2.fillPoly(owner, [np.round(np.asarray(points, np.float64) * scale).astype(np.int32) for points in thing["polys"]], k)
    inside = np.zeros(owner.shape, np.uint8)
    cv2.fillPoly(inside, [np.round(np.asarray(face["oval"], np.float64) * size).astype(np.int32)], 1)
    return bool(inside.any()) and is_animal(plan["things"][int(np.bincount(owner[inside > 0]).argmax())]["name"])


def _smooth(mask: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(sigma, 0.6), borderType=cv2.BORDER_REPLICATE) > 0.5


def select(found: list[dict], shape: tuple[int, int]) -> list[dict]:
    """去重、挑选。found：[{"name", "score", "mask", "cut"}]，掩码和 shape 同样大。返回留下的，从大到小。"""
    items = []
    for item in found:
        mask = _smooth(item["mask"], _SMOOTH * max(shape))
        area = int(mask.sum())
        if area < _LEAST * mask.size:
            continue
        score = float(item["score"]) * (1.0 - min(1.0, _CUT * float(item.get("cut", 0.0))))
        if score >= _SCORE:
            items.append({**item, "mask": mask, "area": area, "score": score})
    kept: list[dict] = []
    for item in sorted(items, key=lambda item: -item["score"]):
        for other in kept:
            both = int((item["mask"] & other["mask"]).sum())
            if both > _SAME * (item["area"] + other["area"] - both) or _BITE[0] < both / min(item["area"], other["area"]) < _BITE[1]:
                break
        else:
            kept.append(item)
    return sorted(kept, key=lambda item: -item["area"])


def _loose(owner: np.ndarray, names: list[str]) -> None:
    """没人要的地方（0）：窄的、小的归最近的东西；大块各自成一样。直接改 owner 和 names。"""
    free = owner == 0
    if not free.any() or free.all():
        return
    pieces, count = ndimage.label(free)
    deep = cv2.distanceTransform(np.pad(free, 1, mode="edge").astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    size, wide = np.bincount(pieces.ravel(), minlength=count + 1), ndimage.maximum(deep, pieces, np.arange(count + 1))
    small = (size < _LOOSE * owner.size) | (wide < _STRIP * max(owner.shape))
    small[0] = False
    if small.any():
        at = ndimage.distance_transform_edt(free, return_distances=False, return_indices=True)
        owner[small[pieces]] = owner[tuple(at)][small[pieces]]


def _to_edge(owner: np.ndarray, lab: np.ndarray, people: set[int]) -> None:
    """圈东西的模型在画布边上总差一点，四角还是圆的，剩下的缝会画成一圈边框：从四条边往里看，没走多远就碰到东西的，补给它。
    有时差得多（沙发的上沿整条切掉），颜色对得上的也补；人不这样补，深色头发后面常是深色的墙。直接改 owner。"""
    near, far = max(1, round(_SLIT * max(owner.shape))), max(2, round(_SLICED * max(owner.shape)))
    views = [(side[: 2 * far], seen[: 2 * far]) for turned, look in ((owner, lab), (owner.T, lab.transpose(1, 0, 2)))
             for side, seen in ((turned, look), (turned[::-1], look[::-1]))]  # 四条边，每条都转成在最上面
    for _ in range(2):  # 圆角要两遍：第一遍从两头补窄了，第二遍才够得着角
        for rows, seen in views:
            deep = np.arange(len(rows))[:, None]
            first = (rows[: far + 1] != 0).argmax(axis=0)  # 0：边上就是东西，或者走到头也没碰到
            behind = rows[first, np.arange(rows.shape[1])]
            for k in np.unique(behind[first > 0]).tolist():
                here = (first > 0) & (behind == k)
                wide = here & (first > near)
                if wide.any():
                    strip, own = seen[(deep < first[None]) & wide[None]], seen[(rows == k) & wide[None]]
                    apart = np.linalg.norm((np.median(strip, axis=0) - np.median(own, axis=0)) * [1.0, 1.5, 1.5])
                    if k in people or here.mean() < _SLICED_WIDE or apart > _BLEND:
                        here &= first <= near
                rows[(deep < first[None]) & here[None]] = k


def _blend(owner: np.ndarray, lab: np.ndarray, people: set[int]) -> None:
    """都挨着画布边、又不是人的两块，相邻且颜色差不多：是同一片背景（一面墙被圈成几块），并进大的那块。直接改 owner。"""
    while True:
        ids, area = np.unique(owner, return_counts=True)
        size = dict(zip(ids.tolist(), area.tolist()))
        rim = set(np.unique(np.concatenate([owner[0], owner[-1], owner[:, 0], owner[:, -1]])).tolist()) - people
        mean = {k: np.median(lab[owner == k], axis=0) for k in rim}
        best = None
        for at, to in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
            edge = owner[at] != owner[to]
            for a, b in np.unique(np.stack([owner[at][edge], owner[to][edge]], axis=1), axis=0).tolist():
                if a in rim and b in rim:
                    gap = float(np.linalg.norm((mean[a] - mean[b]) * [1.0, 1.5, 1.5]))
                    if gap < _BLEND and (best is None or gap < best[0]):
                        best = (gap, a, b)
        if best is None:
            return
        _gap, a, b = best
        keep, gone = (a, b) if size[a] >= size[b] else (b, a)
        owner[owner == gone] = keep


def _outline(contour: np.ndarray, long_side: float) -> list | None:
    """像素轮廓 → 少数几个点：先抹平，再按允许的偏离取点。"""
    points = contour[:, 0].astype(np.float64)
    if len(points) < 8:
        return None
    soft = ndimage.gaussian_filter1d(points, _SMOOTH * long_side, axis=0, mode="wrap")
    few = cv2.approxPolyDP(soft.astype(np.float32)[:, None], _POINTS * long_side, True)[:, 0]
    return few if len(few) >= 3 else None


def _paint(lab: np.ndarray) -> np.ndarray:
    """一片像素的固有色：占得最多的那种；亮的一种占得也不少时用亮的（卷发里暗的缝不算）。"""
    from stage3.redraw import _main_color

    if len(lab) > 20000:
        lab = lab[:: len(lab) // 20000 + 1]
    _cells, index, count = np.unique(np.floor(lab / 0.04).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    middle = np.stack([np.bincount(index.ravel(), lab[:, k]) for k in range(3)], axis=1) / count[:, None]
    return _main_color(middle, count.astype(np.float64), True)


def compose(rgb: np.ndarray, found: list[dict], split=None, faces: list[dict] | None = None) -> dict:
    """圈出来的东西 → 草稿。rgb：原图；found：[{"name", "score", "mask", "cut"}]（见 find_things.find），掩码和原图同一构图，尺寸不限；
    split(item)：可选，把一个人分成几处，返回 (类别图 [高, 宽, 6 类的把握], (x0, y0, x1, y1) 它盖住原图的哪一块，相对坐标)；
    faces：可选，stage3.faces.study 量好的脸。"""
    from stage3.edge_routing import lab_to_hex

    scale = min(1.0, SIDE / max(rgb.shape[:2]))
    width, height = max(1, round(rgb.shape[1] * scale)), max(1, round(rgb.shape[0] * scale))
    small = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    lab = srgb_to_oklab(cv2.bilateralFilter(small, 7, 14, 4).astype(np.float32) / 255.0)
    fitted = [{**item, "found": item, "mask": cv2.resize(np.asarray(item["mask"]).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0}
              for item in found]
    owner = np.zeros((height, width), np.int32)
    names, people = ["背景"], set()
    for item in select(fitted, (height, width)):
        owner[item["mask"]] = len(names)
        item["id"] = len(names)
        names.append(item["name"])
        if split is not None and is_person(item["name"]):
            people.add(item["id"])
            item["parts"] = split(item)
            _dress(owner, names, people, item)
    _to_edge(owner, lab, people)
    _loose(owner, names)
    _blend(owner, lab, people)
    calm, drawn = _faces(owner, names, people, faces or [])
    things = []
    for k in range(len(names)):
        mask = owner == k
        area = int(mask.sum())
        if k > 0 and area < _LEAST * mask.size:
            continue
        polys = [[[0, 0], [width, 0], [width, height], [0, height]]] if k == 0 else _polygons(mask, area)
        if not polys:
            continue
        inner = ndimage.binary_erosion(mask, iterations=max(1, round(0.004 * max(height, width))), border_value=1)
        seen = lab[inner if inner.sum() > 30 else mask] if area else lab.reshape(-1, 3)
        fill = "shade" if k in calm else "auto" if area >= _AUTO * mask.size or k == 0 else "flat"
        things.append({"name": names[k], "color": lab_to_hex(_paint(seen)), "fill": fill, "kind": "straight" if k == 0 else "smooth", "polys": polys})
    return {"w": width, "h": height, "things": things + drawn}


def features(face: dict, least: float = _FACE_NEAR, name: str = PARTS[3]) -> list[dict]:
    """一张量好的脸（stage3.faces.study 的一项）→ 五官那几样，草稿里一样东西的写法，坐标相对画面（0–1）。
    脸廓高不到画面的 least、眼睛看不清（墨镜）时为空。"""
    from stage3 import faces as layer
    from stage3.edge_routing import lab_to_hex

    tall = float(np.ptp(np.asarray(face["oval"])[:, 1]))
    chosen = _simple(face["parts"], tall >= _CLOSE) if tall >= least else []
    if not any(word == "眼睛" for word, _color, _curves in chosen):
        return []
    return [{"name": f"{name}-{word}", "color": lab_to_hex(np.array(color, np.float32)), "fill": "flat", "kind": "fixed", "width": 0.0,
             "polys": [layer._dense(curve, 6).tolist() for curve in curves]} for word, color, curves in chosen]


def _faces(owner: np.ndarray, names: list[str], people: set[int], faces: list[dict]) -> tuple[set[int], list[dict]]:
    """找到的脸：没有圈出脸的地方补上脸廓；返回 (五官要重画、里面不留照片碎块的脸, 五官那几样)。"""
    size = np.array([owner.shape[1], owner.shape[0]], np.float64)
    calm, drawn = set(), []
    for face in faces:
        oval = np.asarray(face["oval"]) * size
        if np.ptp(oval[:, 1]) < _FACE * owner.shape[0]:
            continue
        inside = np.zeros(owner.shape, np.uint8)
        cv2.fillPoly(inside, [np.round(oval).astype(np.int32)], 1)
        inside = inside > 0
        ids, count = np.unique(owner[inside], return_counts=True)
        known = [(n, k) for k, n in zip(ids.tolist(), count.tolist()) if names[k].endswith(PARTS[3])]
        if known and max(known)[0] >= 0.35 * inside.sum():
            place = max(known)[1]
        elif is_animal(names[ids[count.argmax()]]) and float(face.get("sure", math.inf)) < _DOUBT:
            continue
        else:  # 没有圈出脸：脸廓里占得最多的那样东西上面补一张
            place = len(names)
            owner[inside & (owner == ids[count.argmax()])] = place
            names.append(PARTS[3])
        people.add(place)
        parts = features(face, _FACE, names[place])
        if parts:  # 戴墨镜、看不清的：脸里面照照片留
            calm.add(place)
        drawn += [{**part, "polys": [np.round(np.asarray(points) * size, 2).tolist() for points in part["polys"]]} for part in parts]
    return calm, drawn


def _simple(parts: list[dict], close: bool) -> list[tuple[str, list, list]]:
    """量好的五官里只挑最要紧的几样，(名字, 颜色, 形状)，从下到上。不画鼻子、眼皮、睫毛的细节：画多了反而不像插画。"""
    of = {}
    for part in parts:
        of.setdefault(part["name"], []).append(part)
    out = []

    def put(word: str, kind: str, color=None) -> None:
        if kind in of:
            out.append((word, color or of[kind][0]["color"], [part["curve"] for part in of[kind]]))

    put("嘴唇", "lip")
    put("嘴唇", "upper-lip")
    put("嘴", "mouth")
    put("牙", "teeth")
    if close:
        for word, kind in (("眼睛", "white"), ("眼睛", "iris"), ("眼睛", "pupil"), ("眼睛", "lash")):
            put(word, kind)
    else:
        put("眼睛", "white" if "white" in of else "lash", (of.get("lash") or of.get("iris") or [{"color": None}])[0]["color"])
    put("眉毛", "brow")
    return out


def _dress(owner: np.ndarray, names: list[str], people: set[int], item: dict) -> None:
    """一个人 → 头发、脸、皮肤、配饰，剩下的是衣服。只分还归它自己的像素（手里的杯子、别处圈出来的鞋不动）。"""
    chances, (x0, y0, x1, y1) = item["parts"]
    height, width = owner.shape
    left, top, right, bottom = round(x0 * width), round(y0 * height), round(x1 * width), round(y1 * height)
    if right - left < 8 or bottom - top < 8:
        return
    chances = cv2.resize(np.asarray(chances, np.float32), (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
    kind = chances[..., 1:].argmax(axis=-1) + 1
    kind[chances[..., 1:].max(axis=-1) < _SURE] = 4
    view = owner[top:bottom, left:right]
    mine = view == item["id"]
    for part, word in PARTS.items():
        pieces, count = ndimage.label(_smooth((kind == part) & mine, _SMOOTH * max(height, width)) & mine)
        for k in range(1, count + 1):
            here = pieces == k
            if here.sum() >= _PART * owner.size:
                view[here] = len(names)
                people.add(len(names))
                names.append(f"{item['name']}-{word}")
    names[item["id"]] = f"{item['name']}-衣服"


def _polygons(mask: np.ndarray, area: int) -> list:
    """一样东西的几片，从大到小；太小的不要。里面的洞填上：盖在它上面的东西自己会画。"""
    long_side = max(mask.shape)
    out_of = math.ceil((_POINTS + 3.0 * _SMOOTH) * long_side) + 1  # 贴边的往画外多画一截：抹平、取点都会往里缩，缩掉的得在画外，边上才不露缝
    grown = np.pad(ndimage.binary_fill_holes(mask), out_of, mode="edge").astype(np.uint8)
    out = []
    for contour in sorted(cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < max(0.7 * _LEAST * mask.size, 0.03 * area):  # 画外那一截也算进去了，贴边的宽松一点，不碍事
            break
        points = _outline(contour, long_side)
        if points is not None:
            out.append(np.round(points - out_of + 0.5, 1).tolist())
    return out

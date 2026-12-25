"""场景（scene）的存取：提取层的输出存成单个 .npz 文件。

格式（scene_version 2；版本 2 起 material 分区的每个区域带分层信息 layer / parent / detail_level，
绘制参数 detail_level 按它取舍细节，见 stage3/detail.py）：
- 数组各占一项 a0、a1……（npz 压缩，保留 dtype 和形状）；
- 其余一切放进一项 "doc"：一份 UTF-8 JSON（存成 uint8 数组），顶层有 "format"、"scene_version" 和 "scene"。
  scene 里的 numpy 数组换成 {"__a__": 序号}，numpy 标量换成 {"__np__": dtype, "v": 值}，
  tuple 换成 {"__t__": [...]}，键不全是字符串的 dict 换成 {"__d__": [[键, 值], ...]}。
- 不用 pickle：加载用 allow_pickle=False，打开不可信文件不会执行代码。
加载后 source_key / paths_key 清空（磁盘上的场景不与进程内缓存挂钩）。
重点区域（可选，见 stage3/focus.py）：scene["focus"] 是窗口的列表，每个窗口里的 "scene" 是一份同样格式的局部场景；
scene["focus_photo"] 是求接缝用的原图颜色。没有重点区域的场景没有这两项。
自动找到的脸（可选，见 stage3/faces.py 的 study）：scene["faces"] 是脸的列表；没有脸的场景没有这一项。"""

from __future__ import annotations

import json

import numpy as np

SCENE_VERSION = 2
_FORMAT = "photo2vector-scene"
_REQUIRED = (
    "scene_version", "size", "work_size", "params", "raw", "source_key", "paths_key",
    "lab", "saliency", "measured", "partition", "previews", "cache", "timings_ms",
)


def check_scene(scene) -> None:
    """版本或结构不对就抛 ValueError。"""
    if not isinstance(scene, dict):
        raise ValueError("scene 必须是 extract() 返回的 dict")
    version = scene.get("scene_version")
    if version != SCENE_VERSION:
        raise ValueError(f"scene_version 不符：文件是 {version!r}，本程序只支持 {SCENE_VERSION}")
    missing = [key for key in _REQUIRED if key not in scene]
    if missing:
        raise ValueError("scene 缺少字段：" + ", ".join(missing))
    windows = scene.get("focus") or []
    if windows and "focus_photo" not in scene:
        raise ValueError("scene 缺少字段：focus_photo")
    for item in windows:
        if not isinstance(item, dict) or any(key not in item for key in ("box", "window", "zoom", "scene")):
            raise ValueError("scene 的重点区域缺少字段")
        check_scene(item["scene"])
    for face in scene.get("faces") or []:
        if not isinstance(face, dict) or any(key not in face for key in ("box", "oval", "skin", "zones", "soft", "guards", "parts")):
            raise ValueError("scene 的脸缺少字段")


def save_scene(scene: dict, path) -> None:
    check_scene(scene)
    arrays: list[np.ndarray] = []
    doc = {"format": _FORMAT, "scene_version": SCENE_VERSION, "scene": _encode(scene, arrays)}
    blob = np.frombuffer(json.dumps(doc, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
    payload = {"doc": blob, **{f"a{i}": arr for i, arr in enumerate(arrays)}}
    with open(path, "wb") as handle:
        np.savez_compressed(handle, **payload)


def load_scene(path) -> dict:
    try:
        with np.load(path, allow_pickle=False) as data:
            if "doc" not in data.files:
                raise ValueError("不是场景文件（缺少 doc）")
            doc = json.loads(data["doc"].tobytes().decode("utf-8"))
            if not isinstance(doc, dict) or doc.get("format") != _FORMAT:
                raise ValueError("不是场景文件（format 不符）")
            if doc.get("scene_version") != SCENE_VERSION:
                raise ValueError(f"scene_version 不符：文件是 {doc.get('scene_version')!r}，本程序只支持 {SCENE_VERSION}")
            arrays = {name: data[name] for name in data.files if name != "doc"}
    except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"无法读取场景文件 {path}：{error}") from error
    scene = _decode(doc["scene"], arrays)
    check_scene(scene)
    for item in (scene, *(window["scene"] for window in scene.get("focus") or [])):
        item["source_key"] = ""
        item["paths_key"] = ""
    return scene


def _encode(value, arrays: list):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("scene 里不能有 object 数组")
        arrays.append(np.ascontiguousarray(value))
        return {"__a__": len(arrays) - 1}
    if isinstance(value, np.generic):
        return {"__np__": value.dtype.str, "v": value.item()}
    if isinstance(value, tuple):
        return {"__t__": [_encode(item, arrays) for item in value]}
    if isinstance(value, list):
        return [_encode(item, arrays) for item in value]
    if isinstance(value, dict):
        if all(isinstance(key, str) and not key.startswith("__") for key in value):
            return {key: _encode(item, arrays) for key, item in value.items()}
        return {"__d__": [[_encode(key, arrays), _encode(item, arrays)] for key, item in value.items()]}
    raise TypeError(f"scene 里有无法保存的类型：{type(value).__name__}")


def _decode(value, arrays: dict):
    if isinstance(value, list):
        return [_decode(item, arrays) for item in value]
    if not isinstance(value, dict):
        return value
    if "__a__" in value and len(value) == 1:
        return arrays[f"a{int(value['__a__'])}"]
    if "__np__" in value and len(value) == 2:
        return np.dtype(value["__np__"]).type(value["v"])
    if "__t__" in value and len(value) == 1:
        return tuple(_decode(item, arrays) for item in value["__t__"])
    if "__d__" in value and len(value) == 1:
        return {_decode(key, arrays): _decode(item, arrays) for key, item in value["__d__"]}
    return {key: _decode(item, arrays) for key, item in value.items()}

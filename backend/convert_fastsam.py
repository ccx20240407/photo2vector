"""把 FastSAM 的官方权重（.pt）转成 ONNX，给 segment_objects.py 用。由 fetch_models.py 调用，只需要 onnx 和 numpy。

不用 torch、也不用 ultralytics（后者是 AGPL-3.0，见 docs/research/objects/README.md 的许可证一节）：
- .pt 是一个 zip，里面一份 pickle 加一堆张量。这里只把 pickle 当数据读：里面提到的类一律换成空壳，不加载、不执行任何
  文件里指定的代码；张量直接从 zip 里取。
- 网络就是 YOLOv8 的分割结构（卷积、C2f、SPPF、上采样、拼接、分割头），按空壳里记着的参数逐层搭成 ONNX 图。
  卷积后面的批归一化并进卷积的权重。

输出不解码，留给 segment_objects 用 numpy 做：三个尺度各一组 box（每边 16 档的距离分布）、score（一类）、coef（32 个掩码系数），
外加一张 proto（32 个原型掩码，边长是输入的 1/4）。与 ultralytics 自己导出的结果逐项核对过，见 tests 与研究报告。"""

from __future__ import annotations

import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

_STORAGE = {"HalfStorage": np.float16, "FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64,
            "IntStorage": np.int32, "BoolStorage": np.bool_, "ByteStorage": np.uint8}


class _Shell:
    """空壳：只记下 pickle 里给它的属性。"""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {})

    def __getattr__(self, name):
        for group in ("_modules", "_parameters", "_buffers"):
            found = self.__dict__.get(group)
            if found is not None and name in found:
                return found[name]
        raise AttributeError(name)

    def kind(self) -> str:
        return type(self).__name__


def _tensor(storage, offset, size, stride, *_rest) -> np.ndarray:
    size, stride = tuple(size), tuple(stride)
    if not size:
        return np.array(storage[offset])
    step = storage.itemsize
    return np.array(np.lib.stride_tricks.as_strided(storage[offset:], size, [s * step for s in stride]))


class _Reader(pickle.Unpickler):
    """只认得几个造张量的名字，其余的类都是空壳；pickle 里写的代码一律不执行。"""

    def __init__(self, archive: zipfile.ZipFile, name: str):
        super().__init__(archive.open(name))
        self.archive, self.root = archive, name[: -len("data.pkl")]
        self.shells: dict[str, type] = {}

    def find_class(self, module: str, name: str):
        known = {"OrderedDict": OrderedDict, "_rebuild_tensor_v2": _tensor, "_rebuild_parameter": lambda data, *_rest: data,
                 "Size": lambda items=(): tuple(items), "set": set, "getattr": lambda *_args: None}
        if name in known:
            return known[name]
        if name.endswith("Storage"):
            return name
        return self.shells.setdefault(name, type(name, (_Shell,), {}))

    def persistent_load(self, token):
        _tag, kind, key, _place, _count = token
        return np.frombuffer(self.archive.read(f"{self.root}data/{key}"), _STORAGE[kind])


def read(path: Path):
    """.pt → 网络的空壳（模块树，参数是 numpy 数组）。"""
    with zipfile.ZipFile(path) as archive:
        name = next(item for item in archive.namelist() if item.endswith("data.pkl"))
        return _Reader(archive, name).load()["model"]


class _Graph:
    """往 ONNX 图里加节点；每个方法返回输出的名字。"""

    def __init__(self):
        from onnx import helper, numpy_helper

        self.helper, self.numpy_helper = helper, numpy_helper
        self.nodes, self.constants = [], []

    def add(self, op: str, inputs: list[str], outputs: int = 1, **attributes):
        names = [f"v{len(self.nodes)}_{k}" for k in range(outputs)]
        self.nodes.append(self.helper.make_node(op, inputs, names, **attributes))
        return names[0] if outputs == 1 else names

    def constant(self, value: np.ndarray) -> str:
        name = f"c{len(self.constants)}"
        self.constants.append(self.numpy_helper.from_array(np.ascontiguousarray(value), name))
        return name

    # -- 一层一层

    def conv(self, x: str, layer, norm=None) -> str:
        weight = np.asarray(layer.weight, np.float32)
        across = 1 if layer.kind() == "ConvTranspose2d" else 0  # 输出通道在第几维
        bias = np.zeros(weight.shape[across], np.float32) if layer.bias is None else np.asarray(layer.bias, np.float32)
        if norm is not None:  # 批归一化并进权重
            scale = np.asarray(norm.weight, np.float32) / np.sqrt(np.asarray(norm.running_var, np.float32) + float(norm.eps))
            weight = weight * scale.reshape(-1, 1, 1, 1)
            bias = np.asarray(norm.bias, np.float32) + (bias - np.asarray(norm.running_mean, np.float32)) * scale
        pad = [int(v) for v in layer.padding]
        return self.add("ConvTranspose" if across else "Conv", [x, self.constant(weight), self.constant(bias)],
                        kernel_shape=[int(v) for v in layer.kernel_size], strides=[int(v) for v in layer.stride], pads=pad * 2,
                        group=int(layer.groups))

    def block(self, x: str, layer) -> str:
        """卷积 + 批归一化 + SiLU。"""
        y = self.conv(x, layer.conv, layer.bn)
        return self.add("Mul", [y, self.add("Sigmoid", [y])])

    def concat(self, parts: list[str]) -> str:
        return self.add("Concat", parts, axis=1)

    def layer(self, x, layer):
        kind = layer.kind()
        if kind == "Conv":
            return self.block(x, layer)
        if kind == "C2f":
            half = int(layer.c)
            parts = self.add("Split", [self.block(x, layer.cv1), self.constant(np.array([half, half], np.int64))], 2, axis=1)
            for piece in layer.m._modules.values():
                y = self.block(self.block(parts[-1], piece.cv1), piece.cv2)
                parts.append(self.add("Add", [parts[-1], y]) if piece.add else y)
            return self.block(self.concat(parts), layer.cv2)
        if kind == "SPPF":
            size = layer.m.kernel_size
            size = int(size[0] if isinstance(size, tuple) else size)
            parts = [self.block(x, layer.cv1)]
            for _round in range(3):
                parts.append(self.add("MaxPool", [parts[-1]], kernel_shape=[size, size], strides=[1, 1], pads=[size // 2] * 4))
            return self.block(self.concat(parts), layer.cv2)
        if kind == "Upsample":
            by = float(layer.scale_factor)
            return self.add("Resize", [x, "", self.constant(np.array([1, 1, by, by], np.float32))], mode="nearest",
                            coordinate_transformation_mode="asymmetric", nearest_mode="floor")
        if kind == "Concat":
            return self.concat(x)
        raise ValueError(f"不认得的层：{kind}")

    def branch(self, x: str, layers) -> str:
        """分割头里的一支：若干个卷积块，最后一层是普通卷积。"""
        for item in layers._modules.values():
            x = self.block(x, item) if item.kind() == "Conv" else self.conv(x, item)
        return x


def convert(source: Path, target: Path) -> None:
    """官方 .pt → ONNX（单精度，输入边长是 32 的倍数即可）。"""
    from onnx import TensorProto, checker, helper, save

    layers = list(read(source).model._modules.values())
    graph = _Graph()
    outputs: list[str] = []
    x = "images"
    for number, layer in enumerate(layers):
        origin = layer.f
        x = [x if k == -1 else outputs[k] for k in origin] if isinstance(origin, list) else (x if origin == -1 else outputs[origin])
        if layer.kind() != "Segment":
            x = graph.layer(x, layer)
            outputs.append(x)
            continue
        named = {}
        for k, level in enumerate(x):
            named[f"box{k}"] = graph.branch(level, layer.cv2._modules[str(k)])
            named[f"score{k}"] = graph.branch(level, layer.cv3._modules[str(k)])
            named[f"coef{k}"] = graph.branch(level, layer.cv4._modules[str(k)])
        proto = layer.proto
        named["proto"] = graph.block(graph.block(graph.conv(graph.block(x[0], proto.cv1), proto.upsample), proto.cv2), proto.cv3)
        if number != len(layers) - 1:
            raise ValueError("分割头不是最后一层")
        for name, value in named.items():
            graph.nodes.append(helper.make_node("Identity", [value], [name]))
        shape = [1, None, None, None]
        model = helper.make_model(
            helper.make_graph(graph.nodes, "fastsam", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, "height", "width"])],
                              [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name in named], graph.constants),
            opset_imports=[helper.make_opsetid("", 17)], producer_name="photo2vector")
        model.ir_version = 8
        checker.check_model(model)
        save(model, str(target))
        return
    raise ValueError("没有找到分割头")

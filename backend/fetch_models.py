"""下载可选功能用的模型文件：分物体（backend/segment_objects.py）、自动画脸（backend/find_faces.py）。
文件不进仓库，存到 models/ 下（已在 .gitignore）。

  python backend/fetch_models.py                     # MobileSAM：依次试各个来源，核对 SHA-256
  python backend/fetch_models.py --model faces       # 自动画脸的两个小模型（下载 4 MB，留下 3 MB），核对 SHA-256
  python backend/fetch_models.py --source npm        # 只用某个来源
  python backend/fetch_models.py --model fastsam-x   # FastSAM：下载官方权重，核对 SHA-256，在本机转成 ONNX（要先 pip install onnx）
  python backend/fetch_models.py --check             # 只检查现有文件

MobileSAM 的来源（几处的文件必须逐字节相同，以下面的 SHA-256 为准，对不上的一律不收）：
- npm、npmmirror：npm 包 liyu_sam 1.0.0 的压缩包，只读出其中两个 .onnx，不安装、不运行包里的代码。
  npm 在开发用的云端环境验证过；npmmirror 是它的国内镜像。
- hf、hf-mirror：Hugging Face 上的 Acly/MobileSAM 及其镜像站，按文件名对应；云端环境连不上，未验证，靠 SHA-256 把关。
许可证：多数来源写 MobileSAM 为 Apache-2.0、其中的 TinyViT 部分为 MIT；npm 包自身写 MIT，但那是包装代码的许可证。
正式发布前要到官方仓库（ChaoningZhang/MobileSAM、microsoft/Cream）核对。

FastSAM 的来源：Ultralytics 在 GitHub 上的正式发布（.pt，s 版 24 MB、x 版 145 MB）。转换用 backend/convert_fastsam.py，不需要 torch，
也不运行权重文件里带的任何代码。许可证是 AGPL-3.0，与本项目的 MIT 不相容，不能随本项目分发，只供自己试用；
详见 docs/research/objects/README.md。

自动画脸的来源（都是官方的，版本固定）：
- YuNet：GitHub 仓库 ShiqiYu/libfacedetection.train 里的 onnx/yunet_n_dynamic.onnx，BSD-3-Clause。
- 关键点：Google 放模型的存储桶里的 MediaPipe Face Landmarker（face_landmarker.task，Apache-2.0）。它是一个 zip，核对整包之后
  只取出其中的关键点模型，不解包别的。"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SHA256 = {
    "mobile_sam_image_encoder.onnx": "580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749",
    "sam_mask_decoder_multi.onnx": "8976b90a87ba50a6a72217a5ff994f7d25ce16f2229fcc1ed259e1294c622ffe",
}
_TARBALL = "liyu_sam/-/liyu_sam-1.0.0.tgz"
SOURCES = {
    "npm": f"https://registry.npmjs.org/{_TARBALL}",
    "npmmirror": f"https://registry.npmmirror.com/{_TARBALL}",
    "hf": "https://huggingface.co/Acly/MobileSAM/resolve/main/{name}",
    "hf-mirror": "https://hf-mirror.com/Acly/MobileSAM/resolve/main/{name}",
}
_LIMIT = 200_000_000  # 单次下载的上限，防止来源给错东西

_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{name}.pt"
FASTSAM = {  # 模型 → (官方文件名, .pt 的 SHA-256)
    "fastsam-s": ("FastSAM-s", "c9f78716a81c7aff0d608ccc73e1b82ab3aaad86005049f6a92106a0be6d0844"),
    "fastsam-x": ("FastSAM-x", "752cadc2828edb1cd4bc4f9eb587100631af06ea2108f4c9ed56df4755701e76"),
}


FACES = {  # 自动画脸：文件 → 它的 SHA-256
    "yunet_n_dynamic.onnx": "104ee26c71d5c270ce79a6b3dced91c91013260d29a6bf18f9296c5b8c4c2b12",
    "face_landmarks_detector.tflite": "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5",
}
_YUNET = "https://raw.githubusercontent.com/ShiqiYu/libfacedetection.train/3e238d4f3653cfcc0e17ec8f744146a845967a00/onnx/yunet_n_dynamic.onnx"
_LANDMARKER = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
_LANDMARKER_SHA = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def digest(path: Path) -> str:
    found = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            found.update(chunk)
    return found.hexdigest()


def missing(folder: Path, wanted: dict[str, str] = SHA256) -> list[str]:
    """还缺（或内容不对）的文件名。wanted：文件名 → SHA-256。"""
    return [name for name, want in wanted.items() if not (folder / name).is_file() or digest(folder / name) != want]


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "photo2vector-fetch"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        data = reply.read(_LIMIT + 1)
    if len(data) > _LIMIT:
        raise ValueError("文件过大")
    return data


def _store(folder: Path, name: str, data: bytes, want: str | None = None) -> None:
    """核对后写入；先写临时文件再改名，中断不会留下半个文件。"""
    if hashlib.sha256(data).hexdigest() != (want or SHA256[name]):
        raise ValueError(f"{name} 的 SHA-256 对不上，已丢弃")
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / (name + ".part")
    part.write_bytes(data)
    os.replace(part, folder / name)


def fetch(folder: Path, source: str) -> None:
    """从一个来源取还缺的文件；失败抛异常。"""
    url = SOURCES[source]
    wanted = missing(folder)
    if "{name}" in url:
        for name in wanted:
            _store(folder, name, _download(url.format(name=name)))
        return
    with tarfile.open(fileobj=io.BytesIO(_download(url)), mode="r:gz") as archive:
        # 只按名字读出两个文件的内容，不解包到磁盘
        for member in archive:
            name = member.name.rsplit("/", 1)[-1]
            if member.isfile() and name in wanted:
                _store(folder, name, archive.extractfile(member).read())


def _main_fastsam(folder: Path, model: str, check: bool) -> int:
    target = folder / f"{FASTSAM[model][0]}.onnx"
    if target.is_file():
        print(f"模型文件齐全：{target}")
        return 0
    if check:
        print(f"{folder} 还缺：{target.name}")
        return 1
    print("FastSAM 的权重是 AGPL-3.0：可以自己试用，不能随本项目（MIT）分发。从 GitHub 的官方发布下载……", flush=True)
    try:
        import onnx  # noqa: F401

        fetch_fastsam(folder, model)
    except ImportError:
        print("转换需要 onnx：pip install onnx", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, StopIteration) as error:
        print(f"没成功：{error}", file=sys.stderr)
        return 1
    print(f"完成，SHA-256 已核对，已转成 ONNX：{target}")
    return 0


def fetch_faces(folder: Path) -> None:
    """自动画脸的两个文件；失败抛异常。"""
    detector, landmarks = FACES
    wanted = missing(folder, FACES)
    if detector in wanted:
        _store(folder, detector, _download(_YUNET), FACES[detector])
    if landmarks in wanted:
        bundle = _download(_LANDMARKER)
        if hashlib.sha256(bundle).hexdigest() != _LANDMARKER_SHA:
            raise ValueError("face_landmarker.task 的 SHA-256 对不上，已丢弃")
        with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
            _store(folder, landmarks, archive.read(landmarks), FACES[landmarks])


def _main_faces(folder: Path, check: bool) -> int:
    if not missing(folder, FACES):
        print(f"模型文件齐全：{folder}")
        return 0
    if check:
        print(f"{folder} 还缺：{', '.join(missing(folder, FACES))}")
        return 1
    print("从官方来源下载 YuNet（GitHub）和 MediaPipe 脸部关键点（storage.googleapis.com）……", flush=True)
    try:
        fetch_faces(folder)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, urllib.error.URLError) as error:
        print(f"没成功：{error}。还缺：{', '.join(missing(folder, FACES))}", file=sys.stderr)
        return 1
    print(f"完成，SHA-256 已核对：{folder}")
    return 0


def fetch_fastsam(folder: Path, model: str) -> None:
    """官方权重 → 核对 → 在本机转成 ONNX；失败抛异常。中间的 .pt 不留。"""
    from convert_fastsam import convert

    name, want = FASTSAM[model]
    data = _download(_RELEASE.format(name=name))
    if hashlib.sha256(data).hexdigest() != want:
        raise ValueError(f"{name}.pt 的 SHA-256 对不上，已丢弃")
    folder.mkdir(parents=True, exist_ok=True)
    source, part = folder / f"{name}.pt", folder / f"{name}.onnx.part"
    try:
        source.write_bytes(data)
        convert(source, part)
        os.replace(part, folder / f"{name}.onnx")
    finally:
        source.unlink(missing_ok=True)
        part.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    import find_faces
    from segment_objects import FILES, model_dir

    parser = argparse.ArgumentParser(description="下载分物体、自动画脸用的模型文件")
    parser.add_argument("--model", choices=[*FILES, "faces"], default="mobilesam",
                        help="哪个模型，默认 mobilesam（分物体，45 MB）；faces 是自动画脸的两个小模型（3 MB）")
    parser.add_argument("--dir", type=Path, default=None,
                        help="存放目录，默认 models/ 下各自的文件夹，或环境变量 P2V_MODEL_DIR（分物体）、P2V_FACE_DIR（自动画脸）")
    parser.add_argument("--source", choices=[*SOURCES], action="append", help="只用这个来源（可重复）；默认依次试全部")
    parser.add_argument("--check", action="store_true", help="只检查现有文件，不下载")
    args = parser.parse_args(argv)
    if args.model == "faces":
        return _main_faces(args.dir or find_faces.model_dir(), args.check)
    folder = args.dir or model_dir(args.model)
    if args.model != "mobilesam":
        return _main_fastsam(folder, args.model, args.check)
    if not missing(folder):
        print(f"模型文件齐全：{folder}")
        return 0
    if args.check:
        print(f"{folder} 还缺：{', '.join(missing(folder))}")
        return 1
    for source in args.source or SOURCES:
        print(f"从 {source} 下载……", flush=True)
        try:
            fetch(folder, source)
        except (OSError, ValueError, tarfile.TarError, urllib.error.URLError) as error:
            print(f"  没成功：{error}")
        if not missing(folder):
            print(f"完成，SHA-256 已核对：{folder}")
            return 0
    print(f"还缺：{', '.join(missing(folder))}。可以手动下载后放进 {folder}，再用 --check 核对。", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

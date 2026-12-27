"""提取与绘制分开跑：把提取层的画面信息存成场景文件，再用不同的绘制参数反复重画。

  python backend/run_draw.py extract IMAGE --out scene.npz [--stage3 KEY=VALUE ...] [--focus x0,y0,x1,y1 ...]
  python backend/run_draw.py draw scene.npz --out out.svg [--stage3 KEY=VALUE ...] [--ref 参考图 | --like 参考图] [--sketch 草稿.json] [--png out.png]
  python backend/run_draw.py show scene.npz

extract 与 run_metrics.py 用同一串管线调用（阶段一、阶段二、stage3.extract）；--stage3 可给任何阶段三参数
（含 preset），其中绘制层的部分成为这份场景的默认绘制参数。--focus 给重点区域的框（相对坐标，可给多个）：
每个框放大后单独提取，画的时候并回全图，见 backend/closeup.py。--stage3 objects=1 另用小模型分物体
（可选，要先装 onnxruntime 并下载模型，见 backend/segment_objects.py；缺了会说明，按不分物体继续）。
--stage3 faces=1 另自动找脸、放大、把五官画成干净的形状（可选，要先下载模型，见 backend/find_faces.py；缺了会说明，按不画脸继续）；
这样提取的场景，画的时候给 faces=0 就是不画脸的版本。
draw 只接受绘制层参数（配色、几何、描线、显示开关），给提取层参数会报错；没给的绘制参数沿用场景里存的。
--ref 给一张喜欢的插画：取出它主要的几种颜色，画面里的颜色往这几种上靠（只换颜色，见 backend/stage3/grade.py）。
--like 给一张喜欢的插画：照它的画法重画——只用它那几种颜色，按它的配比、反差、刀法和描线（见 backend/stage3/inks.py）。
--stage3 sketch=1 先认东西再画：用两个小模型在本地写一份草稿（可选，要先下载模型，见 backend/find_things.py；缺了会说明，照常画），存进场景。
--sketch 改用别处来的草稿（云端模型写的、手写的）：一小段文字，从远到近写着画面里有什么、在哪、什么形状，格式见 backend/stage3/sketch.py 的 check；
可以和 --ref、--like 一起用。
场景文件格式见 backend/stage3/scene.py。"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _kv(items: list[str] | None) -> dict:
    from run_metrics import parse_kv

    return parse_kv(items)


def cmd_extract(args) -> int:
    import closeup
    import auto_focus
    import find_faces
    import local_sketch
    import segment_objects
    import stage3
    from pipeline import get_diagnosis, load_rgb, run_phase1
    from stage2 import vectorize

    params = _kv(args.stage3)
    unknown = [key for key in params if key not in stage3.DEFAULTS]
    if unknown:
        print(f"--stage3 没有这些参数：{', '.join(unknown)}", file=sys.stderr)
        return 2
    try:
        boxes = [closeup.parse_box(text) for text in args.focus or []]
    except ValueError as error:
        print(f"--focus {error}", file=sys.stderr)
        return 2
    image = Path(args.image)
    started = time.perf_counter()
    rgb = load_rgb(image)
    token = "stage3:" + image.stem
    diag = get_diagnosis(rgb, token)
    result = run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag)
    if result.ink is None or result.oklab is None:
        print(f"{image} 阶段一没有墨线或 OKLab", file=sys.stderr)
        return 1
    size = (result.stats["width"], result.stats["height"])
    vector = vectorize(result.ink, result.oklab, None, source_key="bench:" + image.stem, display_size=size)
    objects, note = segment_objects.for_params(rgb, params)
    if note["status"] != "off":
        print(segment_objects.describe(note), file=sys.stderr if note["status"] == "unavailable" else sys.stdout)
    scene = stage3.extract(
        result.oklab,
        vector["vector_data"]["paths"],
        params or None,
        display_size=size,
        source_key="bench:" + image.stem,
        paths_key="default",
        w_tex=diag.get("w_tex_256"),
        energy_norm=result.energy_norm,
        source_rgb=rgb,
        objects=objects,
    )
    plan, note = local_sketch.for_params(rgb, params)
    if note["status"] != "off":
        print(local_sketch.describe(note), file=sys.stderr if note["status"] == "unavailable" else sys.stdout)
    spots, zoomed = auto_focus.for_params(rgb, params, size, plan) if plan is not None else (None, {"status": "off"})
    faces, note = find_faces.for_params(rgb, params) if plan is None else (None, {"status": "off"})
    if boxes or faces or spots:
        scene = closeup.add_focus(scene, rgb, boxes, params or None, objects=objects, faces=faces, spots=spots)
    if boxes:
        count = sum(1 for item in scene.get("focus") or [] if not (item.get("face") or item.get("auto")))
        print(f"重点区域 {count} 个（给了 {len(boxes)} 个框；太大或太小的略去）")
    if note["status"] != "off":
        print(closeup.describe_faces(closeup.report_faces(note, scene)), file=sys.stderr if note["status"] == "unavailable" else sys.stdout)
    if zoomed["status"] != "off":
        print(auto_focus.describe(auto_focus.report(zoomed, scene)), file=sys.stderr if zoomed["status"] == "unavailable" else sys.stdout)
    if plan is not None:
        scene = {**scene, "sketch": plan}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    stage3.save_scene(scene, args.out)
    print(f"场景已存 {args.out}（{Path(args.out).stat().st_size / 1e6:.1f} MB），全程 {time.perf_counter() - started:.1f} 秒，"
          f"其中提取 {scene['timings_ms']['extract'] / 1000.0:.1f} 秒")
    return 0


def cmd_draw(args) -> int:
    import stage3

    params = _kv(args.stage3)
    scene = stage3.load_scene(args.scene)
    bad = sorted(key for key in params if key in stage3.EXTRACT_KEYS or key == "preset")
    if bad:
        print(f"draw 只接受绘制层参数；这些是提取层参数：{', '.join(bad)}。要改它们请重新 extract。", file=sys.stderr)
        return 2
    unknown = [key for key in params if key not in stage3.DEFAULTS]
    if unknown:
        print(f"--stage3 没有这些参数：{', '.join(unknown)}", file=sys.stderr)
        return 2
    if args.ref:
        from pipeline import load_rgb
        from stage3.grade import read_palette

        params["grade_ref"] = ",".join(read_palette(load_rgb(args.ref)))
        print(f"参考色 {params['grade_ref']}")
    if stage3.draw_params(scene, params)["faces"] and not scene.get("faces"):
        print("这份场景里没有脸（提取时没给 faces=1，或者没有找到）：照不画脸的画", file=sys.stderr)
    if args.like:
        from pipeline import load_rgb
        from stage3 import inks

        params["ink_ref"] = inks.pack(inks.read_style(load_rgb(args.like)))
        print(f"参考画法 {params['ink_ref']}")
    if args.sketch:
        from stage3 import sketch

        try:
            scene["sketch"] = sketch.check(Path(args.sketch).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            print(f"--sketch {error}", file=sys.stderr)
            return 2
        params.setdefault("sketch", 1)
        print(f"草稿 {len(scene['sketch']['things'])} 样东西")
    elif stage3.draw_params(scene, params)["sketch"] and not scene.get("sketch"):
        print("这份场景里没有草稿（提取时没给 sketch=1，也没有用 --sketch 给一份）：照常画", file=sys.stderr)
    started = time.perf_counter()
    out = stage3.draw(scene, params or None)
    elapsed = time.perf_counter() - started
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(out["svg_text"], encoding="utf-8")
    print(f"SVG 已写 {args.out}（{len(out['svg_text']) / 1000:.0f} KB），绘制 {elapsed:.2f} 秒")
    if args.png:
        from metrics import render
        from PIL import Image

        size = (out["size"]["width"], out["size"]["height"])
        Image.fromarray(render.render(out["svg_text"], size)).save(args.png)
        print(f"PNG 已写 {args.png}")
    return 0


def cmd_show(args) -> int:
    import stage3

    scene = stage3.load_scene(args.scene)
    partition = scene["partition"]
    extraction = partition.get("extraction")
    print(f"scene_version  {scene['scene_version']}")
    print(f"画布           {scene['size']['width']} x {scene['size']['height']}，工作尺寸 {scene['work_size']['width']} x {scene['work_size']['height']}")
    print(f"分区模式       {scene['params']['partition_mode']}（预设 {scene['params']['preset']}），区域 {partition['region_count']}，原图统计颜色 {'是' if scene['raw'] else '否'}")
    if extraction is not None:
        kinds = Counter(item["kind"] for item in extraction["regions"] if item["area"] > 0)
        print("区域类型       " + "，".join(f"{kind} {count}" for kind, count in sorted(kinds.items())))
        types = Counter(item["type"] for item in extraction["boundaries"])
        print(f"边界类型       共 {len(extraction['boundaries'])}：" + "，".join(f"{kind} {count}" for kind, count in sorted(types.items())))
    else:
        print("区域类型       （该分区模式没有提取信息）")
    print(f"笔画           {len(scene['measured'])}")
    for index, item in enumerate(scene.get("focus") or [], start=1):
        box = ", ".join(f"{value:.3f}" for value in item["box"])
        print(f"重点区域 {index}     框 {box}，放大 {item['zoom']:.2f} 倍，区域 {item['scene']['partition']['region_count']}" + ("（自动找到的脸）" if item.get("face") else ""))
    for index, face in enumerate(scene.get("faces") or [], start=1):
        box = ", ".join(f"{value:.3f}" for value in face["box"])
        print(f"脸 {index}           框 {box}，五官 {len(face['parts'])} 个形状" + ("" if face["skin"] else "（侧脸，只放大）"))
    print("提取参数       " + ", ".join(f"{k}={v}" for k, v in scene["extract_params"].items() if k in ("preset", "partition_mode", "shade_levels")))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_extract = sub.add_parser("extract", help="图片 → 场景文件")
    p_extract.add_argument("image")
    p_extract.add_argument("--out", required=True, type=Path)
    p_extract.add_argument("--stage3", nargs="+", metavar="KEY=VALUE", help="阶段三参数（值按 JSON 解析，否则当字符串）")
    p_extract.add_argument("--focus", nargs="+", metavar="x0,y0,x1,y1", help="重点区域的框，相对坐标 0–1，可给多个")
    p_extract.set_defaults(func=cmd_extract)
    p_draw = sub.add_parser("draw", help="场景文件 → SVG（可选 PNG）")
    p_draw.add_argument("scene")
    p_draw.add_argument("--out", required=True, type=Path)
    p_draw.add_argument("--stage3", nargs="+", metavar="KEY=VALUE", help="绘制层参数")
    p_look = p_draw.add_mutually_exclusive_group()
    p_look.add_argument("--ref", type=Path, metavar="参考图", help="跟这张图的用色：取出它的几种颜色当 grade_ref")
    p_look.add_argument("--like", type=Path, metavar="参考图", help="照这张图的画法重画：颜色、配比、反差、刀法、描线，当 ink_ref")
    p_draw.add_argument("--sketch", type=Path, metavar="草稿.json", help="照这份草稿画（可选，研究分支）")
    p_draw.add_argument("--png", type=Path, help="另用独立渲染器（metrics.render）输出 PNG")
    p_draw.set_defaults(func=cmd_draw)
    p_show = sub.add_parser("show", help="打印场景摘要")
    p_show.add_argument("scene")
    p_show.set_defaults(func=cmd_show)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ValueError as error:
        print(f"错误：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

# 材质轮廓与平涂造型的评测方法

本实验观察两个物体贴在一起时能否读出各自的形状，单个物体的渐变能否概括成较少的色面，以及留下的曲线是否便于继续编辑。原始算法取自 `0d1bb71090d0258cb400c53177bbe5d32c2e664a`。

## 输入与对照

固定清单有 28 张，20 张调参、8 张留出。13 张新增素材包含 11 张摄影和 2 张三维渲染，其中 9 张调参、4 张留出。既有清单中标作 `kind=illustration` 的蓝墨漫画、豹头骨和白虎武士参加全量兼容回归。摄影、渲染和非平涂画作的效果另在其余 25 张上汇总。草地、碎石两张没有明确单一主体，专用于观察纹理。各图的用途和来源见[清单](../../../samples/manifest.json)和[素材署名](../../../samples/PROVENANCE.md)。

每个算法版本冻结后，对每张图分别生成勾线平涂和无线平涂的 SVG。每张开启新进程，两种画法共用同一次图像诊断、像素线稿和矢量笔画，各自执行第三阶段。使用项目的 `metrics.score` 和 resvg 独立渲染，目标画布长边最多 1024 像素。每轮待 56 个结果齐全后再审图。

色差超标占比指完整 SVG 渲染与轻微平滑的原图之间 OKLab 色差大于 0.10 的像素比例。每张图先独立计算，再按图等权平均。记录色块数、锚点数和原图缺少支持的色块边界长度，避免把增加图元换来的保真度提升读作造型改善。按色块计算的边界召回以项目的像素线稿为参照。

## 预处理依据

光照变暗时，同一材质的亮度和色度常常一起变化。第一轮在 OKLab 原图上沿边界两侧取样，用亮度比例估计这部分变化，再检查剩余色度差是否在两个尺度上都存在。第一轮改变的是合并色块时使用的证据，最终填色仍从原图取得。这样可以检验用户提出的「把固有色和受光分开」这一思路。研究没有估计真实漫反射贴图，单张照片也没有提供照明和材质的真值。

亮度受照明影响的处理思路可参见 Land 与 McCann 的 [Retinex 论文](https://doi.org/10.1364/JOSA.61.000001)。与比较不同尺度、平滑时保留局部边缘有关的背景文献包括 [Tomasi 与 Manduchi 的双边滤波](https://doi.org/10.1109/ICCV.1998.710815)和 [He、Sun 与 Tang 的导向滤波](https://people.csail.mit.edu/kaiming/eccv10/index.html)。本研究使用的取样和合并规则在 `backend/stage3/tonesplit.py` 中。

## 局部轮廓

研究审阅者 Codex 在原图上逐点描出六段曲线，保存于[轮廓坐标](contours.json)。白罐、泡泡和钢琴人物是项目先前已知的案例。咖啡杯口与座椅前脚提供跨素材对照。标注没有参与算法运行。

沿每条折线按弧长等距取点，间距最多 1 像素。匹配半径取画布长边的 0.3%，最低 2 像素，分别统计去线渲染与完整渲染在此半径内有可见边缘的点数。记录每条弧的覆盖率。附近其他线条也可能贡献命中，因此同时审看实际 SVG。六段曲线只有一位审阅者。留出图在每轮验收时都可见，泡泡糖的问题在研究开始前也已知晓。这些读数只能描述本批素材。

## 复现

本次环境为 CPython 3.13.5、OpenCV 5.1.0、NumPy 2.5.5、SciPy 1.18.1、scikit-image 0.26.0、Pillow 13.0.0、resvg-py 0.5.0。安装项目的开发依赖后，在研究分支根目录运行以下命令。将 `REV` 设为要复核的完整算法提交，将 `SNAP` 指向空目录。素材始终从当前研究分支读取。

```sh
mkdir -p "$SNAP"
git archive "$REV" | tar -x -C "$SNAP"
python docs/research/structure/evaluate.py --code "$SNAP" --corpus . --revision "$REV" --out "outputs/research/$REV" --jobs 2
```

每个结果目录包含两种预设各自的 `report.json`、SVG、色差热图和假轮廓图。逐图检查点验证输入和 SVG 的 SHA-256，可在同一环境及版本下续跑。比较时把参数指向对应预设的目录。例如下列命令审阅勾线平涂，换用 `flat` 即可审阅无线平涂。

```sh
python backend/review_metrics.py --baseline "$BASE/illustration" --round-1 "$R1/illustration" --round-2 "$R2/illustration" --sheets --per-page 4 --out outputs/research/gallery
python backend/run_contour_probes.py docs/research/structure/contours.json --run base="$BASE/illustration" --run r1="$R1/illustration" --run r2="$R2/illustration" --out outputs/research/contours.json
```

# 保真度指標說明

這套指標是步驟 1-B 立的「尺子」：之後每個算法改動，都用它判斷畫面是變好還是變壞。指標只吃四樣輸入——原圖、導出的 SVG 文字、階段一的像素線稿、階段二的矢量路徑——不讀階段三的內部結構，所以階段三重寫後仍然有效。全部是傳統影像處理，不含任何神經網絡。

## 怎麼跑

樣張清單是 `samples/manifest.json`：15 張，每張有 `id`、`short`（短名）、`split`（`tune` 調參集 10 張、`holdout` 留出集 5 張）、`builtin`（最早的四張）。指標記錄一律以 `id` 作鍵（`knight`、`tile`、`beach`、`toy`、`mj01_felt_wolf` …），表格顯示短名和所屬集合。留出集只用於驗收，不參與調參。

```bash
.venv/bin/python backend/run_metrics.py                         # 等同 --set builtin：四張內置，寫 outputs/metrics/latest.{json,md} 和熱圖
.venv/bin/python backend/run_metrics.py --set all               # builtin / tune / holdout / all
.venv/bin/python backend/run_metrics.py --set all --overview    # 另寫 outputs/metrics/overview_latest.png（每張一對「原圖 | 獨立渲染」）
.venv/bin/python backend/run_metrics.py --set tune --stage3 palette_k=12 --stage2 fit_tol=1.5   # 參數覆蓋（值按 JSON 解析，否則當字符串；未知鍵報錯）
.venv/bin/python backend/run_metrics.py --images a.jpg b.png     # 任意圖片走我們的管線（以文件名主幹作鍵）
.venv/bin/python backend/run_metrics.py --svg x.svg --image x.jpg  # 給任何外部 SVG 打分（不假設圖層 id）
.venv/bin/python backend/run_metrics.py --set all --compare docs/metrics/current.json   # 對比，有回歸則退出碼 1
.venv/bin/python backend/run_metrics.py --set all --save-baseline docs/metrics/current.json
```

- 摘要表在每個樣張之後附三行均值（調參集、留出集、全部），同樣存在 JSON 的 `aggregate` 裡；`meta` 記每個鍵的短名和集合。
- 用了 `--stage2` / `--stage3` 時，覆蓋的參數記在 JSON 的 `overrides` 裡。
- `--compare` 只比兩邊共有的樣張鍵，並列出兩邊各跳過了哪些；沒有任何共同鍵時視為失敗。

`--svg` 模式下，SVG 會被渲染到與我們管線相同的畫布尺寸（長邊不超過 1024），邊界參考仍用我們的階段一線稿（`--no-ink` 可跳過），這樣外部矢量化工具和我們的結果能直接比較。四張內置樣張的默認運行約 35 秒，15 張約 3 分鐘。

## 共同約定

- **畫布**：SVG 自身的寬高（我們的管線即階段一輸出尺寸，長邊 ≤ 1024）。
- **獨立渲染**：用 resvg（`resvg-py` 套件）柵格化 SVG，而不是我們自己的 `paperstack.rasterize`，這樣才能抓到「預覽和導出的 SVG 不一致」的缺陷。
  - **完整渲染（full）**：SVG 原樣渲染。
  - **只看色塊（shapes）**：所有元素的描邊設為 none，並隱藏 id 以 `strokes` 開頭的圖層。不依賴圖層 id，外部 SVG 同樣適用。
  - 找邊界時另外渲染一份不抗鋸齒的版本（`crisp_edges`）。
- **參考圖**：原圖用面積插值縮到畫布尺寸，再做 σ = 0.002 × 長邊的高斯平滑（1024 長邊時約 2 像素），去掉噪點和細紋理。
- **色差 ΔE**：OKLab 空間的歐氏距離。0.02 左右是剛能察覺，0.10 是明顯不同的顏色。
- **容差 τ**：max(2, 0.003 × 長邊) 像素（1024 長邊時約 3 像素）。

## 1. 色彩保真（`color.full.*`、`color.shapes.*`）

把獨立渲染結果和參考圖逐像素比 ΔE。`full` 含筆畫，`shapes` 只有色塊。

| 指標 | 意思 | 方向 |
|---|---|---|
| `mean` | 平均色差 | 越低越好 |
| `p90` | 90% 的像素色差不超過這個值 | 越低越好 |
| `bad_frac` | 色差超過 0.10 的像素佔比 | 越低越好 |
| `largest_blob` | 色差超過 0.10、且連成一整片的最大區域佔畫布的比例 | 越低越好 |

`largest_blob` 用來區分「整個主體塌掉」和「零散的小誤差」：先用半徑約 τ 的圓盤做開運算，把沿邊界一兩像素寬的錯位細條去掉，再取最大的連通塊。`bad_frac` 高而 `largest_blob` 低，說明錯誤分散；兩者都高，說明有一大塊東西整體畫錯了。

每張樣張會輸出熱圖 `outputs/metrics/heat_<樣張>.png`：左為平滑後的原圖，中為獨立渲染，右為 ΔE 熱圖（藍 = 0，紅 = 0.30 以上；白線是 ΔE = 0.10 的等值線，品紅粗線圈出最大壞塊）。

**局限**：
- 插畫本來就是簡化，ΔE 不可能是 0；色塊越少，誤差自然越大，所以要和複雜度一起看。
- 參考圖只是輕度平滑的原圖，筆觸、網點等紋理被平塗掉也會算進誤差。
- 主體和背景的色差本來就小時（例如騎士的深色盔甲和深色背景），主體塌成一塊深色不一定超過 0.10，`largest_blob` 會偏低，這時要看邊界召回。

## 2. 邊界覆蓋（`boundary.*`）

參考邊 = 階段一最終線稿（`Phase1Result.ink`，強度 ≥ 0.32，與階段二的二值化門檻一致），縮放到畫布尺寸後細化成單像素骨架。

候選邊 = 只看色塊渲染中相鄰像素顏色不同（ΔE > 0.02）的地方，加上筆畫像素（完整渲染與只看色塊渲染不同的地方，細化成中心線）。

| 指標 | 意思 | 方向 |
|---|---|---|
| `recall` | 參考邊上的像素，τ 內有候選邊的比例：線稿裡的結構有多少被畫出來 | 越高越好 |
| `precision` | 候選邊像素，τ 內有參考邊的比例：畫出來的邊有多少落在真實結構上 | 越高越好 |
| `f1` | 兩者的調和平均 | 越高越好 |

分三組報告：`all`（色塊邊界 + 筆畫）、`shapes`（只看色塊邊界：色塊本身是否表達了結構）、`strokes`（只看筆畫：線條是否補上了結構）。

**局限**：
- **階段一線稿是我們自己的產物，不是標準答案。** 它漏掉的邊不會被扣分，它多出的雜線會壓低召回。
- 色塊邊界在色塊很少時必然稀疏，召回低是預期的；要和色彩保真一起看。
- 兩種近似顏色的色塊之間的邊界也會算作候選邊。

## 3. 筆畫連續性（`strokes.*`，只對階段二輸出）

讀階段二 `vector_data["paths"]`，把貝塞爾曲線以 1 像素步長採樣。

| 指標 | 意思 | 方向 |
|---|---|---|
| `path_count` | 路徑數 | 參考 |
| `total_length` / `median_length` / `mean_length` | 總長、長度中位數、平均長度（像素） | 中位數越長越好 |
| `closed_count` / `closed_ratio` | 閉合路徑數和佔比 | 越高越好 |
| `dangling_endpoints` | 開放路徑的端點，τ 內沒有任何其他路徑，且不貼畫布邊緣 | 越少越好 |
| `long_length_share` | 長度超過畫面對角線 5% 的路徑，承擔了總長的多少 | 越高越好 |
| `ink_recall` / `ink_precision` | 矢量筆畫（1 像素中心線）對像素線稿骨架的召回和精確，容差收緊為 max(1.5, 0.002 × 長邊) | 越高越好 |

**局限**：
- 階段二會按設計丟掉短筆畫和弱筆畫，所以 `ink_recall` 不會到 1。
- 懸空判定只看「其他路徑」：一條路徑首尾靠在一起卻沒標為閉合時，它的兩個端點仍算懸空。
- 線稿本身的閉合輪廓有多少，目前沒有單獨統計，閉合率只能縱向比較。

## 4. 複雜度（`complexity.*`）

直接解析 SVG，不假設圖層 id。

| 指標 | 意思 |
|---|---|
| `shape_count` | 有填充的幾何元素數（鋪滿整張畫布的托底矩形不計，單獨記在 `ground_rects`） |
| `shape_count_bg` / `shape_count_fg` / `shape_count_other` | 認得我們的圖層 id（`bg-shapes`、`fg-*`）時拆分，外部 SVG 全部計入 other |
| `shape_anchors` | 色塊錨點數：每段線段的終點；未閉合子路徑加上起點，`Z` 用直線補邊時也加上起點 |
| `stroke_paths` / `stroke_anchors` | 有描邊的元素數和錨點數 |
| `svg_bytes` | SVG 字節數 |

方向：在保真度不變的前提下越少越好。對比基線時複雜度只發出「注意」，不判定為回歸。

**局限**：不解析 `<style>` 樣式表和 `<use>` 引用；`display="none"` 的子樹不計。我們自己的統計（`pipeline_stats`）在擬合失敗退回折線的色塊上記 0 個錨點，因此 `shape_anchors` 可能比內部統計略多。

## 5. 一致性（`consistency.*`）

獨立渲染結果和我們內部預覽圖（`previews["final"]`、`previews["shapes"]`）比 ΔE。

| 指標 | 意思 | 方向 |
|---|---|---|
| `mean` | 平均色差 | 越低越好 |
| `frac_gt_005` | 色差超過 0.05 的像素佔比 | 越低越好 |

數值大說明預覽和導出的 SVG 畫的不是同一張圖。抗鋸齒差異會留下少量底噪（只看色塊約 1% 像素），內部預覽的描邊不畫半透明、線寬取整，所以 `final` 的底噪更高（約 2–5%）。

## 回歸判定（`--compare`）

某項變差超過 max(絕對容差, 相對容差 × |基線值|) 就算回歸，退出碼為 1。`--tolerance-scale` 可整體放寬或收緊。

| 指標 | 絕對容差 | 相對容差 |
|---|---|---|
| `color.*.mean`、`consistency.*.mean` | 0.005 | – |
| `color.*.p90` | 0.010 | – |
| `color.*.bad_frac`、`color.*.largest_blob` | 0.020 | – |
| `boundary.*.recall/precision/f1` | 0.020 | – |
| `strokes.closed_ratio`、`long_length_share`、`ink_recall`、`ink_precision` | 0.020 | – |
| `strokes.dangling_endpoints` | 5 | 10% |
| `consistency.*.frac_gt_005` | 0.010 | – |
| `complexity.*`（只提示，不致命） | 色塊 5、錨點 50、字節 5000 | 50% |

管線是確定性的：兩次獨立進程運行，所有指標完全相同，所以容差只需覆蓋有意的改動，不需要覆蓋隨機波動。

## 基線與當前快照

- `baseline-2026-12-03-all.json` / `.md`：**凍結的起點**，15 張樣張（按清單 id 作鍵）。是接手當天、幾何錯誤修正**之前**的結果，由原先兩份凍結基線（四張內置、十一張新增）原樣合併而來，只改了鍵名，數值沒有重算。用來回答「我們一共走了多遠」，不再更新。
- `current.json` / `.md`：**移動快照**，同樣 15 張。統籌者每接受一次改動就更新一次（`--set all --save-baseline docs/metrics/current.json`），用來抓步驟之間的回歸：每次改動先 `--compare docs/metrics/current.json`，通過並被接受後再覆蓋它。
- 日常驗證：`--set builtin --compare docs/metrics/baseline-2026-12-03-all.json` 看有沒有比起點更差；`--set all --compare docs/metrics/current.json` 看有沒有比上一步更差（兩邊鍵相同、管線確定，沒有改動時差值全為零）。
- 凍結基線在數值上體現的已知問題（四張內置）：
  - 藍磚：`bad_frac` 0.32（四張最高），最大壞塊 8%，熱圖顯示正好是丟失的粉色奶昔；夾克條紋併進藍牆也是一片紅。
  - 潮玩：最大壞塊是被黑髮吞掉的臉。
  - 騎士：`bad_frac` 0.22，但最大壞塊只有 2%（劍），因為深棕色塊與深色盔甲、背景的色差多在 0.05–0.10 之間，錯誤被切成碎片；整體塌陷主要體現在邊界召回只有 0.27（四張最低，只看色塊時 0.22）。
  - 階段二：四張的閉合率都只有 1–3%，懸空端點 247–483 個。

## 外部基線（rustorizer、VTracer）

`backend/run_baselines.py` 讓兩個傳統位圖描摹器在同樣的畫布尺寸（長邊 ≤ 1024）下掃一組複雜度設置，用上面同一套指標打分；結果見 `external-baselines-2026-12-03.{json,md}`（15 張樣張，內置四張與新增樣張分開列，留出集標「留出」；「我們」一行取自凍結基線）。

- VTracer：`.venv/bin/pip install vtracer`（Python 綁定，未安裝時腳本跳過它）。
- rustorizer：在其倉庫裡 `cargo build --release`，二進制是 `target/release/vector-cli`。用 `--rustorizer-bin` 或環境變量 `RUSTORIZER_BIN` 指定；否則查 PATH，找不到就跳過。
- 運行：`.venv/bin/python backend/run_baselines.py --set all`（默認 `--set builtin`；輸出在 `outputs/baselines/`，含聯絡表）；加 `--write-docs` 才會寫 `docs/metrics/` 的結果文件，「讀『同複雜度比較』時要注意錨點數」一節也由數據生成。四張約 3 分鐘，15 張約 10 分鐘。
- 邊界參考仍是我們自己的階段一線稿，外部工具的邊界精確/召回只宜看大趨勢。

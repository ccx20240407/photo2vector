# Photo2Vector

把一張照片轉成分層的矢量插畫（SVG）。全程只用傳統計算機視覺、非真實感渲染（NPR）和計算幾何，**不使用任何神經網絡**（包括深度估計、分割模型）。

## 現狀

- 階段一（像素線稿）：效果良好，海灘、藍磚的輪廓乾淨連貫，騎士偏密。
- 階段二（矢量筆畫）：閉合輪廓會被切成許多短線，斷線問題明顯。
- 階段三（色塊插畫）：大關係和主體讀得出來；小臉、手、字標在全圖尺度下會被抹平，可以用下文的「重點區域」框選放大補回。以暗色為主的畫面（例如騎士）仍偏碎。

詳細的實測數字、已知問題與接手後的執行計劃見 [`docs/ROADMAP.md`](docs/ROADMAP.md)。[`PLAN.md`](PLAN.md) 是原作者的研究日誌，保留原樣。

`research/illustration-structure-v1` 以 28 張固定素材檢查平塗插畫對物體邊緣和內部細節的保留程度。兩輪結果、原圖與 SVG 的逐張對照見[研究報告](docs/research/structure/README.md)。

`research/illustration-diffuse-v2` 從該分支的 `3214d78` 接續。此批加入四張彩色照片，完成單張相對固有色、材質邊界、連續光照與照片細節的九輪實驗。[九輪研究與圖集](docs/research/intrinsic/README.md)

兩條研究分支都已併入後續開發，之後的進展（重點區域）見下文與 [`docs/ROADMAP.md`](docs/ROADMAP.md) 第 2h 節。

## 流程

1. 階段一 `pipeline.run_phase1`：照片 → 像素線稿。
2. 階段二 `stage2.vectorize`：線稿 → 矢量筆畫。
3. 階段三 `stage3.illustrate`：OKLab 圖像 + 筆畫 → 色塊與筆畫疊成的 SVG。

## 環境準備

在 Python 3.13 上開發和驗證，不為舊版本保留兼容。

```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/pip install -r backend/requirements-dev.txt   # 跑測試和保真度指標時需要
```

`requirements.txt` 只設版本下限，不設上限。

## 啟動

後端（FastAPI，默認 `127.0.0.1:8765`）：

```bash
.venv/bin/python backend/server.py
curl http://127.0.0.1:8765/api/samples     # 返回內置樣張列表
```

若存在 `web/dist`，後端會同時託管前端。

前端工作台（React + Vite + Paper.js，見 [`web/README.md`](web/README.md)）。以下 npm 命令取自 `web/package.json`，`npm ci` 和 `npm run build` 已在雲端環境驗證通過。鎖文件裡的下載地址指向 `registry.npmmirror.com`；連不上這個鏡像站的環境（例如雲端環境）改用官方源安裝：`npm ci --replace-registry-host=always --registry=https://registry.npmjs.org/`。

```bash
cd web
npm ci
npm run dev      # 開發伺服器，/api 代理到 127.0.0.1:8765，需先啟動後端
npm run build    # 產出 web/dist
```

## 五種預設

階段三有五套成套的參數，用 `preset` 選擇（工作台的階段三面板頂部可以直接選；也可經接口參數或指標腳本的 `--stage3 preset=...` 使用）：

- `faithful`（默認）：色塊盡量忠於照片。
- `illustration`（勾線平塗）使用色調分離分區，再按色系與明度設計配色。相鄰近色面會合併，有邊緣證據的色塊交界可以描線。
- `flat`：無線平塗。分區和配色與 `illustration` 完全相同，只是不描線；同一份提取結果可以在兩者之間直接重畫。沒有線遮住邊界，適合主體乾淨、顏色分明的圖（潮玩、藍磚、墨線卡通）；整張都是紋理的圖（草地、碎石）不適合。
  兩者都做**形狀整理**：不併塊，只把邊畫好——像圓的畫成真橢圓（杯口、車燈、鏡片，被擋住一段也認得出），直的畫直，尖的留尖，圓角用切線相接，沒有真實邊緣的明暗交界抹順。
  也都**收碎斑**（`gen_spots`，0–1，默認 0.8）：捲髮、格子布、石頭、毛氈被紋理切成的迷彩似的碎塊收成大塊；邊緣清楚的（牙、眼鏡、欄杆）和不碎的地方不動，沒收過的塊顏色不變。
  也都**重切明暗**（`gen_shade`，0–1，默認 0.8）：每樣東西裡沒有清楚邊緣的明暗塊丟掉，按大的受光面重切一兩刀，像插畫那樣一個底色加一道影子。`gen_blade` 定刀法：0 是弧線，1 是直線。
- `poster`：概括平塗，最接近矢量插畫。以無線平塗為底稿再畫一遍：碎塊併成大塊，每樣東西最多一個底色加一塊陰影，輪廓按直線、尖角和長弧重畫。塊數、錨點約為底稿的一半（加了重點區域時約六成，框裡的細節概括得輕）。
- `cutout`：剪影平塗，最像成品的扁平插畫，同樣不用任何模型。照畫插畫的人下筆的次序重畫：先沿顏色分區切塊，圈出主角的剪影，背景收成幾大塊，主角裡保留細節，外形整條重畫，最後把整幅畫的顏色和明暗重新設計。五個滑桿：「背景安靜」（`cut_calm`，0 就是不分主角和背景）、「併塊」（`cut_merge`）、「顏色分區」（`ts_zone`，越大，顏色差一點點也要分開；0 就是按明暗分檔切）、「外形概括」（`cut_bold`）、「重新配色」（`scheme`，0 就是照片原來的顏色）。
  圈主角靠的是背景虛不虛、貼不貼畫邊、顯不顯眼，草地、菜攤、滿街店招這種沒有主角的照片會自動跳過。顏色是重新設計的，不求和照片一樣；膚色那一段的深淺跟著照片，不會畫淺，也不會畫成橙色。它是整張概括，不畫重點區域，臉通常只剩大的明暗。每張比無線平塗多 2–3 秒。做法、數字和限制見 `docs/ROADMAP.md` 第 2m、2n 節。

`illustration`、`flat`、`poster` 的提取完全相同，同一份場景可以在它們之間直接重畫；`cutout` 多一步「沿顏色分區切」，要單獨提取。四種插畫預設的總色數都低於 24，重點區域裡的顏色也算在內。`poster` 的主要控制是「概括程度」（`gen_level`，0 就是底稿，越大塊越少）、「明暗檔數」（`gen_tones`）和「規整輪廓」（`geo_fit`），這三個在 `illustration`、`flat` 裡也能用。不概括時的去碎條、抹順明暗交界由「理邊」（`gen_neat`）控制，關掉它和「規整輪廓」就回到舊的畫法。

**調色**（只換顏色，分塊和輪廓不變，任何預設都能用，見 `backend/stage3/grade.py`）：

- 「提純」（`grade_vivid`，0–1）：發悶的顏色提一點彩，暗部偏冷、亮部偏暖；本來就鮮豔的、灰的不動。三個插畫預設默認 0.7，0 就是照片原來的顏色。剪影平塗重新配色時不用它。
- 「跟參考圖的用色」（`grade_ref`、`grade_mix`）：給一張喜歡的插畫，取出它主要的幾種顏色，畫面的顏色往這幾種上靠。工作台裡點「選參考圖」；命令行用 `run_draw.py draw scene.npz --out out.svg --ref 插畫.png`，或直接給顏色 `--stage3 "grade_ref=#7d2e29,#f09d74,#216caf"`。

**照參考圖畫**（`ink_ref`，見 `backend/stage3/inks.py`）：給一張喜歡的插畫，照它的畫法重畫——只用它那幾種顏色，按它的配比和明暗反差派給每一塊，直線多的用直刀切明暗，有描線的照它的粗細描。工作台裡點「照參考圖畫」；命令行用 `run_draw.py draw scene.npz --out out.svg --like 插畫.png`。適合色塊清楚的參考圖和主體分明的照片；參考圖的顏色越少，挨著的東西越容易同色。

在工作台選「勾線平塗」或「無線平塗」後可勾選「照片細節檔」（`photo_detail=1`）。它對輕度保邊的原圖做率失真分區，增加可編輯色面以保留人物五官和明暗，代價是更多節點與顏色。普通勾線平塗的進階選項「連續光照漸變組數」（`gradients=2`）可把天空、桌面等表面改用兩端顏色可編輯的 SVG 漸變。相對固有色與光照層可以另行匯出。[操作與圖像對照](docs/research/intrinsic/README.md)

五種都使用共享邊界弧和幾何規整。已知限制：以暗色為主、靠明暗立形的畫面（如騎士樣張）和人物多、紋理多的複雜場景（如沙發女孩樣張）在插畫預設下主體會塌或讀不出來，原因和計劃見 `docs/ROADMAP.md`。

## 重點區域（框選放大）

分區、細節、規整的參數都按畫面長邊定，所以畫面裡的小臉、手、字標在全圖的尺度下會被抹平；把那一塊裁出來放大，用同一套算法再跑一遍，五官和手指就都在。重點區域把這件事接進流程：你框出想看清的地方（最多 6 個），每個框外擴一圈、放大 1.25–4 倍單獨提取，再沿看不見的接縫併回全圖。

- **工作台**：階段三面板的「重點區域」，點「框選」後在原圖上拖框；內置樣張可以按「用示例框」。
- **命令行**：`run_draw.py extract 圖片 --out scene.npz --focus x0,y0,x1,y1 [x0,y0,x1,y1 …]`，相對座標 0–1，左上在前；之後照常 `draw`。
- **程式**：`closeup.add_focus(scene, rgb, boxes, params)`（`backend/closeup.py`），之後照常 `stage3.draw(scene)`。

輸出仍是真正切開的分層色塊，沒有剪裁路徑；每個窗口的色塊自成一組（`fg-focus-1-shapes`、`fg-focus-2-shapes`…），底下由周圍的色塊墊著，挪開也不露底。想看沒放大的版本，用 `focus_level=0` 或工作台的「顯示重點區域」開關。局部沒有比全圖更接近原圖的地方不會換，整個框都沒有好處時不用，介面會說明。

每個框多約 5 秒提取和 1–3 秒繪製（4 核雲端機器），色塊多幾十個。

框要自己給：試過用膚色、細節密度等規則自動找臉，標好的 17 張臉只找到 8 張，另有 8 個框錯了地方，不足以自動套用（見 `docs/ROADMAP.md` 第 2h 節）。

## 提取與繪製兩層

階段三分成兩個入口：

- 提取（`stage3.extract`）會測量顯著度與階段二筆畫，取出色塊和邊界。`faithful` 使用率失真分區（`rd`）。四個插畫預設使用色調分離分區（`tone`），先把平滑後的圖按色階切成細塊，再合併相鄰近色；判斷相鄰兩塊是不是同一樣東西時，除了顏色還看色相、紋理、線稿和邊界（`backend/stage3/cues.py`）；剪影平塗的細塊改成沿拉開對比的顏色分區圖切（`ts_zone`，`backend/stage3/zonecut.py`）。`material` 可手動啟用固有色分區，`auto` 會在 `material` 與 `tone` 之間選擇。`partition_mode`、`rd_*`、`mt_*`、`ts_*` 等參數都屬於提取層。
- 繪製（`stage3.draw`）：按風格把畫面信息畫成 SVG，包括重繪概括（`gen_*`，`backend/stage3/redraw.py`）、剪影平塗（`cut_*`、`scheme`，`backend/stage3/cutout.py`、`scheme.py`）、配色（`palette_mode`、`pal_*`）、幾何規整（`geometry_mode`、`geo_*`、`shape_fit_tol`）、描線（`line_mode`、`line_*`、`solid_line_gate`、`line_color_mode`）和顯示開關（`show_*`）。

`stage3.illustrate` 仍然可用，等於 `draw(extract(...))`，輸出與拆分前逐位相同。同一個提取結果（scene）可以用不同的繪製參數反復重畫，不必重算提取；重畫約為完整運行的三分之一時間。`stage3.EXTRACT_KEYS` 與 `stage3.DRAW_KEYS` 列出兩層各自的參數；`draw` 收到提取層參數（包括 `preset`）會報錯。

scene 可以用 `stage3.save_scene(scene, path)` 存成單個壓縮的 `.npz` 文件，`stage3.load_scene(path)` 讀回：數組各存一項，其餘內容是一份 JSON（含 `scene_version`），不含 pickle，打開不可信的文件不會執行代碼。格式見 `backend/stage3/scene.py`。

命令行工具 `backend/run_draw.py`：

```bash
# 圖片 → 場景文件（階段一、二、提取；--stage3 可給任何階段三參數，例如 preset）
.venv/bin/python backend/run_draw.py extract d8f5338163ae2544623ba480c39f80b1.jpg --out scene.npz --stage3 preset=illustration
# 同上，另框兩處重點區域（臉、杯子）放大提取
.venv/bin/python backend/run_draw.py extract d8f5338163ae2544623ba480c39f80b1.jpg --out scene.npz --stage3 preset=illustration --focus 0.2,0.09,0.62,0.4 0.08,0.52,0.44,0.8
# 場景文件 → SVG（只收繪製層參數；--png 用獨立渲染器另出 PNG）
.venv/bin/python backend/run_draw.py draw scene.npz --out out.svg --stage3 geo_scale=0 line_mode=strokes --png out.png
# 摘要：尺寸、分區模式、各類區域和邊界的數量、筆畫數
.venv/bin/python backend/run_draw.py show scene.npz
```

## 基準與測試

三個基準腳本，圖與 SVG 寫入 `outputs/`（階段一、二各約 15–40 秒，階段三約 80 秒）：

```bash
.venv/bin/python backend/run_benchmark.py          # 階段一
.venv/bin/python backend/run_stage2_benchmark.py   # 階段二
.venv/bin/python backend/run_stage3_benchmark.py   # 階段三
```

- 階段三基準對四張內置樣張分別用 `faithful` 與 `illustration` 兩個預設各跑一次，並用 `backend/metrics` 的真實指標設固定門檻（不讀快照）：SVG 結構、色塊之間不露出托底、主體沒有塌成大塊（最大壞塊、壞像素占比）、色塊邊界召回與精確率、色塊數與錨點上限（`faithful` 色塊數 ≤ 60，`illustration` ≤ 160）、內部預覽與 SVG 一致；`illustration` 另查填色數 ≤ 23、明度檔數、假輪廓長度、線寬至多兩種、陰影邊不描線。門檻與現值的對照寫在腳本開頭。對比圖為「原圖 | faithful | illustration | ΔE 熱圖」。調試時可設 `P2V_BENCH_STAGE3='{"partition_mode":"legacy"}'` 疊加參數，確認門檻會在壞輸出上失敗。
- 耗時門檻與機器有關，默認只印警告；設 `P2V_STRICT_TIMING=1` 才會讓它們導致失敗。
- 對比圖的標題用中文；找不到中日韓字體（macOS 內置字體、WenQuanYi、Noto Sans CJK）時自動改用英文標題。

冒煙測試（約幾秒，不需要網絡）：

```bash
.venv/bin/python -m pytest
```

保真度指標（原有 4 張約 35 秒）。它用獨立渲染器柵格化導出的 SVG，量色彩保真、邊界覆蓋、筆畫連續性和複雜度，並可與存下的基線對比；各指標的含義見 [`docs/metrics/README.md`](docs/metrics/README.md)：

```bash
.venv/bin/python backend/run_metrics.py                      # 原有 4 張
.venv/bin/python backend/run_metrics.py --set all --overview   # 本分支全部 35 張，並輸出總覽圖
.venv/bin/python backend/run_metrics.py --set all --compare docs/metrics/current.json   # 與最近一次合入後的結果對比
.venv/bin/python backend/run_metrics.py --set all --stage3 preset=illustration --overview   # 用插畫預設跑全部樣張
.venv/bin/python backend/run_metrics.py --set all --stage3 preset=flat --focus --overview   # 用清單裡手標的框做重點區域
.venv/bin/python backend/run_metrics.py --set all --stage3 preset=poster --focus --overview # 概括平塗
```

## 目錄結構

```
backend/        後端與算法（flat import，backend/ 需在 sys.path 上）
  pipeline.py   階段一
  stage2.py     階段二
  stage3/       階段三
  closeup.py    重點區域：框出的幾處放大後單獨提取（併回全圖在 stage3/focus.py）
  server.py     FastAPI 服務
  run_*benchmark.py  基準腳本
  bench_common.py    基準腳本共用的字體回退與耗時門檻
  run_metrics.py     保真度指標運行腳本
  fit_cues.py        離線擬合綜合線索的權重（只在開發時用）
  run_draw.py        提取與繪製分開跑（場景文件）
  metrics/           保真度指標模塊
web/            React 工作台
tests/          pytest 冒煙測試與指標單元測試
samples/        新增樣張與樣張清單；objects/ 是粘連指標用的物體圖，figures/ 是定權重用的主角剪影
docs/           ROADMAP、指標說明與基線快照、其他文檔
outputs/        基準與上傳的輸出
PLAN.md         原作者研究日誌
```

根目錄有 4 張原始基準樣張，`samples/` 收錄後續加入的 31 張。共 35 張，其中 22 張調參、13 張留出驗收。既有測試輸入含生成圖像。上一批加入 11 張攝影與 2 張三維渲染，本批再加入 4 張彩色攝影。樣張的用途見[素材清單](samples/manifest.json)。

## 授權

程式碼採用 [MIT 授權](LICENSE)。新增攝影與三維渲染的作者、來源及各自的使用條款見[素材署名](samples/PROVENANCE.md)。

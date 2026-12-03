# Photo2Vector

把一張照片轉成分層的矢量插畫（SVG）。全程只用傳統計算機視覺、非真實感渲染（NPR）和計算幾何，**不使用任何神經網絡**（包括深度估計、分割模型）。

## 現狀

- 階段一（像素線稿）：效果良好，海灘、藍磚的輪廓乾淨連貫，騎士偏密。
- 階段二（矢量筆畫）：閉合輪廓會被切成許多短線，斷線問題明顯。
- 階段三（色塊插畫）：色塊還不夠忠實於原圖，例如騎士主體會塌成一大塊深棕。

詳細的實測數字、已知問題與接手後的執行計劃見 [`docs/ROADMAP.md`](docs/ROADMAP.md)。[`PLAN.md`](PLAN.md) 是原作者的研究日誌，保留原樣。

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

前端工作台（React + Vite + Paper.js，見 [`web/README.md`](web/README.md)）。以下 npm 命令取自 `web/package.json`，**未在雲端環境驗證**（該環境裡 `npm ci` 會卡住）：

```bash
cd web
npm ci
npm run dev      # 開發伺服器，/api 代理到 127.0.0.1:8765，需先啟動後端
npm run build    # 產出 web/dist
```

## 兩種預設

階段三有兩套成套的參數，用 `preset` 選擇（工作台界面尚未接上，目前經接口參數或指標腳本的 `--stage3 preset=...` 使用）：

- `faithful`（默認）：色塊盡量忠於照片。
- `illustration`：扁平插畫。固有色分區（漸變不切色帶、每個物體最多一塊陰影）加配色設計（色系 × 明度檔，總色數不超過 14）。

兩者都使用共享邊界弧和幾何規整。已知限制：以暗色為主、靠明暗立形的畫面（如騎士樣張）在 `illustration` 下主體會塌，原因和計劃見 `docs/ROADMAP.md`。

## 基準與測試

三個基準腳本，圖與 SVG 寫入 `outputs/`（階段一、二各約 15–40 秒，階段三約 80 秒）：

```bash
.venv/bin/python backend/run_benchmark.py          # 階段一
.venv/bin/python backend/run_stage2_benchmark.py   # 階段二
.venv/bin/python backend/run_stage3_benchmark.py   # 階段三
```

- 階段三基準對四張內置樣張分別用 `faithful` 與 `illustration` 兩個預設各跑一次，並用 `backend/metrics` 的真實指標設固定門檻（不讀快照）：SVG 結構、色塊之間不露出托底、主體沒有塌成大塊（最大壞塊、壞像素占比）、色塊邊界召回與精確率、色塊數 ≤ 60 與錨點上限、內部預覽與 SVG 一致；`illustration` 另查填色數 ≤ 16、明度檔數、假輪廓長度、線寬至多兩種、陰影邊不描線。門檻與現值的對照寫在腳本開頭。對比圖為「原圖 | faithful | illustration | ΔE 熱圖」。調試時可設 `P2V_BENCH_STAGE3='{"partition_mode":"legacy"}'` 疊加參數，確認門檻會在壞輸出上失敗。
- 耗時門檻與機器有關，默認只印警告；設 `P2V_STRICT_TIMING=1` 才會讓它們導致失敗。
- 對比圖的標題用中文；找不到中日韓字體（macOS 內置字體、WenQuanYi、Noto Sans CJK）時自動改用英文標題。

冒煙測試（約幾秒，不需要網絡）：

```bash
.venv/bin/python -m pytest
```

保真度指標（原有 4 張約 35 秒）。它用獨立渲染器柵格化導出的 SVG，量色彩保真、邊界覆蓋、筆畫連續性和複雜度，並可與存下的基線對比；各指標的含義見 [`docs/metrics/README.md`](docs/metrics/README.md)：

```bash
.venv/bin/python backend/run_metrics.py                      # 原有 4 張
.venv/bin/python backend/run_metrics.py --set all --overview   # 全部 15 張，並輸出總覽圖（約 2 分半）
.venv/bin/python backend/run_metrics.py --set all --compare docs/metrics/current.json   # 與最近一次合入後的結果對比
.venv/bin/python backend/run_metrics.py --set all --stage3 preset=illustration --overview   # 用插畫預設跑全部樣張
```

## 目錄結構

```
backend/        後端與算法（flat import，backend/ 需在 sys.path 上）
  pipeline.py   階段一
  stage2.py     階段二
  stage3/       階段三
  server.py     FastAPI 服務
  run_*benchmark.py  基準腳本
  bench_common.py    基準腳本共用的字體回退與耗時門檻
  run_metrics.py     保真度指標運行腳本
  metrics/           保真度指標模塊
web/            React 工作台
tests/          pytest 冒煙測試與指標單元測試
samples/        新增樣張與樣張清單
docs/           ROADMAP、指標說明與基線快照、其他文檔
outputs/        基準與上傳的輸出
PLAN.md         原作者研究日誌
```

根目錄的 `*.jpg` / `*.webp` 是原有的 4 張基準樣張；`samples/` 是新增的 11 張，`samples/manifest.json` 列出全部 15 張以及各自用於調參還是留出驗收。樣張裡有生成圖像，它們只是測試輸入，算法本身不含任何神經網絡。

## 授權

MIT，見 [`LICENSE`](LICENSE)。

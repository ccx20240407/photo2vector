# Photo2Vector 工作台（前端）

React 19 + Vite + TypeScript + Paper.js 做的調參工作台，用來上傳或選取樣張，逐階段查看並調整 Photo2Vector 的結果。

## 與後端的關係

前端不含算法，所有計算都通過 `/api/...` 請求後端完成（見 `src/api.ts`）。開發時 `vite.config.ts` 把 `/api` 代理到 `http://127.0.0.1:8765`，所以需要先啟動後端：

```bash
.venv/bin/python backend/server.py     # 在倉庫根目錄執行
```

## 三個階段分頁

頂部切換：

1. **① 位圖提線**：階段一，診斷圖像並提取像素線稿。分「自動」與「手動」兩種模式，手動模式可調全部參數；可選預設、可開關「自動重算」。
2. **② 矢量線稿**：階段二，把線稿擬合成矢量筆畫，提供錨點顯微鏡與前後對比（`src/stage2.tsx`）。
3. **③ 矢量插畫 · SVG**：階段三，色塊加筆畫的最終 SVG，可分別顯示背景色塊、前景色塊、筆畫（`src/stage3.tsx`）。

樣張欄可選內置樣張，也可上傳本地圖片。

## 命令

以下命令取自 `package.json`，`npm ci` 和 `npm run build` 已在雲端環境驗證通過。鎖文件裡的下載地址指向 `registry.npmmirror.com`；連不上這個鏡像站的環境（例如雲端環境）改用官方源安裝：`npm ci --replace-registry-host=always --registry=https://registry.npmjs.org/`。

```bash
npm ci
npm run dev       # 開發伺服器
npm run build     # tsc -b && vite build，產出 dist/
npm run lint      # oxlint
npm run preview   # 預覽構建結果
```

存在 `web/dist` 時，後端會直接託管它，無需另開 Vite。

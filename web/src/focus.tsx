import { useRef, useState, type CSSProperties, type PointerEvent as ReactPointerEvent } from "react"
import type { FocusBox, FocusReport } from "./types"

const MAX_BOXES = 6
const MIN_SIDE = 0.02

function clamp(value: number, min = 0, max = 1) {
  return Math.min(max, Math.max(min, value))
}

function sameBox(a: FocusBox, b: FocusBox) {
  return a.every((value, i) => value === b[i])
}

function toBox(ax: number, ay: number, bx: number, by: number): FocusBox {
  const round = (value: number) => Math.round(value * 10000) / 10000
  return [round(Math.min(ax, bx)), round(Math.min(ay, by)), round(Math.max(ax, bx)), round(Math.max(ay, by))]
}

/** 缩放时拖动的角不能越过对角到小于最小边长。 */
function keepSide(value: number, anchor: number, from: number) {
  if (Math.abs(value - anchor) >= MIN_SIDE) return value
  const side = from < anchor ? -MIN_SIDE : MIN_SIDE
  return anchor + side >= 0 && anchor + side <= 1 ? anchor + side : anchor - side
}

type Drag = {
  pointerId: number
  index: number
  mode: "new" | "move" | "resize"
  corner: number
  start: { x: number; y: number }
  origin: FocusBox
  box: FocusBox | null
}

function dragBox(drag: Drag, x: number, y: number): FocusBox | null {
  const [x0, y0, x1, y1] = drag.origin
  const dx = x - drag.start.x
  const dy = y - drag.start.y
  if (drag.mode === "new") {
    const box = toBox(drag.start.x, drag.start.y, x, y)
    return box[2] - box[0] >= MIN_SIDE && box[3] - box[1] >= MIN_SIDE ? box : null
  }
  if (drag.mode === "move") {
    const mx = clamp(dx, -x0, 1 - x1)
    const my = clamp(dy, -y0, 1 - y1)
    return toBox(x0 + mx, y0 + my, x1 + mx, y1 + my)
  }
  // 角的顺序：左上、右上、右下、左下
  const left = drag.corner === 0 || drag.corner === 3
  const top = drag.corner < 2
  const anchorX = left ? x1 : x0
  const anchorY = top ? y1 : y0
  const fromX = left ? x0 : x1
  const fromY = top ? y0 : y1
  return toBox(anchorX, anchorY, keepSide(clamp(fromX + dx), anchorX, fromX), keepSide(clamp(fromY + dy), anchorY, fromY))
}

/** 盖在原图上的画框层。坐标一律存相对值，与画布的缩放平移无关。 */
export function FocusOverlay({
  boxes,
  scale,
  onChange,
}: {
  boxes: FocusBox[]
  scale: number
  onChange: (boxes: FocusBox[]) => void
}) {
  const layerRef = useRef<HTMLDivElement>(null)
  const dragRef = useRef<Drag | null>(null)
  const [draft, setDraft] = useState<{ index: number; box: FocusBox } | null>(null)

  const point = (event: ReactPointerEvent) => {
    const rect = layerRef.current!.getBoundingClientRect()
    return { x: clamp((event.clientX - rect.left) / rect.width), y: clamp((event.clientY - rect.top) / rect.height) }
  }

  const down = (event: ReactPointerEvent) => {
    // 中键、右键留给画布平移
    if (event.button !== 0) return
    event.stopPropagation()
    event.preventDefault()
    if (dragRef.current) return
    const target = event.target as HTMLElement
    const hit = target.closest<HTMLElement>("[data-box]")
    const corner = target.dataset.corner
    const index = hit ? Number(hit.dataset.box) : boxes.length
    if (index >= MAX_BOXES) return
    const start = point(event)
    dragRef.current = {
      pointerId: event.pointerId,
      index,
      mode: corner !== undefined ? "resize" : hit ? "move" : "new",
      corner: Number(corner ?? 0),
      start,
      origin: hit ? boxes[index] : [start.x, start.y, start.x, start.y],
      box: null,
    }
    layerRef.current!.setPointerCapture(event.pointerId)
  }

  const move = (event: ReactPointerEvent) => {
    const drag = dragRef.current
    if (!drag || drag.pointerId !== event.pointerId) return
    const { x, y } = point(event)
    drag.box = dragBox(drag, x, y)
    setDraft(drag.box ? { index: drag.index, box: drag.box } : null)
  }

  const end = (event: ReactPointerEvent, commit: boolean) => {
    const drag = dragRef.current
    if (!drag || drag.pointerId !== event.pointerId) return
    dragRef.current = null
    setDraft(null)
    if (!commit || !drag.box || sameBox(drag.box, drag.origin)) return
    const next = [...boxes]
    next[drag.index] = drag.box
    onChange(next)
  }

  const shown = [...boxes]
  if (draft) shown[draft.index] = draft.box

  return (
    <div
      ref={layerRef}
      className={boxes.length >= MAX_BOXES ? "focus-layer full" : "focus-layer"}
      style={{ "--k": 1 / scale } as CSSProperties}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={(event) => end(event, true)}
      onPointerCancel={(event) => end(event, false)}
      onDoubleClick={(event) => event.stopPropagation()}
    >
      {shown.map(([x0, y0, x1, y1], index) => (
        <div
          key={index}
          data-box={index}
          className={y0 < 0.06 ? "focus-box inside" : "focus-box"}
          style={{ left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%` }}
        >
          <span className="focus-tag">
            <b>{index + 1}</b>
            <button
              type="button"
              aria-label={`删除重点框 ${index + 1}`}
              title="删除这个框"
              onPointerDown={(event) => event.stopPropagation()}
              onClick={() => onChange(boxes.filter((_, i) => i !== index))}
            >
              ×
            </button>
          </span>
          {[0, 1, 2, 3].map((corner) => (
            <i key={corner} className={`focus-handle c${corner}`} data-corner={corner} />
          ))}
        </div>
      ))}
    </div>
  )
}

function statusText(report: FocusReport | undefined) {
  if (!report) return "待计算"
  if (report.status === "used") return `放大 ${(report.zoom ?? 1).toFixed(1)} 倍 · ${report.shapes ?? 0} 块`
  if (report.status === "no_gain") return "没有更接近原图，未采用"
  if (report.status === "off") return "已隐藏"
  return "框太大或太小，未放大"
}

export interface FocusSectionProps {
  boxes: FocusBox[]
  examples: FocusBox[]
  /** 上一次成稿时发给后端的框，以及每个框的结果（同序）。 */
  sent: FocusBox[]
  reports: FocusReport[]
  drawing: boolean
  ready: boolean
  onDrawing: (on: boolean) => void
  onChange: (boxes: FocusBox[]) => void
}

export function FocusSection({
  boxes,
  examples,
  sent,
  reports,
  drawing,
  ready,
  visible,
  onDrawing,
  onChange,
  onVisible,
}: FocusSectionProps & { visible: boolean; onVisible: (visible: boolean) => void }) {
  const samples = examples.slice(0, MAX_BOXES)
  const isExample = samples.length === boxes.length && samples.every((box, i) => sameBox(box, boxes[i]))
  return (
    <section className="group">
      <h3>重点区域</h3>
      <p className="hint">
        {boxes.length >= MAX_BOXES
          ? "已经框了 6 个，删掉一个才能再框。"
          : "框出想看清的地方（脸、手、字标），放大后单独提取，再并回全图。最多 6 个。"}
      </p>
      <div className="focus-actions">
        <button type="button" className={drawing ? "pill on" : "pill"} disabled={!ready} aria-pressed={drawing} onClick={() => onDrawing(!drawing)}>
          {drawing ? "完成" : "框选"}
        </button>
        {samples.length > 0 && !isExample && (
          <button type="button" className="pill" onClick={() => onChange(samples)}>
            用示例框
          </button>
        )}
        <button type="button" className="pill" disabled={boxes.length === 0} onClick={() => onChange([])}>
          清空
        </button>
      </div>
      {boxes.length > 0 && (
        <>
          <label className="check focus-show">
            <b>显示重点区域</b>
            <input type="checkbox" checked={visible} onChange={(event) => onVisible(event.target.checked)} />
          </label>
          <ol className="focus-list">
            {boxes.map((box, index) => {
              // 按坐标找上次的结果：没动过的框保留结果，新画、挪过的显示待计算
              const report = reports[sent.findIndex((item) => sameBox(item, box))]
              return (
                <li key={index}>
                  <b>{index + 1}</b>
                  <span className={report?.status === "used" ? "used" : ""}>{statusText(report)}</span>
                  <button
                    type="button"
                    aria-label={`删除重点框 ${index + 1}`}
                    title="删除这个框"
                    onClick={() => onChange(boxes.filter((_, i) => i !== index))}
                  >
                    ×
                  </button>
                </li>
              )
            })}
          </ol>
        </>
      )}
    </section>
  )
}

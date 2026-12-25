import { forwardRef, useEffect, useImperativeHandle, useRef, useState, type ReactNode } from "react"
import paper from "paper"
import { readPalette, readStyle } from "./api"
import type {
  IllustrationShape,
  IllustrationStats,
  Stage3Control,
  Stage3Display,
  Stage3Layers,
  Stage3Meta,
  Stage3Overrides,
  Stage3Value,
  VectorAnchor,
} from "./types"
import type { MicroscopeHandle } from "./stage2"
import { FocusSection, type FocusSectionProps } from "./focus"

export const DEFAULT_STAGE3: Stage3Display = {
  show_bg_shapes: true,
  show_fg_shapes: true,
  show_strokes: true,
}

function stage3Default(control: Stage3Control, preset: string, overrides: Stage3Overrides): Stage3Value {
  const detailDefault = overrides.photo_detail === 1 ? control.photo_detail_defaults?.[preset] : undefined
  return detailDefault ?? control.defaults[preset]
}

/** 预设和照片细节档的默认值上叠加用户改动后的生效值。 */
export function stage3Value(control: Stage3Control, preset: string, overrides: Stage3Overrides): Stage3Value {
  return overrides[control.key] ?? stage3Default(control, preset, overrides)
}

/** 发给后端的阶段三参数：预设 id 加上用户真正改过的值。 */
export function stage3Request(preset: string, overrides: Stage3Overrides) {
  return { preset, ...overrides }
}

/** 线的配色是否为「不描线」，显示开关要据此隐藏笔画层。照参考图画、参考图又有描线时，后端照它描，不管预设描不描。 */
export function stage3LineColorMode(meta: Stage3Meta | null, preset: string, overrides: Stage3Overrides): string {
  if (Number(/line=([\d.]+)/.exec(String(overrides.ink_ref ?? ""))?.[1] ?? 0) > 0) return "black"
  const control = meta?.params.find((item) => item.key === "line_color_mode")
  return control ? String(stage3Value(control, preset, overrides)) : "colored"
}

export function illustrationLine(stats: IllustrationStats) {
  const kept = Math.round(stats.retained_stroke_ratio * 100)
  return `色块 ${stats.shape_count.bg + stats.shape_count.fg} · 锚点 ${stats.shape_anchors} · 实线 ${kept}% · 覆盖 ${Math.round(stats.coverage_ratio * 100)}%`
}

export function paintSvg(svg: string, params: Stage3Display, lineColorMode = "colored") {
  const strokes = params.show_strokes && lineColorMode !== "none"
  return svg
    .replace(/(<g id="fg-(?:focus|face)-\d+-shapes"[^>]*?)display="(?:inline|none)"/g, `$1display="${params.show_fg_shapes ? "inline" : "none"}"`)
    .replace(/(<g id="bg-shapes"[^>]*?)display="(?:inline|none)"/, `$1display="${params.show_bg_shapes ? "inline" : "none"}"`)
    .replace(/(<g id="fg-base-silhouettes"[^>]*?)display="(?:inline|none)"/, `$1display="${params.show_fg_shapes ? "inline" : "none"}"`)
    .replace(/(<g id="fg-detail-shapes"[^>]*?)display="(?:inline|none)"/, `$1display="${params.show_fg_shapes ? "inline" : "none"}"`)
    .replace(/(<g id="strokes-secondary"[^>]*?)display="(?:inline|none)"/, `$1display="${strokes ? "inline" : "none"}"`)
    .replace(/(<g id="strokes-primary"[^>]*?)display="(?:inline|none)"/, `$1display="${strokes ? "inline" : "none"}"`)
}

export const ShapeMicroscope = forwardRef<
  MicroscopeHandle,
  { shapes: IllustrationShape[]; width: number; height: number }
>(function ShapeMicroscope({ shapes, width, height }, ref) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const scopeRef = useRef<paper.PaperScope | null>(null)
  const anchorsRef = useRef<{ x: number; y: number; kind: string }[]>([])
  const hiRef = useRef<paper.Layer | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    canvas.width = width
    canvas.height = height
    const scope = new paper.PaperScope()
    scope.setup(canvas)
    scope.activate()
    scope.view.viewSize = new scope.Size(width, height)
    scope.project.clear()
    const anchors: { x: number; y: number; kind: string }[] = []
    for (const shape of shapes) {
      drawShape(scope, shape)
      for (const anchor of shape.anchors) {
        drawHandle(scope, anchor)
        anchors.push({ x: anchor.p[0], y: anchor.p[1], kind: anchor.kind })
      }
    }
    const highlight = new scope.Layer()
    scopeRef.current = scope
    anchorsRef.current = anchors
    hiRef.current = highlight
    scope.view.update()
    return () => {
      scope.project.clear()
      scopeRef.current = null
    }
  }, [shapes, width, height])

  useImperativeHandle(ref, () => ({
    highlight(x: number, y: number, label: HTMLElement | null) {
      const scope = scopeRef.current
      const layer = hiRef.current
      if (!scope || !layer) return
      scope.activate()
      layer.activate()
      layer.removeChildren()
      let best: { x: number; y: number; kind: string } | null = null
      let bestD = 14
      for (const anchor of anchorsRef.current) {
        const dist = Math.hypot(anchor.x - x, anchor.y - y)
        if (dist < bestD) {
          best = anchor
          bestD = dist
        }
      }
      if (!best) {
        if (label) label.textContent = "悬停色块锚点可看类型与坐标"
        scope.view.update()
        return
      }
      const ring = new scope.Path.Circle(new scope.Point(best.x, best.y), 7)
      ring.strokeColor = new scope.Color("#ffe08a")
      ring.strokeWidth = 1.2
      if (label) {
        const name = best.kind === "cusp" ? "尖角" : best.kind === "smooth" ? "平滑锚点" : "端点"
        label.textContent = `${name} · ${best.x.toFixed(1)}, ${best.y.toFixed(1)}`
      }
      scope.view.update()
    },
  }))

  return <canvas ref={canvasRef} />
})

function drawShape(scope: paper.PaperScope, shape: IllustrationShape) {
  const path = new scope.Path()
  path.fillColor = new scope.Color(shape.fill)
  path.opacity = 0.92
  path.strokeColor = new scope.Color("#14343f")
  path.strokeWidth = 0.6
  let started = false
  for (const cmd of shape.commands) {
    if (cmd.op === "M" && cmd.p) {
      path.moveTo(new scope.Point(cmd.p[0], cmd.p[1]))
      started = true
    } else if (cmd.op === "L" && cmd.p && started) {
      path.lineTo(new scope.Point(cmd.p[0], cmd.p[1]))
    } else if (cmd.op === "C" && cmd.p && cmd.h1 && cmd.h2 && started) {
      path.cubicCurveTo(
        new scope.Point(cmd.h1[0], cmd.h1[1]),
        new scope.Point(cmd.h2[0], cmd.h2[1]),
        new scope.Point(cmd.p[0], cmd.p[1]),
      )
    } else if (cmd.op === "Z") {
      path.closePath()
    }
  }
}

function drawHandle(scope: paper.PaperScope, anchor: VectorAnchor) {
  const point = new scope.Point(anchor.p[0], anchor.p[1])
  const arm = (tip?: [number, number]) => {
    if (!tip) return
    const end = new scope.Point(tip[0], tip[1])
    const line = new scope.Path.Line(point, end)
    line.strokeColor = new scope.Color("#7ee7ff")
    line.strokeWidth = 0.7
    const knob = new scope.Path.Circle(end, 1.6)
    knob.fillColor = new scope.Color("#bff6ff")
  }
  if (anchor.kind !== "endpoint") {
    arm(anchor.h_in)
    arm(anchor.h_out)
  }
  if (anchor.kind === "cusp") {
    const box = new scope.Path.Rectangle(new scope.Rectangle(point.x - 2.4, point.y - 2.4, 4.8, 4.8))
    box.fillColor = new scope.Color("#ffb347")
    return
  }
  const dot = new scope.Path.Circle(point, 2.2)
  dot.fillColor = new scope.Color(anchor.kind === "smooth" ? "#3ee0ff" : "#e7edf2")
}

function layersLine(layers: Stage3Layers | null, pending: boolean) {
  if (pending) return "计算中…"
  if (!layers) return "尚未计算"
  const seconds = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`)
  const focus = layers.focus.ran ? ` · 重点区域 ${seconds(layers.focus.ms)}` : ""
  if (layers.extract.ran) return `重新提取 ${seconds(layers.extract.ms)}${focus} · 绘制 ${seconds(layers.draw.ms)}`
  if (focus) return `沿用上次提取${focus} · 绘制 ${seconds(layers.draw.ms)}`
  return `仅重画 ${seconds(layers.draw.ms)}（沿用上次提取）`
}

function sameValue(a: Stage3Value, b: Stage3Value) {
  return typeof a === "number" && typeof b === "number" ? Math.abs(a - b) < 1e-9 : a === b
}

export function Stage3Panel({
  meta,
  preset,
  overrides,
  layers,
  pending,
  palette,
  stats,
  focus,
  notes,
  onPreset,
  onOverride,
  onReset,
  onBack,
}: {
  meta: Stage3Meta | null
  preset: string
  overrides: Stage3Overrides
  layers: Stage3Layers | null
  pending: boolean
  palette: { hex: string; ratio: number }[]
  stats: IllustrationStats | null
  focus: FocusSectionProps
  /** 靠模型的开关（先认东西再画、自动画脸）这次怎么样，各一句话；没开的不在里面。 */
  notes: string[]
  onPreset: (id: string) => void
  onOverride: (key: string, value: Stage3Value | undefined) => void
  onReset: () => void
  onBack: () => void
}) {
  if (!meta) {
    return (
      <section className="group">
        <h3>矢量插画成稿</h3>
        <p className="hint">没有取到阶段三的参数说明，请检查后端是否是最新版本。</p>
      </section>
    )
  }
  const current = meta.presets.find((item) => item.id === preset)
  const effective = (key: string) => {
    if (key === "preset") return preset
    const control = meta.params.find((item) => item.key === key)
    return control ? stage3Value(control, preset, overrides) : undefined
  }
  const active = (control: Stage3Control) =>
    Object.entries(control.requires).every(
      ([key, allowed]) => allowed.includes(effective(key) as Stage3Value) || (allowed.includes("*") && Boolean(effective(key))),
    )
  const set = (control: Stage3Control, value: Stage3Value) =>
    onOverride(control.key, sameValue(value, stage3Default(control, preset, overrides)) ? undefined : value)
  const render = (control: Stage3Control) => (
    <Control
      key={control.key}
      control={control}
      value={stage3Value(control, preset, overrides)}
      changed={control.key in overrides}
      onChange={(value) => set(control, value)}
      onReset={() => onOverride(control.key, undefined)}
    />
  )
  const shown = meta.params.filter(active)
  const main = (layer: "extract" | "draw") => shown.filter((item) => item.layer === layer && !item.advanced)
  const advanced = shown.filter((item) => item.advanced)
  const changedCount = Object.keys(overrides).length
  return (
    <>
      <section className="group">
        <h3>矢量插画成稿</h3>
        <div className="s3-presets" role="group" aria-label="风格预设">
          {meta.presets.map((item) => (
            <button
              key={item.id}
              type="button"
              className={item.id === preset ? "pill on" : "pill"}
              title={item.description}
              onClick={() => onPreset(item.id)}
            >
              {item.name}
            </button>
          ))}
        </div>
        {current && <p className="hint">{current.description}</p>}
        <p className={pending ? "s3-status busy" : "s3-status"} aria-live="polite">
          {layersLine(layers, pending)}
        </p>
        {!pending && notes.map((note) => <p className="hint" key={note}>{note}</p>)}
        <div className="palette-row" title="当前插画调色盘">
          {palette.length === 0 && <span className="hint">色卡会在成稿完成后出现</span>}
          {palette.map((swatch) => (
            <i
              key={`${swatch.hex}-${swatch.ratio}`}
              className="palette-chip"
              style={{ background: swatch.hex }}
              title={`${swatch.hex} · ${Math.round(swatch.ratio * 100)}%`}
            />
          ))}
        </div>
      </section>
      <FocusSection
        {...focus}
        visible={overrides.focus_level !== 0}
        onVisible={(visible) => onOverride("focus_level", visible ? undefined : 0)}
      />
      <section className="group">
        <h3>提取（较慢）</h3>
        <p className="hint">改动这里会重新提取区域，需要几秒。</p>
        {main("extract").map(render)}
      </section>
      <section className="group">
        <h3>绘制（即时重画）</h3>
        <p className="hint">只重画，沿用上次的提取结果。图层开关只改显示，不重新计算。</p>
        {main("draw").map(render)}
      </section>
      {advanced.length > 0 && (
        <details className="group s3-advanced">
          <summary>高级</summary>
          {advanced.map((control) => (
            <div key={control.key}>
              {render(control)}
              <span className="layer-tag">{control.layer === "extract" ? "提取" : "绘制"}</span>
            </div>
          ))}
        </details>
      )}
      <button className="back-stage" type="button" disabled={changedCount === 0} onClick={onReset}>
        恢复预设默认{changedCount > 0 ? `（已改 ${changedCount} 项）` : ""}
      </button>
      {stats && (
        <p className="stats">
          背景块 {stats.shape_count.bg} · 主体块 {stats.shape_count.fg} · 保留实线 {stats.stroke_paths} · 主线{" "}
          {stats.primary_strokes}
        </p>
      )}
      <button className="back-stage" type="button" onClick={onBack}>
        返回阶段二微调线稿
      </button>
    </>
  )
}

function Control({
  control,
  value,
  changed,
  onChange,
  onReset,
}: {
  control: Stage3Control
  value: Stage3Value
  changed: boolean
  onChange: (value: Stage3Value) => void
  onReset: () => void
}) {
  const label = (
    <b>
      {control.label}
      {changed && (
        <button type="button" className="s3-reset" title="恢复这一项的当前默认值" onClick={onReset}>
          ↺
        </button>
      )}
    </b>
  )
  if (control.kind === "toggle") {
    return (
      <label className={changed ? "field changed" : "field"} title={control.hint}>
        <span className="field-top">
          {label}
          <input type="checkbox" checked={value === 1} onChange={(event) => onChange(event.target.checked ? 1 : 0)} />
        </span>
        {control.missing && <span className="hint s3-missing">{control.missing}</span>}
      </label>
    )
  }
  if (control.kind === "palette" || control.kind === "style") {
    return (
      <ReferencePalette
        label={label}
        hint={control.hint}
        changed={changed}
        read={control.kind === "style" ? readStyle : readPalette}
        value={String(value)}
        onChange={onChange}
      />
    )
  }
  if (control.kind === "choice") {
    return (
      <label className={changed ? "field changed" : "field"} title={control.hint}>
        <span className="field-top">{label}</span>
        <select value={String(value)} onChange={(event) => onChange(event.target.value)}>
          {(control.choices ?? []).map((choice) => (
            <option key={choice.value} value={choice.value}>
              {choice.label}
            </option>
          ))}
        </select>
      </label>
    )
  }
  return (
    <Range
      label={label}
      changed={changed}
      hint={control.hint}
      min={control.min ?? 0}
      max={control.max ?? 1}
      step={control.step ?? 0.01}
      log={control.scale === "log"}
      value={Number(value)}
      onChange={onChange}
    />
  )
}

/** 参考图的画法里除了颜色还量了什么，写成一句话；只有颜色时为空。 */
function styleNote(value: string): string {
  const straight = /straight=([\d.]+)/.exec(value)
  const line = /line=([\d.]+)/.exec(value)
  if (!straight || !line) return ""
  return `长直边占 ${Math.round(Number(straight[1]) * 100)}%，${Number(line[1]) > 0 ? "有描线" : "不描线"}`
}

/** 参考图：选一张图，量出它的几种颜色（和画法）。图片只送去量，不保存。 */
function ReferencePalette({
  label,
  hint,
  changed,
  read,
  value,
  onChange,
}: {
  label: ReactNode
  hint: string
  changed: boolean
  read: (file: File) => Promise<string>
  value: string
  onChange: (value: Stage3Value) => void
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const colors: string[] = value.match(/#[0-9a-f]{6}/gi) ?? []
  const note = styleNote(value)
  const pick = async (file: File | undefined) => {
    if (!file) return
    setBusy(true)
    setError("")
    try {
      onChange(await read(file))
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "没有量出来")
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className={changed ? "field changed" : "field"} title={hint}>
      <span className="field-top">
        {label}
        <span className="s3-ref-actions">
          <label className="s3-ref-pick">
            {busy ? "正在量…" : colors.length > 0 ? "换一张" : "选参考图"}
            <input
              type="file"
              accept="image/*"
              disabled={busy}
              onChange={(event) => {
                void pick(event.target.files?.[0])
                event.target.value = ""
              }}
            />
          </label>
          {colors.length > 0 && (
            <button type="button" className="s3-ref-pick" onClick={() => onChange("")}>
              不用
            </button>
          )}
        </span>
      </span>
      {colors.length > 0 && (
        <span className="palette-row s3-ref-colors">
          {colors.map((color) => (
            <i key={color} className="palette-chip" style={{ background: color }} title={color} />
          ))}
        </span>
      )}
      {note && <p className="hint">{note}</p>}
      {error && <p className="hint s3-ref-error">{error}</p>}
    </div>
  )
}

function Range({
  label,
  changed,
  hint,
  min,
  max,
  step,
  log,
  value,
  onChange,
}: {
  label: ReactNode
  changed: boolean
  hint: string
  min: number
  max: number
  step: number
  log: boolean
  value: number
  onChange: (value: number) => void
}) {
  const decimals = (String(step).split(".")[1] ?? "").length
  const text = log ? Number(value.toPrecision(3)).toString() : value.toFixed(decimals)
  // 对数刻度：滑块位置 0–1000 对应 min…max 的对数
  const position = log ? (Math.log(value / min) / Math.log(max / min)) * 1000 : value
  return (
    <label className={changed ? "field changed" : "field"} title={hint}>
      <span className="field-top">
        {label}
        <span className="val">{text}</span>
      </span>
      <input
        type="range"
        min={log ? 0 : min}
        max={log ? 1000 : max}
        step={log ? 10 : step}
        value={Math.min(Math.max(position, log ? 0 : min), log ? 1000 : max)}
        onChange={(event) => {
          const raw = Number(event.target.value)
          onChange(log ? Number((min * Math.pow(max / min, raw / 1000)).toPrecision(3)) : raw)
        }}
      />
    </label>
  )
}

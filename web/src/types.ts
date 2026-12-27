export type TextureMethod = "none" | "bilateral" | "rgf" | "l0" | "rtv"
export type ExtractMode = "ps_dodge" | "ridge" | "fdog" | "hybrid"
export type ThresholdMode = "hysteresis" | "hard" | "soft"
export type ViewMode = "final" | "matrix" | "color" | "wipe" | "overlay" | "wtex"
export type InkTint = "black" | "magenta" | "cyan"
export type WipeSource = "original" | "single" | "ps"
export type BandBlendMode = "weighted_max" | "soft_sum" | "single"
export type BandInk = "gated" | "raw"

export interface Phase1Params {
  texture_method: TextureMethod
  texture_scale: number
  chroma_weight: number
  sigma_g: number
  sigma_norm: number
  quietness: number
  contrast_norm: number
  extract_mode: ExtractMode
  line_width: number
  coh_power: number
  ao_suppression: number
  flow_coherence: number
  fdog_sigma: number
  fdog_rho: number
  fdog_eps: number
  fdog_phi: number
  eta: number
  etf_iters: number
  etf_radius: number
  threshold_mode: ThresholdMode
  thresh_low: number
  thresh_high: number
  min_component_size: number
  min_span: number
  thin_1px: boolean
  max_side: number
  spatial_adaptive: boolean
  spatial_strength: number
  band_blend_mode: BandBlendMode
  shadow_weight: number
  mid_weight: number
  highlight_weight: number
  shadow_push: number
  highlight_pull: number
}

export interface Sample {
  id: string
  filename: string
  short: string
  title: string
  scene: string
  scene_preset: string | null
  width: number
  height: number
  builtin: boolean
  thumb_url: string
  image_url: string
  /** 示例重点框；上传的图为空。 */
  focus: FocusBox[]
}

export interface Preset {
  id: string
  label: string
  badge: string
  description: string
  params: Phase1Params
}

export interface DiagnosisScores {
  periodicity: number
  roughness: number
  hdr_unevenness: number
  soft_ao: number
  chroma_edge: number
  noise_sigma: number
  diagnose_ms: number
}

export interface Diagnosis {
  strategy_label: string
  strategy_badge: string
  reasons: string[]
  scores: DiagnosisScores
  diagnose_ms: number
  texture_method: string
}

export interface ExtractImages {
  original: string
  smoothed: string
  energy: string
  soft_ink: string
  final_line: string
  final_rgba: string
  w_tex: string
  single_line?: string
  shadow_exposure?: string
  mid_exposure?: string
  highlight_exposure?: string
  shadow_line?: string
  mid_line?: string
  highlight_line?: string
  shadow_raw_line?: string
  mid_raw_line?: string
  highlight_raw_line?: string
  color_bands?: string
}

export type StageMode = 1 | 2 | 3
export type Stage3View = "svg" | "wipe" | "quad" | "micro"
export type Stage2View = "svg" | "micro" | "wipe" | "overlay"
export type RenderStyle = "center" | "taper"
export type AnchorKind = "endpoint" | "smooth" | "cusp"

export interface Stage2Params {
  fit_tol: number
  line_snap_scale: number
  gap_max_px: number
  detail_keep: number
  min_stroke_len: number
  stroke_scale: number
  cusp_angle_deg: number
  max_turn_deg: number
  highlight_collapse: boolean
  render_style: RenderStyle
  show_secondary: boolean
}

export interface VectorCommand {
  op: "M" | "L" | "C" | "Z"
  p?: [number, number]
  h1?: [number, number]
  h2?: [number, number]
}

export interface VectorAnchor {
  p: [number, number]
  kind: AnchorKind
  h_in?: [number, number]
  h_out?: [number, number]
}

export interface WeldBridge {
  p0: [number, number]
  h1: [number, number]
  h2: [number, number]
  p1: [number, number]
  kind?: string
}

export interface VectorPath {
  id: number
  tier: "primary" | "secondary"
  score: number
  stroke_width: number
  closed: boolean
  commands: VectorCommand[]
  anchors: VectorAnchor[]
  welded_bridges: WeldBridge[]
  width_profile?: number[]
}

export interface VectorStats {
  total_paths: number
  primary_paths: number
  secondary_paths: number
  total_anchors: number
  cusp_anchors: number
  smooth_anchors: number
  avg_anchors_per_path: number
  line_segments: number
  cubic_segments: number
  straight_ratio: number
  welded_count: number
  collapsed_double_lines: number
  stage2_ms: number
}

export interface VectorizeResult {
  image_id: string
  svg_text: string
  svg_url: string
  filename: string
  vector_data: { width: number; height: number; paths: VectorPath[] }
  vector_stats: VectorStats
  timings_ms: { stage2: number; phase1: number }
  cache: { phase1: boolean }
  params: Stage2Params
}

/** 阶段三的显示开关：只改显示，不重新计算。 */
export interface Stage3Display {
  show_bg_shapes: boolean
  show_fg_shapes: boolean
  show_strokes: boolean
}

export type Stage3Value = number | string | boolean
export type Stage3Overrides = Record<string, Stage3Value>

export interface Stage3PresetInfo {
  id: string
  name: string
  description: string
  params: Record<string, Stage3Value>
}

export interface Stage3Control {
  key: string
  label: string
  hint: string
  /** 靠模型的开关：缺什么、怎么装；能用时为空。 */
  missing?: string
  /** palette：几种参考色，值是逗号隔开的十六进制；style：参考图的画法，值是后端量好的一行字。空串 = 不用 */
  kind: "range" | "choice" | "toggle" | "palette" | "style"
  layer: "extract" | "draw"
  advanced: boolean
  requires: Record<string, Stage3Value[]>
  defaults: Record<string, Stage3Value>
  photo_detail_defaults?: Record<string, Stage3Value>
  min?: number
  max?: number
  step?: number
  scale?: "linear" | "log"
  choices?: { value: string; label: string }[]
}

export interface Stage3Meta {
  default_preset: string
  presets: Stage3PresetInfo[]
  params: Stage3Control[]
}

/** 重点区域框：相对坐标 x0, y0, x1, y1（0..1，左上在前）。 */
export type FocusBox = [number, number, number, number]

export interface FocusReport {
  status: "used" | "no_gain" | "skipped" | "off"
  zoom?: number
  shapes?: number
  gain?: number
}

/** 自动画脸的结果；said 是给人看的一句话，没开时为空。 */
export interface FacesReport {
  status: "off" | "used" | "unavailable"
  said: string
  found?: number
  drawn?: number
}

export interface Stage3Layers {
  extract: { ran: boolean; ms: number }
  focus: { ran: boolean; ms: number; windows: number }
  draw: { ran: boolean; ms: number }
}

export interface PaletteSwatch {
  hex: string
  ratio: number
}

export interface IllustrationStats {
  shape_count: { bg: number; fg: number; focus?: number; faces?: number }
  palette_hex: string[]
  shape_anchors: number
  stroke_paths: number
  retained_stroke_ratio: number
  coverage_ratio: number
  shape_coverage?: number
  stage3_ms: number
  primary_strokes: number
  secondary_strokes: number
}

export interface IllustrationShape {
  id: number
  region: number
  group: "bg" | "base" | "detail"
  fill: string
  z: number
  commands: VectorCommand[]
  anchors: VectorAnchor[]
}

export interface IllustrationResult {
  image_id: string
  svg_text: string
  svg_url: string
  filename: string
  images: {
    p0_flat: string
    l0_layout: string
    l1_parts: string
    l2_final: string
    saliency_map?: string
    flat_regions?: string
    routed_strokes?: string
  }
  palette: PaletteSwatch[]
  illustration_stats: IllustrationStats
  shapes: IllustrationShape[]
  size: { width: number; height: number }
  timings_ms: { stage3: number; stage2: number; phase1: number; extract: number; draw: number }
  cache: { phase1: boolean; scene: boolean; saliency?: boolean; routing?: boolean; regions?: boolean; geometry?: boolean }
  layers: Stage3Layers
  params: Record<string, Stage3Value>
  /** 与请求里的 focus 同序。 */
  focus: FocusReport[]
  faces: FacesReport
  /** 先认东西再画：off / used / unavailable；said 是一句话版本，没开时为空。 */
  sketch?: { status: string; said: string; things?: number; reason?: string }
  /** 自动放大脸和字：同上；windows 是放大了几处。 */
  zoom?: { status: string; said: string; faces?: number; texts?: string[]; windows?: number; reason?: string }
}

export interface ExtractResult {
  image_id: string
  timings_ms: {
    texture: number
    tensor: number
    extract: number
    post: number
    total: number
    diagnose?: number
    bands?: number
    compose?: number
  }
  cache: {
    texture: boolean
    tensor: boolean
    soft_ink: boolean
    bands?: boolean
  }
  stats: {
    width: number
    height: number
    components: number
    line_ratio: number
    soft_p50: number
    soft_p99: number
  }
  params: Phase1Params
  diagnosis?: Diagnosis
  images: ExtractImages
}

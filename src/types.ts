export interface ToolchainInfo {
  valid: boolean;
  canProcessData: boolean;
  toolsDir: string;
  brushPath: string | null;
  ffmpegPath: string | null;
  colmapPath: string | null;
}

export interface AppPaths {
  installDir: string;
  toolsDir: string;
  projectsDir: string;
}

export interface StudioProjectSummary {
  name: string;
  projectDir: string;
  projectType: string;
  description: string;
  createdAt: string;
  updatedAt: string;
  batchCount: number;
  keepImageCount: number;
  hasColmap: boolean;
  modelCount: number;
  latestPly: string | null;
}

export interface AssetBatch {
  id: string;
  name: string;
  sourceType: "video" | "images";
  importMode: "copy" | "move" | "reference";
  sourcePath: string;
  localPath: string;
  extractedDir: string | null;
  itemCount: number;
  keepCount: number;
  createdAt: string;
}

export interface MediaItem {
  id: number;
  batchId: string;
  filePath: string;
  fileName: string;
  status: "keep" | "excluded" | "blur" | "duplicate";
  createdAt: string;
}

export interface ReconRun {
  id: string;
  stage: string;
  status: string;
  imageCount: number;
  outputDir: string;
  createdAt: string;
}

export interface ModelVersion {
  id: string;
  name: string;
  engine: string;
  runDir: string;
  plyPath: string;
  totalSteps: number;
  finalLoss: number | null;
  createdAt: string;
}

export interface ProjectDetail {
  summary: StudioProjectSummary;
  colmapDir: string;
  exportsDir: string;
  batches: AssetBatch[];
  reconRuns: ReconRun[];
  modelVersions: ModelVersion[];
}

export type WorkspaceModule =
  | "overview"
  | "assets"
  | "colmap"
  | "train"
  | "scene"
  | "process"
  | "export";

export interface ProcessLogPayload {
  stage: string;
  stream: "stdout" | "stderr" | "system";
  line: string;
}

export interface TrainSnapshotPayload {
  plyPath: string;
  fileName: string;
  fileSizeBytes: number;
}

export interface TrainProgressPayload {
  step: number;
  totalSteps: number;
  percent: number;
  loss: number | null;
  psnr: number | null;
  iterMs: number | null;
  speed: string | null;
  eta: string | null;
  rawLine: string;
}

export interface ToolsProgressPayload {
  tool: string;
  phase: "downloading" | "extracting" | "done" | string;
  percent: number;
  downloadedMb: number;
  totalMb: number | null;
}

export interface ProcessStatusPayload {
  stage: string;
  status: "running" | "completed" | "failed" | "cancelled";
  exitCode: number | null;
  message: string;
  outputArtifact: string | null;
}

export interface PlyBounds {
  vertexCount: number;
  format: string;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
}

export interface HistBucket {
  label: string;
  minVal: number;
  maxVal: number;
  count: number;
}

export interface PlyStats {
  vertexCount: number;
  fileSizeBytes: number;
  format: string;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
  centroid: [number, number, number];
  avgRadius: number;
  stdRadius: number;
  hasOpacity: boolean;
  hasScale: boolean;
  hasRotation: boolean;
  propertyNames: string[];
  minOpacityProb: number;
  maxOpacityProb: number;
  meanOpacityProb: number;
  opacityHist: HistBucket[];
  minScaleExp: number;
  maxScaleExp: number;
  p95ScaleExp: number;
  p99ScaleExp: number;
  scaleHist: HistBucket[];
}

export interface CropBox {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
}

export interface PlyTransform {
  translate: [number, number, number];
  rotateDeg: [number, number, number];
  scale: number;
}

export interface MarqueeStep {
  kind: "rect" | "invert";
  clipMatrix?: number[];
  ndcMin?: [number, number];
  ndcMax?: [number, number];
  op?: "replace" | "add" | "subtract";
}

export interface MarqueeDeleteAction {
  steps: MarqueeStep[];
  deleteUnselected?: boolean;
}

export interface ProcessPlyRequest {
  inputPath: string;
  outputPath?: string | null;
  projectDir?: string | null;
  registerVersion: boolean;
  versionName?: string | null;
  cropBox?: CropBox | null;
  minOpacityProb?: number | null;
  minScaleExp?: number | null;
  maxScaleExp?: number | null;
  maxOutlierSigma?: number | null;
  transform?: PlyTransform | null;
  marqueeOps?: MarqueeDeleteAction[] | null;
}

export interface ProcessPlyResult {
  originalCount: number;
  keptCount: number;
  removedByBounds: number;
  removedByOpacity: number;
  removedByScale: number;
  removedByOutlier: number;
  removedByMarquee: number;
  outputPath: string;
  fileSizeBytes: number;
}

export interface ProcessPlyResponse {
  result: ProcessPlyResult;
  registeredVersion: ModelVersion | null;
}

export interface CropResult {
  originalCount: number;
  keptCount: number;
  outputPath: string;
}

export interface MetricPoint {
  step: number;
  loss: number | null;
  psnr: number | null;
  iterMs: number | null;
}

export interface ColmapCameraPose {
  imageId: number;
  name: string;
  position: [number, number, number];
  quaternion: [number, number, number, number];
  aspect: number;
  fovY: number;
}

export interface ColmapSparseSnapshot {
  stage: "snapshot" | "final" | string;
  snapshotId: string;
  registeredImages: number;
  totalImages: number;
  pointCount: number;
  meanReprojError: number;
  cameras: ColmapCameraPose[];
  positions: number[];
  colors: number[];
}

export interface ColmapProgressPayload {
  phase: "feature_extraction" | "feature_matching" | "mapper" | "done" | string;
  phaseLabel: string;
  phasePercent: number;
  overallPercent: number;
  processed: number;
  total: number;
  registeredImages: number;
  elapsedSecs: number;
}

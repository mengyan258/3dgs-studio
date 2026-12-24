export interface ModelInitialView {
  position: [number, number, number];
  target: [number, number, number];
  up: [number, number, number];
  fov: number;
  zoom: number;
  coordMode: "y-up" | "y-down" | "z-up";
  flipX180: boolean;
}

export interface ToolsConfig {
  pythonPath: string | null;
  vggtRepoPath: string | null;
  vggtCheckpointPath: string | null;
  vggtCheckpointSha256: string | null;
  sam2CheckpointPath: string | null;
  sam2CheckpointSha256: string | null;
  aiCacheDir: string | null;
  aiPackUrl?: string | null;
  aiPackSha256?: string | null;
  customToolsDir?: string | null;
}

export interface ToolchainInfo {
  valid: boolean;
  canProcessData: boolean;
  platform?: string;
  toolsDir: string;
  writableToolsDir?: string;
  nativeEngineCompiled?: boolean;
  nativeBrushVersion?: string;
  nativeBrushCommit?: string;
  nativeCubeclCommit?: string;
  ffmpegPath: string | null;
  ffmpegSource?: string | null;
  colmapPath: string | null;
  colmapSource?: string | null;
  colmapGpu?: {
    allowed: boolean;
    message: string;
    recommendedDownload: { variant: string; version: string; cudaVersion: string | null } | null;
  } | null;
  pythonPath: string | null;
  aiCacheDir: string;
}

export interface GpuProbeInfo {
  nvidiaSmiOk: boolean;
  gpuName: string | null;
  driverVersion: string | null;
  vramTotalMb: number | null;
  vramFreeMb: number | null;
  platformSupportedForVggt: boolean;
}

export interface AiEnvReport {
  checkedAt: string;
  pythonPath: string | null;
  pythonVersion: string | null;
  pythonSource: string;
  aiCacheDir: string;
  gpu: GpuProbeInfo;
  pytorchVersion: string | null;
  cudaAvailable: boolean;
  cudaVersion: string | null;
  vggtAvailable: boolean;
  vggtVersion: string | null;
  vggtCommit: string | null;
  vggtImportError: string | null;
  pycolmapVersion: string | null;
  lightglueAvailable: boolean;
  vggtCheckpointPath: string | null;
  vggtCheckpointExists: boolean;
  vggtLicenseNote: string | null;
  sam2Available: boolean;
  sam2Version: string | null;
  sam2Commit: string | null;
  sam2ImportError: string | null;
  sam2CheckpointPath: string | null;
  sam2CheckpointExists: boolean;
  vggtReady: boolean;
  mast3rReady: boolean;
  sam2Ready: boolean;
  recommendedMaxFrames: number;
  diagnostics: string[];
}

export interface AppPaths {
  installDir: string;
  toolsDir: string;
  projectsDir: string;
  logsDir: string;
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
  hasGeometry: boolean;
  activeGeometryRunId: string | null;
  activeMaskSetId: string | null;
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

export interface AssetImportProgress {
  phase: "scanning" | "importing" | "saving" | "completed";
  processedFiles: number;
  totalFiles: number | null;
  currentFile: string | null;
}

export type CaptureSessionDisposition =
  | "new"
  | "duplicate"
  | "conflict"
  | "deletedEarlier";

export interface CaptureSessionPlan {
  sessionId: string;
  disposition: CaptureSessionDisposition;
  frameCount: number;
  fileBytes: number;
  batchId: string | null;
}

export interface CaptureImportPlan {
  fingerprint: string;
  projectId: string;
  projectName: string;
  packageId: string;
  packageBytes: number;
  sessionCount: number;
  frameCount: number;
  newSessionCount: number;
  duplicateSessionCount: number;
  conflictSessionCount: number;
  deletedSessionCount: number;
  newBytes: number;
  availableBytes: number | null;
  sessions: CaptureSessionPlan[];
}

export type CaptureImportPhase =
  | "checking"
  | "copying"
  | "registering"
  | "completed";

export interface CaptureImportProgressEvent {
  operationId: string;
  projectDir: string;
  mode: "plan" | "import";
  phase: CaptureImportPhase;
  processedFiles: number;
  totalFiles: number | null;
  currentFile: string | null;
}

export interface CaptureSkippedSession {
  sessionId: string;
  batchId: string;
}

export interface CaptureImportResult {
  importId: string;
  batches: AssetBatch[];
  skipped: CaptureSkippedSession[];
  frameCount: number;
  writtenBytes: number;
}

export interface CaptureSessionInfo {
  batchId: string;
  importId: string;
  sessionId: string;
  projectId: string;
  projectName: string;
  packageId: string;
  importedAt: string;
}

export interface MediaItem {
  id: number;
  batchId: string;
  filePath: string;
  fileName: string;
  status: "keep" | "excluded" | "blur" | "duplicate";
  frameIndex: number | null;
  timestampSecs: number | null;
  width: number | null;
  height: number | null;
  sharpnessScore: number | null;
  dhash: string | null;
  qualityNote: string | null;
  createdAt: string;
}

export interface MediaQualitySummary {
  batchId: string;
  analyzedCount: number;
  blurCount: number;
  duplicateCount: number;
  lowTextureWarningCount: number;
  sharpnessThreshold: number;
}

export interface KeyframeCandidate {
  mediaId: number;
  batchId: string;
  fileName: string;
  filePath: string;
  frameIndex: number | null;
  timestampSecs: number | null;
  sharpnessScore: number | null;
  lowTextureWarning: boolean;
  reason: string;
}

export interface GeometryQualityReport {
  schemaVersion: number;
  runId: string;
  engine: string;
  usedBa: boolean;
  scaleStatus: string;
  registeredImages: number;
  totalInputImages: number;
  coverageRatio: number;
  pointCount: number;
  meanReprojError: number | null;
  reprojErrorAvailable: boolean;
  reprojErrorSource: string;
  elapsedSecs: number;
  peakVramMb: number | null;
  trajectoryWarnings: string[];
  validationStatus: string;
}

export interface ReconRun {
  id: string;
  engine: "colmap" | "vggt" | string;
  stage: string;
  status: "running" | "completed" | "failed" | "cancelled" | "interrupted" | string;
  imageCount: number;
  registeredImages: number;
  pointCount: number;
  outputDir: string;
  configJson: string | null;
  inputHash: string | null;
  artifactPath: string | null;
  qualityJson: string | null;
  isLegacy: boolean;
  createdAt: string;
  updatedAt: string | null;
}

export type RegistrationStatus = "registered" | "other_model" | "unregistered" | "not_extracted" | "not_in_run";

export interface GeometryImageRegistration {
  mediaId: number;
  batchId: string;
  originalFileName: string;
  datasetFileName: string;
  previewPath: string;
  status: RegistrationStatus;
  modelIds: string[];
}

export interface GeometryRegistrationReport {
  runId: string;
  mainModelId: string;
  totalImages: number;
  registeredCount: number;
  otherModelCount: number;
  unregisteredCount: number;
  notExtractedCount: number;
  canContinue: boolean;
  continuationHint: string | null;
  warnings: string[];
  images: GeometryImageRegistration[];
}

export interface InputManifestImage {
  mediaId: number;
  batchId: string;
  originalFileName: string;
  datasetFileName: string;
  datasetStem: string;
  sourcePath: string;
  frameIndex: number | null;
  timestampSecs: number | null;
  width: number;
  height: number;
  sha256: string;
  sharpnessScore: number | null;
  dhash: string | null;
}

export interface MaskSet {
  id: string;
  name: string;
  sourceType: string;
  geometryRunId: string | null;
  invertPolarity: boolean;
  maskDir: string;
  manifestPath: string;
  manifestHash: string;
  coveredCount: number;
  totalCount: number;
  toolInfoJson: string | null;
  createdAt: string;
}

export interface MaskEntry {
  mediaId: number | null;
  batchId: string | null;
  originalFileName: string | null;
  datasetFileName: string;
  datasetStem: string;
  imagePath: string;
  maskPath: string | null;
  width: number;
  height: number;
  maskWidth: number | null;
  maskHeight: number | null;
  sha256: string | null;
  sourceTag: string;
}

export interface MaskSetManifest {
  schemaVersion: number;
  maskSetId: string;
  name: string;
  sourceType: string;
  geometryRunId: string | null;
  invertPolarity: boolean;
  entries: MaskEntry[];
  unmatchedSourceFiles: string[];
  createdAt: string;
}

export interface MaskCoverageReport {
  maskSetId: string;
  totalImages: number;
  coveredImages: number;
  missingStems: string[];
  complete: boolean;
}

export interface Sam2PreviewResult {
  maskPngPath: string;
  score: number;
  foregroundPixels: number;
  width: number;
  height: number;
}

export interface ModelVersion {
  id: string;
  name: string;
  engine: string;
  runDir: string;
  plyPath: string;
  totalSteps: number;
  finalLoss: number | null;
  geometryRunId: string | null;
  maskSetId: string | null;
  datasetSummaryJson: string | null;
  toolVersionsJson: string | null;
  createdAt: string;
}

export interface ProjectDetail {
  summary: StudioProjectSummary;
  colmapDir: string;
  exportsDir: string;
  activeGeometryRunId: string | null;
  activeMaskSetId: string | null;
  batches: AssetBatch[];
  reconRuns: ReconRun[];
  maskSets: MaskSet[];
  modelVersions: ModelVersion[];
}

export type WorkspaceModule =
  | "overview"
  | "assets"
  | "colmap"
  | "masks"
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
  projectDir?: string;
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
  projectDir?: string | null;
  runId?: string | null;
  engine?: string | null;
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
  runId: string | null;
  projectDir: string | null;
  engine: string | null;
  registeredImages: number;
  totalImages: number;
  pointCount: number;
  meanReprojError: number;
  reprojErrorAvailable: boolean;
  reprojErrorSource: string;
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

export interface GeometryProgressPayload {
  projectId: string;
  runId: string;
  engine: "colmap" | "vggt" | string;
  phase: string;
  phaseLabel: string;
  phasePercent: number;
  overallPercent: number;
  processed: number;
  total: number;
  registeredImages: number;
  elapsedSecs: number;
  indeterminate: boolean;
  peakVramMb: number | null;
}

export type TrainingEngineKind = "brush-native";

export interface NativeDeviceInfo {
  backend: string;
  deviceDebug: string;
  adapterName: string | null;
  adapterBackend: string | null;
  deviceType: string | null;
  driverInfo: string | null;
}

export interface NativeEngineInfo {
  compiled: boolean;
  available: boolean;
  engine: string;
  reason: string | null;
  brushVersion?: string;
  brushCommit: string;
  cubeclCommit: string;
  targetOs: string;
  targetArch: string;
  cargoLockSha256: string;
  device: NativeDeviceInfo | null;
}

export interface NativeTrainStartRequest {
  projectDir: string;
  geometryRunId: string | null;
  maskSetId: string | null;
  useMasks: boolean;
  maxIterations: number;
  maxResolution: number;
  maxSplats: number;
  shDegree: number;
  evalEvery: number;
  evalSplitEvery: number | null;
  seed?: number | null;
  extraArgs?: string;
  previewEnabled?: boolean;
  previewMaxPoints?: number;
  previewMaxHz?: number;
  previewMaxBytes?: number;
  resumeCheckpoint?: { runId: string; fileName: string } | null;
  resumeMaxSplats?: number | null;
  resumeMaxResolution?: number | null;
}

export interface TrainingCheckpoint {
  runId: string;
  versionId: string;
  fileName: string;
  versionName: string;
  iteration: number;
  totalIterations: number;
  maxSplats: number;
  maxResolution: number;
  shDegree: number;
  evalEvery: number;
  evalSplitEvery: number;
  gpuMemoryError: boolean;
  splatCount: number;
  fileSizeBytes: number;
}

export interface NativeTrainSession {
  sessionId: string;
  versionId: string;
  versionName: string;
  runDir: string;
  modelDir: string;
  inputDatasetDir: string;
  plyPath: string;
  geometryRunId: string;
  maskSetId: string | null;
  status: string;
  eventSeq: string;
}

export interface TrainingStateEvent {
  sessionId: string;
  projectDir: string;
  runId: string;
  versionId: string;
  versionName: string;
  engine: string;
  eventSeq: string;
  status:
    | "preparing"
    | "loading"
    | "running"
    | "pausing"
    | "paused"
    | "cancelling"
    | "exporting"
    | "completed"
    | "cancelled"
    | "failed"
    | "interrupted"
    | string;
  phaseLabel: string;
  message: string;
  errorStage: string | null;
  outputPlyPath: string | null;
  iter: number;
  totalIters: number;
  percent: number;
  splatCount: number;
  gpuInUseBytes: number | null;
  gpuReservedBytes: number | null;
  gpuPeakInUseBytes: number | null;
  shDegree: number;
  sceneScale: number | null;
  upAxis: [number, number, number] | null;
  trainViews: number | null;
  evalViews: number | null;
  lastPsnr: number | null;
  lastSsim: number | null;
  iterMs: number | null;
  stepsPerSec: number | null;
  etaSecs: number | null;
  elapsedMs: number;
  lodProgress: [number, number] | null;
  device: NativeDeviceInfo | null;
  previewEnabled: boolean;
  previewMaxPoints: number;
  previewMaxHz: number;
  previewMaxBytes: number;
  lastPreviewSeq: number;
}

export interface ControlAck {
  accepted: boolean;
  sessionId: string;
  status: string;
  message: string;
  state: TrainingStateEvent | null;
}

export interface PreviewConfig {
  enabled: boolean;
  maxPoints: number;
  maxHz: number;
  maxBytes: number;
  shDegree: number;
}

export type ExportFormat = "spz" | "ksplat" | "splat" | "ply";

export interface ExportModelResult {
  outputPath: string;
  format: ExportFormat | string;
  originalCount: number;
  exportedCount: number;
  sourceSizeBytes: number;
  outputSizeBytes: number;
  shDegree: number;
}

export interface ForcedSplitInput {
  axis: number;
  coord: number;
  overlapDistance: number | null;
}

export interface LargeSceneAnalysisRequest {
  requestId: string;
  projectDir: string;
  geometryRunId: string | null;
  maskSetId: string | null;
  useMasks: boolean;
  targetBlocks: number;
  overlapRatio: number;
  maxSplatsPerBlock: number;
  maxResolution: number;
  shDegree: number;
  evalSplitEvery: number;
  seed: number;
  forcedSplit: ForcedSplitInput | null;
  coarsePlyPath: string | null;
  generatePreviewMasks: boolean;
}

export interface Bounds3DDto {
  min: [number, number, number];
  max: [number, number, number];
}

export interface CoreBoundsDto {
  min: [number, number, number];
  max: [number, number, number];
  closedMax: [boolean, boolean, boolean];
}

export interface CameraProjectionStatsDto {
  cameraId: number;
  model: string;
  supported: boolean;
  totalObservations: number;
  validProjected: number;
  nonPositiveDepthCount: number;
  outOfBoundsCount: number;
  unsupportedModelCount: number;
  validObservationRate: number;
  medianErrorPx: number | null;
  p95ErrorPx: number | null;
}

export interface ProjectionSummaryDto {
  passed: boolean;
  systematicBiasSuspected: boolean;
  connectedComponentCount: number;
  globalMedianErrorPx: number | null;
  globalP95ErrorPx: number | null;
  perCamera: CameraProjectionStatsDto[];
  warnings: string[];
}

export interface ObservationSummaryDto {
  cameraCount: number;
  registeredImageCount: number;
  point3dCount: number;
  total2dFeatures: number;
  validObservationCount: number;
  unmatched2dCount: number;
  missingRefsCount: number;
  reliableCovisibilityAvailable: boolean;
  warnings: string[];
}

export interface SparsePreviewDto {
  totalPointCount: number;
  previewPointCount: number;
  positions: number[];
  colors: number[];
}

export interface LsPreviewCameraDto {
  imageId: number;
  name: string;
  imagePath: string;
  userMaskPath: string | null;
  role: "train" | "eval" | string;
  position: [number, number, number];
  quaternion: [number, number, number, number];
  aspect: number;
  fovY: number;
  selectedBlockIds: string[];
  isCrossBoundary: boolean;
}

export interface BlockBudgetDto {
  maxSplats: number;
  maxResolution: number;
  shDegree: number;
  estimatedPlyBytes: string;
  estimatedDiskBytes: string;
  estimatedPeakVramBytes: string | null;
  measuredPeakVramBytes: string | null;
  confidence: string;
  relativeLoadScore: string;
}

export interface LsImageDecisionDto {
  blockId: string;
  imageId: number;
  name: string;
  imagePath: string;
  userMaskPath: string | null;
  selected: boolean;
  coreObsCount: number;
  expandedObsCount: number;
  frustumIntersects: boolean;
  reason: string;
  supervisionRetained: boolean | null;
  effectiveWeightRatio: number | null;
  corePixelRatio: number | null;
  gridCoverageRatio: number | null;
  occludedPixelRatio: number | null;
  lowConfidencePixelRatio: number | null;
  userMaskZeroRatio: number | null;
  lowConfidenceFlagged: boolean;
  maskOverlayPath: string | null;
  supervisionReason: string | null;
}

export interface LsPreviewBlockDto {
  blockId: string;
  parentId: string | null;
  neighborIds: string[];
  coreBounds: CoreBoundsDto;
  expandedBounds: Bounds3DDto;
  localOrigin: [number, number, number];
  corePointCount: number;
  expandedPointCount: number;
  trainImageCount: number;
  retainedImageCount: number;
  splitReason: string;
  budget: BlockBudgetDto;
  candidateDecisions: LsImageDecisionDto[];
}

export interface LsAdjacencyDto {
  blockA: string;
  blockB: string;
  sharedPointCount: number;
  sharedTrainImageIds: number[];
  covisibleWarning: string | null;
}

export interface LsCrossBoundarySideDto {
  blockId: string;
  selected: boolean;
  supervisionRetained: boolean | null;
  coreObsCount: number;
  expandedObsCount: number;
  effectiveWeightRatio: number | null;
  corePixelRatio: number | null;
  occludedPixelRatio: number | null;
  lowConfidenceFlagged: boolean;
  maskOverlayPath: string | null;
  reason: string;
  supervisionReason: string | null;
}

export interface LsCrossBoundaryImageDto {
  imageId: number;
  name: string;
  imagePath: string;
  userMaskPath: string | null;
  blockIds: string[];
  isSharedAdjacent: boolean;
  sides: LsCrossBoundarySideDto[];
}

export interface LargeSceneAnalysisResult {
  requestId: string;
  schemaVersion: number;
  algorithmVersion: string;
  inputHash: string;
  planHash: string;
  calibrationFingerprint: string | null;
  autoConfirmAllowed: boolean;
  maskSource: "coarse-model" | "sparse-proxy" | "none" | string;
  isCalibrated: boolean;
  geometryRunId: string;
  maskSetId: string | null;
  evalSplitEvery: number;
  seed: number;
  sceneBounds: Bounds3DDto;
  projectionSummary: ProjectionSummaryDto;
  observationSummary: ObservationSummaryDto;
  trainImageIds: number[];
  evalImageIds: number[];
  frameGroupsCount: number;
  sparsePreview: SparsePreviewDto;
  cameras: LsPreviewCameraDto[];
  blocks: LsPreviewBlockDto[];
  adjacencies: LsAdjacencyDto[];
  crossBoundaryImages: LsCrossBoundaryImageDto[];
  previewCacheDir: string | null;
  warnings: string[];
}

export interface LargeSceneTrialRequest {
  analysisRequest: LargeSceneAnalysisRequest;
  runBaseline: boolean;
  baselineIterations: number;
  coarseIterations: number;
  coarseMaxResolution: number;
  coarseMaxSplats: number;
  coarseShDegree: number;
  coarseMaxSeedPoints: number;
  blockTrialIterations: number;
  blockRefineEvery: number;
  blockTrialMaxResolution: number | null;
  blockTrialMaxSplats: number | null;
  blockTrialShDegree: number | null;
  userVramBudgetMb: number | null;
  sampleMemoryEvery: number;
}

export interface StageSampleDto {
  stage: string;
  elapsedMs: number;
  splatCount: number;
  cubeclInUseBytes: string | null;
  cubeclReservedBytes: string | null;
}

export interface TrialRunTelemetryDto {
  runLabel: string;
  role: "baseline" | "coarse" | "block" | string;
  blockId: string | null;
  sessionId: string;
  trainViews: number;
  loaderEvalViews: number;
  standaloneEvalViews: number;
  maxResolution: number;
  maxSplatsLimit: number;
  shDegree: number;
  targetIterations: number;
  refineEvery: number;
  finalIter: number;
  initialSplatCount: number;
  peakSplatCount: number;
  finalSplatCount: number;
  refineRounds: number;
  refineTotalMs: number;
  coldStartMs: number;
  normalStepCount: number;
  normalStepP50Ms: number | null;
  normalStepP95Ms: number | null;
  evalMs: number;
  evalPsnr: number | null;
  evalSsim: number | null;
  gpuReadbackMs: number;
  cpuEncodeWriteMs: number;
  cleanupMs: number;
  totalElapsedMs: number;
  longestStallMs: number | null;
  longestStallStage: string | null;
  cubeclBaselineInUseBytes: string | null;
  cubeclBaselineReservedBytes: string | null;
  cubeclPeakInUseBytes: string | null;
  cubeclPeakReservedBytes: string | null;
  cubeclPeakStage: string | null;
  cubeclPostCleanupInUseBytes: string | null;
  cubeclPostCleanupReservedBytes: string | null;
  hostRssBaselineBytes: string | null;
  hostRssPeakBytes: string | null;
  hostRssPostCleanupBytes: string | null;
  deviceVramFreeBeforeBytes: string | null;
  deviceVramPeakDeltaBytes: string | null;
  deviceVramFreeAfterCleanupBytes: string | null;
  outputPlyPath: string;
  plySizeBytes: string;
  stageSamples: StageSampleDto[];
  warnings: string[];
}

export interface HardwareBudgetSummaryDto {
  adapterName: string | null;
  adapterBackend: string | null;
  driverInfo: string | null;
  nvidiaSmiOk: boolean;
  budgetSource: "nvidia-smi" | "user-budget" | "cubecl-only" | string;
  totalVramBytes: string | null;
  freeVramAtStartBytes: string | null;
  reservedMarginBytes: string | null;
  usableVramBudgetBytes: string | null;
}

export interface BlockCalibrationBudgetRowDto {
  blockId: string;
  targetMaxSplats: number;
  targetMaxResolution: number;
  targetShDegree: number;
  testedUpperSplats: number;
  coverageRatioOfTarget: number;
  measuredCubeclPeakBytes: string | null;
  measuredVramDeltaBytes: string | null;
  estimatedPeakVramBytes: string | null;
  estimatedDiskBytes: string;
  fitsBudget: boolean | null;
  confidence: string;
  notes: string;
}

export interface PlanBlockDiffDto {
  blockId: string;
  candidateTrainViews: number;
  calibratedRetainedViews: number;
  candidateEstimatedVramBytes: string | null;
  calibratedEstimatedVramBytes: string | null;
  calibratedConfidence: string;
}

export interface PlanDiffSummaryDto {
  candidatePlanHash: string;
  calibratedPlanHash: string;
  calibrationFingerprint: string;
  maskSourceBefore: string;
  maskSourceAfter: string;
  blockDiffs: PlanBlockDiffDto[];
  notes: string[];
}

export interface LargeSceneTrialReport {
  trialId: string;
  trialDir: string;
  reportPath: string;
  inputHash: string;
  calibrationFingerprint: string;
  hardware: HardwareBudgetSummaryDto;
  runs: TrialRunTelemetryDto[];
  budgetTable: BlockCalibrationBudgetRowDto[];
  samplingGaps: string[];
  planDiff: PlanDiffSummaryDto;
  calibratedAnalysis: LargeSceneAnalysisResult;
  warnings: string[];
}

export interface LsStartQueueRequest {
  clientRequestId: string;
  analysisRequest: LargeSceneAnalysisRequest;
  expectedInputHash: string;
  expectedPlanHash: string;
  targetIterationsPerBlock: number;
  calibrationTrialId: string;
  checkpointInterval?: number | null;
}

export interface LsResumeBlockOverride {
  blockId: string;
  actionKind: string;
  maxSplats?: number | null;
  maxResolution?: number | null;
  previewEnabled?: boolean | null;
}

export interface LsResumeQueueRequest {
  projectDir: string;
  runId: string;
  overrides: LsResumeBlockOverride[];
  expectedPlanHash?: string | null;
  expectedInputHash?: string | null;
  checkpointInterval?: number | null;
}

export interface LsDegradationOption {
  actionKind: string;
  label: string;
  description: string;
  suggestedMaxSplats: number | null;
  suggestedMaxResolution: number | null;
  previewEnabled: boolean;
  requiresValidCheckpoint: boolean;
}

export interface LsBlockQueueItem {
  blockId: string;
  orderIndex: number;
  status: string;
  latestAttempt: number;
  completedIter: number;
  recoverableIter: number;
  targetIterations: number;
  effectiveMaxSplats: number;
  effectiveMaxResolution: number;
  effectiveShDegree: number;
  recoverableSplatCount: string | null;
  recoverableCheckpointId: string | null;
  finalPlyPath: string | null;
  finalPlySha256: string | null;
  finalSplatCount: string | null;
  errorStage: string | null;
  errorMessage: string | null;
  discardedStepsIfResume: number;
  degradationOptions: LsDegradationOption[];
  quarantinedFiles: string[];
}

export interface LsQueueSnapshot {
  projectDir: string;
  versionId: string;
  versionName: string;
  runId: string;
  planHash: string;
  inputHash: string;
  status: string;
  currentBlockId: string | null;
  currentAttempt: number;
  currentSessionId: string | null;
  eventSeq: string;
  targetIterations: number;
  completedBlocks: number;
  totalBlocks: number;
  overallPercent: number;
  errorMessage: string | null;
  createdAt: string;
  updatedAt: string;
  blocks: LsBlockQueueItem[];
}

export interface LsParentRunSummary {
  versionId: string;
  versionName: string;
  runId: string;
  planHash: string;
  inputHash: string;
  status: string;
  currentBlockId: string | null;
  targetIterations: number;
  completedBlocks: number;
  totalBlocks: number;
  createdAt: string;
  updatedAt: string;
}

export type AlignmentBasis =
  | "identity"
  | "camera_up"
  | "trajectory_plane"
  | "explicit_gravity"
  | "manual_plane";

export type AlignmentConfidence = "high" | "medium" | "low" | "unavailable";

export interface GeometryAlignmentRecord {
  schemaVersion: number;
  geometryRunId: string;
  revision: number;
  updatedAt: string;
  sourceSparseSha256: Record<string, string>;
  dataUpTarget: [number, number, number];
  displayFlipConvention: string;
  quaternionOrder: string;
  matrixLayout: string;
  basis: AlignmentBasis;
  pivot: [number, number, number];
  autoRotation: number[][];
  manualEulerDeg: [number, number, number];
  rotation: number[][];
  translation: [number, number, number];
  quaternionWxyz: [number, number, number, number];
  matrix4x4: number[][];
  basisNote: string;
  confidence: AlignmentConfidence;
  supportRatio: number;
  totalCameras: number;
  warnings: string[];
  isIdentity: boolean;
}

export interface AlignmentEstimateCandidate {
  basis: AlignmentBasis;
  available: boolean;
  estimatedUp: [number, number, number] | null;
  autoRotation: number[][];
  confidence: AlignmentConfidence;
  supportRatio: number;
  supportedCameras: number;
  totalCameras: number;
  divergenceFromOtherDeg: number | null;
  note: string;
  warnings: string[];
}

export interface GeometryAlignmentState {
  geometryRunId: string;
  supported: boolean;
  unsupportedReason: string | null;
  sparseFormat: "bin" | "txt" | null;
  sourceSparseSha256: Record<string, string>;
  sourceHashMismatch: boolean;
  corruptedError: string | null;
  defaultPivot: [number, number, number];
  activeRecord: GeometryAlignmentRecord | null;
  revisionHistoryCount: number;
  cameraUpCandidate: AlignmentEstimateCandidate;
  trajectoryPlaneCandidate: AlignmentEstimateCandidate;
  gravityCandidate: AlignmentEstimateCandidate | null;
  recommendedBasis: AlignmentBasis;
  divergenceDeg: number | null;
  globalWarnings: string[];
  groundPlaneReport: GroundPlaneDetectionReport | null;
}

export type PlaneClassification =
  | "ground_candidate"
  | "wall_suspected"
  | "ceiling_suspected"
  | "slope_suspected"
  | "low_support";

export interface GroundPlaneCandidate {
  id: string;
  normal: [number, number, number];
  center: [number, number, number];
  inlierCount: number;
  sampledPointCount: number;
  inlierRatio: number;
  angleToCameraUpDeg: number | null;
  camerasAboveRatio: number;
  spanRatio: number;
  score: number;
  classification: PlaneClassification;
  confidence: AlignmentConfidence;
  autoRotation: number[][];
  note: string;
}

export interface GroundPlaneDetectionReport {
  totalPoints: number;
  downsampledPoints: number;
  distanceThreshold: number;
  sceneRadius: number;
  candidates: GroundPlaneCandidate[];
  bestGroundIndex: number | null;
  warnings: string[];
}

export interface AlignmentEditParams {
  basis: AlignmentBasis;
  manualEulerDeg: [number, number, number];
  pivot?: [number, number, number] | null;
  gravityUp?: [number, number, number] | null;
  planeNormal?: [number, number, number] | null;
}

export type TrajectoryOrderingMode = "frame_index" | "timestamp" | "filename_reference";

export interface ImageDiagnosticMetric {
  imageId: number;
  name: string;
  originalFileName: string;
  imagePath: string;
  batchId: string;
  frameIndex: number | null;
  timestampSecs: number | null;
  validObservations: number;
  medianReprojErrorPx: number | null;
  reprojAvailable: boolean;
  cameraModel: string;
}

export interface TrajectorySegmentDiagnostic {
  segmentId: string;
  batchId: string;
  orderingMode: TrajectoryOrderingMode;
  fromImageId: number;
  toImageId: number;
  fromName: string;
  toName: string;
  fromOriginalName: string;
  toOriginalName: string;
  fromImagePath: string;
  toImagePath: string;
  fromFrameIndex: number | null;
  toFrameIndex: number | null;
  fromTimestampSecs: number | null;
  toTimestampSecs: number | null;
  gapValue: number | null;
  gapUnit: string | null;
  isGapped: boolean;
  distance: number;
  normalizedStep: number | null;
  stepRatioToMedian: number | null;
  rotationAngleDeg: number | null;
  fromValidObservations: number;
  toValidObservations: number;
  fromMedianReprojPx: number | null;
  toMedianReprojPx: number | null;
  isLegacySpike: boolean;
  isSuspicious: boolean;
  severity: "normal" | "single" | "multi" | string;
  reasons: string[];
}

export interface TrajectoryBatchSummary {
  batchId: string;
  orderingMode: TrajectoryOrderingMode;
  cameraCount: number;
  segmentCount: number;
  medianStep: number | null;
  legacyMedianDistance: number | null;
  legacySpikeSegments: number;
  suspiciousSegments: number;
  involvedCameras: number;
  notes: string[];
}

export interface PointCloudOutlierSummary {
  totalPoints: number;
  outlierCount: number;
  outlierRatio: number;
  medianRadius: number;
  madRadius: number;
  thresholdRadius: number;
  center: [number, number, number];
  method: string;
  samplePointIds: number[];
  note: string;
}

export interface GeometryDiagnosticsReport {
  geometryRunId: string;
  hasInputManifest: boolean;
  totalCameras: number;
  totalSegments: number;
  legacySpikeSegments: number;
  legacyMedianDistance: number | null;
  suspiciousSegments: number;
  suspiciousInvolvedCameras: number;
  multiAnomalySegments: number;
  reprojAvailable: boolean;
  reprojNote: string;
  batches: TrajectoryBatchSummary[];
  segments: TrajectorySegmentDiagnostic[];
  images: ImageDiagnosticMetric[];
  pointOutliers: PointCloudOutlierSummary;
  warnings: string[];
}

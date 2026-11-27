export interface EnvInfo {
  name: string;
  path: string;
  valid: boolean;
  hasProcessData: boolean;
  hasTrain: boolean;
  hasExport: boolean;
  pythonPath: string | null;
  source: string;
}

export interface WorkspacePaths {
  baseDir: string;
  workspaceDir: string;
  envsDir: string;
  datasetsDir: string;
  outputsDir: string;
  exportsDir: string;
}

export interface ProcessLogPayload {
  stage: string;
  stream: "stdout" | "stderr" | "system";
  line: string;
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

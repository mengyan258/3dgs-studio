export type PermissionState = "granted" | "denied" | "notDetermined" | "restricted";

export interface CapabilityItem {
  available: boolean;
  reason?: string | null;
}

export interface DeviceCapabilities {
  platform: string;
  tier: "photoOnly" | "videoCapable" | "spatialVerified" | "unsupported";
  cameraPermission: PermissionState;
  photoCapture: CapabilityItem;
  videoCapture: CapabilityItem;
  cameraIntrinsics: CapabilityItem;
  imu: CapabilityItem;
  spatialTracking: CapabilityItem;
  depth: CapabilityItem;
  fileExport: CapabilityItem;
  hardwareVerified: boolean;
  isSimulator?: boolean;
}

export interface CaptureFrameItem {
  frameId: string;
  sessionId: string;
  tUs: number;
  width: number;
  height: number;
  byteLen: number;
  selected: boolean;
  blurHint: boolean;
  duplicateHint: boolean;
  sharpnessScore?: number | null;
  qualityNote?: string | null;
  state: "pending" | "committed" | "missing" | "quarantined";
}

export interface CaptureSessionItem {
  sessionId: string;
  projectId: string;
  parentSessionId?: string | null;
  kind: "capture" | "reshoot" | "reselection";
  createdAt: string;
  exportedAt?: string | null;
  frames: CaptureFrameItem[];
}

export interface CaptureProjectItem {
  projectId: string;
  name: string;
  createdAt: string;
  updatedAt: string;
  sessions: CaptureSessionItem[];
}

export interface SessionQualitySummary {
  sessionId: string;
  analyzedCount: number;
  blurHintCount: number;
  duplicateHintCount: number;
  lowTextureCount: number;
  sharpnessThreshold: number;
}

export interface DeleteProjectImpact {
  projectId: string;
  name: string;
  sessionCount: number;
  frameCount: number;
  totalBytes: number;
  exportedSessionCount: number;
}

export interface ExportResult {
  status: "succeeded" | "cancelled" | "failed";
  packageId?: string;
  frameCount: number;
  estimatedBytes: number;
  targetLabel?: string;
  message: string;
}

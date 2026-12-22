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
  corruptCount?: number;
  sharpnessThreshold: number;
}

export interface RecoveryReport {
  recoveredFrames: number;
  quarantinedFiles: number;
  missingFrames: number;
}

export interface ExportEstimate {
  projectId: string;
  sessionIds: string[];
  frameCount: number;
  estimatedBytes: number;
  recommendedFreeBytes: number;
  exceedsLimits: boolean;
  limitReason?: string | null;
}

export interface ExportProgress {
  stage: "preparing" | "packing" | "verifying" | "delivering" | "completed";
  current: number;
  total: number;
  packageBytes: number;
  message: string;
}

export interface LanPairingOffer {
  version: number;
  sessionToken: string;
  shortCode: string;
  receiverName: string;
  receiverHost?: string | null;
  port: number;
  expiresAtUnix: number;
}

export interface LanSendRequest {
  projectId: string;
  sessionIds: string[];
  receiverHost: string;
  receiverPort: number;
  shortCode: string;
  sessionToken: string;
  receiverName?: string | null;
  expiresAtUnix?: number | null;
  senderName?: string | null;
}

export interface LanSendProgress {
  stage: string;
  bytesTransferred: number;
  totalBytes: number;
  resumedFromBytes: number;
  message: string;
}

export interface LanSendResult {
  status: "succeeded" | "cancelled" | "failed";
  packageId?: string | null;
  bytesSent: number;
  duplicateSkipped: boolean;
  resumeAvailable: boolean;
  message: string;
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

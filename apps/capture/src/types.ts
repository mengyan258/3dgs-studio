export type PermissionState = "granted" | "denied" | "notDetermined" | "restricted";

export interface CapabilityItem {
  available: boolean;
  reason?: string | null;
}

export interface LensInfo {
  cameraId: string;
  facing: string;
  hardwareLevel: string;
  focalLengthsMm: number[];
  sensorWidthMm?: number | null;
  sensorHeightMm?: number | null;
  activeArrayWidth?: number | null;
  activeArrayHeight?: number | null;
  aeLockAvailable: boolean;
  awbLockAvailable: boolean;
  depthOutputSupported: boolean;
  isLogicalMultiCamera: boolean;
}

export interface CameraHardwareProfile {
  lenses: LensInfo[];
  hasAccelerometer: boolean;
  hasGyroscope: boolean;
  hasRotationVector: boolean;
  arcoreClassPresent: boolean;
  arcoreAvailability?: string | null;
  arcoreDepthStatus: string;
  previewAnalysisSupported: boolean;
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
  hardwareProfile?: CameraHardwareProfile | null;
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

export interface FrameStatusEvent {
  sessionId: string;
  frameId: string;
  state: "committed" | "quarantined";
  frame: CaptureFrameItem;
  error?: string;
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
  imuFrames?: number;
  depthFrames?: number;
  poseFrames?: number;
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

export type SceneKind = "object" | "indoor" | "free" | "corridor" | "large_scene";

export interface LocalView {
  sweep?: {
    current: number[];
    reference: number[];
    transform: number[][];
    inverse: [number, number];
    support: [number, number, number, number][];
  };
  state: "starting" | "baseline" | "lost" | "tracking";
  points: [number, number, number, number][];
  path: [number, number][];
  position: [number, number] | null;
  forward: [number, number] | null;
  suggestion: string | null;
  tier: number;
  revisited: boolean;
}

export interface LiveGuidance {
  localView?: LocalView;
  localAvailable?: boolean;
  kind: "blocked" | "stabilize" | "recoverOverlap" | "moveForParallax" | "readyForCapture" | "needFirstFrame";
  headline: string;
  reason: string;
  featurePoints?: [number, number][];
  featureAspect?: number | null;
  featureRect?: [number, number, number, number] | null;
  candidateId?: string;
  pitchDeg?: number;
  rollDeg?: number;
  headingDeg?: number;
  coverage?: number[];
  captureLocks?: { ae: boolean; awb: boolean; focus: boolean; fast: boolean };
  autoTriggerShutter: boolean;
  autoDegraded: boolean;
  autoDegradedReason?: string | null;
  recommendedFps: number;
}

export type RouteItemStatus =
  | "pending"
  | "walked"
  | "captured_pending_verify"
  | "verified_by_studio"
  | "weak"
  | "out_of_scope"
  | "unreachable";

export interface RouteStep {
  stepId: string;
  label: string;
  actionHint: string;
  priority: number;
  isConnection: boolean;
  connectedZones: string[];
  status: RouteItemStatus;
  referenceFrameIds: string[];
  skipReason?: string | null;
  notes?: string | null;
}

export interface CaptureRoutePlan {
  planId: string;
  projectId: string;
  sceneKind: SceneKind;
  title: string;
  expectedViewNote?: string | null;
  paused: boolean;
  steps: RouteStep[];
  updatedAt: string;
}

export interface NextViewpointSuggestion {
  stepId?: string | null;
  label: string;
  actionHint: string;
  reason: string;
  isConnectionPriority: boolean;
  referenceFrameIds: string[];
}

export interface LeaveAreaChecklistItem {
  id: string;
  category: string;
  title: string;
  detail: string;
  stepId?: string | null;
  frameId?: string | null;
  blocking: boolean;
}

export interface LeaveAreaChecklist {
  projectId: string;
  sceneKind: SceneKind;
  walkedCount: number;
  capturedPendingVerifyCount: number;
  verifiedByStudioCount: number;
  outOfScopeCount: number;
  unreachableCount: number;
  totalInScopeSteps: number;
  items: LeaveAreaChecklistItem[];
  coverageDisclaimer: string;
}

export interface FrameMetadataVerification {
  valid: boolean;
  focalPxEstimate?: number | null;
  focalSource: string;
  confidence: string;
  lensChangedFromPrev: boolean;
  timeMismatchMs?: number | null;
  dimensionMismatch: boolean;
  warnings: string[];
}

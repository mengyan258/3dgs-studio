import { invoke as tauriInvoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
  CaptureFrameItem,
  CaptureProjectItem,
  CaptureRoutePlan,
  CaptureSessionItem,
  DeleteProjectImpact,
  DeviceCapabilities,
  ExportEstimate,
  ExportProgress,
  ExportResult,
  FrameMetadataVerification,
  FrameStatusEvent,
  LanPairingOffer,
  LanSendProgress,
  LanSendRequest,
  LanSendResult,
  LeaveAreaChecklist,
  LiveGuidance,
  NextViewpointSuggestion,
  RecoveryReport,
  RouteItemStatus,
  SceneKind,
  SessionQualitySummary,
} from "../types";

function invoke<T>(command: string, payload: object = {}): Promise<T> {
  return tauriInvoke<T>("capture_dispatch", { command, payload });
}

export interface CapturePlatformBridge {
  readonly isTauriBackend: boolean;
  getCapabilities(): Promise<DeviceCapabilities>;
  requestCameraPermission(): Promise<DeviceCapabilities["cameraPermission"]>;
  startPreview(bounds: DOMRect, sceneKind: SceneKind, visualOnly: boolean, depth?: boolean): Promise<{
    mode: "ar" | "visual";
    supportsAuto: boolean;
    depthEnabled?: boolean;
  }>;
  stopPreview(): Promise<void>;
  markLink?(sessionId: string, frameId: string): Promise<void>;
  takeKeyframe(sessionId: string, projectId: string, candidateId: string, route?: {
    scene: SceneKind; stepId?: string | null; linkFrameId?: string;
    sourceSessionId?: string | null;
  }): Promise<{
    frameId: string;
    width: number;
    height: number;
    byteLen: number;
    tUs: number;
    state?: "pending" | "committed";
    metadataVerification?: FrameMetadataVerification;
  } | null>;
  flushPendingFrames?(): Promise<void>;
  onFrameStatus?(cb: (event: FrameStatusEvent) => void): Promise<() => void>;
  exportPackage(
    projectId: string,
    projectName: string,
    sessionIds: string[],
    frameCount: number,
    estimatedBytes: number,
    photosOnly?: boolean
  ): Promise<ExportResult>;
  getAvailableSpaceBytes(): Promise<number | null>;
  // Real Rust backend hooks (used when running inside Tauri host).
  openAppSettings?(): Promise<void>;
  getLastRecoveryReport?(): Promise<RecoveryReport | null>;
  listProjects?(): Promise<CaptureProjectItem[]>;
  createProject?(name: string): Promise<CaptureProjectItem>;
  renameProject?(projectId: string, name: string): Promise<void>;
  deleteProjectImpact?(projectId: string): Promise<DeleteProjectImpact>;
  deleteProject?(projectId: string): Promise<void>;
  createSession?(projectId: string, parentSessionId: string | null, kind: "capture" | "reshoot" | "reselection"): Promise<CaptureSessionItem>;
  setFrameSelected?(sessionId: string, frameId: string, selected: boolean): Promise<void>;
  branchReselection?(projectId: string, sourceSessionId: string, selectedFrameIds: string[]): Promise<CaptureSessionItem>;
  analyzeSessionQuality?(sessionId: string): Promise<SessionQualitySummary>;
  estimateExport?(projectId: string, sessionIds: string[]): Promise<ExportEstimate>;
  cancelExport?(): Promise<void>;
  onExportProgress?(cb: (progress: ExportProgress) => void): Promise<() => void>;
  clearThumbnailCache?(): Promise<number>;
  thumbnail?(sessionId: string, frameId: string): Promise<ArrayBuffer>;
  previewImage?(sessionId: string, frameId: string): Promise<ArrayBuffer>;
  scanQrCode?(): Promise<string>;
  parseLanQr?(raw: string): Promise<LanPairingOffer>;
  sendLanPackage?(req: LanSendRequest): Promise<LanSendResult>;
  cancelLanSend?(): Promise<void>;
  clearLanCache?(): Promise<void>;
  onLanSendProgress?(cb: (progress: LanSendProgress) => void): Promise<() => void>;
  // CAP-P3-07/08/09/10 guidance, locks & route hooks
  setCaptureLocks?(aeLocked: boolean, awbLocked: boolean): Promise<{ aeLocked: boolean; awbLocked: boolean }>;
  setScreenOrientation?(mode: "landscape" | "portrait" | "unspecified"): Promise<void>;
  placeLinkAnchor?(label?: string): Promise<void>;
  setGhostOverlay?(opts: {
    visible: boolean;
    sessionId?: string;
    frameId?: string;
    alpha?: number;
  }): Promise<void>;
  resetGuidance?(sessionId: string): Promise<void>;
  requestArService?(): Promise<string>;
  setKeyframeCollection?(enabled: boolean, imu?: boolean, sessionId?: string): Promise<void>;
  pollGuidance?(sessionId: string, flags: { lowStorage: boolean; analysisElapsedMs?: number }): Promise<LiveGuidance | null>;
  addFreeStep?(projectId: string, label: string): Promise<void>;
  getRoutePlan?(projectId: string, sceneKind?: SceneKind, expectedViewNote?: string, template?: boolean): Promise<CaptureRoutePlan>;
  updateRouteStep?(
    projectId: string,
    stepId: string,
    status: RouteItemStatus,
    referenceFrameId?: string | null,
    skipReason?: string | null,
    notes?: string | null
  ): Promise<CaptureRoutePlan>;
  setRoutePaused?(projectId: string, paused: boolean): Promise<CaptureRoutePlan>;
  getNextViewpoint?(projectId: string): Promise<NextViewpointSuggestion>;
  getLeaveAreaChecklist?(projectId: string): Promise<LeaveAreaChecklist>;
}

function isTauriRuntime(): boolean {
  return (
    typeof window !== "undefined" &&
    Boolean((window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__)
  );
}

/**
 * Real bridge that invokes `apps/capture/src-tauri/src/commands.rs` through Tauri IPC.
 */
export function createTauriCaptureBridge(): CapturePlatformBridge {
  return {
    isTauriBackend: true,
    thumbnail(sessionId, frameId) {
      return tauriInvoke<ArrayBuffer>("capture_thumbnail", { sessionId, frameId });
    },
    previewImage(sessionId, frameId) {
      return tauriInvoke<ArrayBuffer>("capture_preview_image", { sessionId, frameId });
    },
    async openAppSettings() {
      await invoke("capture_open_app_settings");
    },
    async getLastRecoveryReport() {
      return invoke<RecoveryReport | null>("capture_last_recovery_report");
    },
    async getCapabilities() {
      return invoke<DeviceCapabilities>("capture_get_capabilities");
    },
    async requestCameraPermission() {
      return invoke<DeviceCapabilities["cameraPermission"]>("capture_request_camera_permission");
    },
    async startPreview(bounds, sceneKind, visualOnly, depth) {
      return invoke<{ mode: "ar" | "visual"; supportsAuto: boolean }>("capture_start_preview", {
        top: bounds.top / window.innerHeight,
        left: bounds.left / window.innerWidth,
        width: bounds.width / window.innerWidth,
        height: bounds.height / window.innerHeight,
        sceneKind,
        visualOnly,
        depth,
      });
    },
    async stopPreview() {
      await invoke("capture_stop_preview");
    },
    async markLink(sessionId, frameId) {
      await invoke("capture_mark_link", { sessionId, frameId });
    },
    async takeKeyframe(sessionId, projectId, candidateId, route) {
      return invoke("capture_take_keyframe", { sessionId, projectId, candidateId, route });
    },
    async flushPendingFrames() {
      await invoke("capture_flush_pending");
    },
    async onFrameStatus(cb) {
      return listen<FrameStatusEvent>("capture-frame-status", (ev) => cb(ev.payload));
    },
    async exportPackage(projectId, _projectName, sessionIds, frameCount, estimatedBytes, photosOnly) {
      try {
        const res = await invoke<{
          packageId: string;
          outputPath: string;
          packageBytes: number;
          frameCount: number;
        }>("capture_export_sessions_v1", {
          photosOnly,
          projectId,
          sessionIds,
        });
        return {
          status: "succeeded",
          packageId: res.packageId,
          frameCount: res.frameCount,
          estimatedBytes: res.packageBytes,
          targetLabel: res.outputPath,
          message: `已导出并回读校验 ${res.frameCount} 张照片（${res.packageId}）。`,
        };
      } catch (err) {
        const msg = String(err);
        if (msg.includes("EXPORT_CANCELLED")) {
          return {
            status: "cancelled",
            frameCount,
            estimatedBytes,
            message: "导出已取消，源会话与旧导出保持不变。",
          };
        }
        return {
          status: "failed",
          frameCount,
          estimatedBytes,
          message: `导出失败：${msg}`,
        };
      }
    },
    async getAvailableSpaceBytes() {
      return invoke<number>("capture_available_space");
    },
    async listProjects() {
      const projects = await invoke<
        Array<{ projectId: string; name: string; createdAt: string; updatedAt: string }>
      >("capture_list_projects");
      const hydrated: CaptureProjectItem[] = [];
      for (const p of projects) {
        const sessions = await invoke<
          Array<{
            sessionId: string;
            projectId: string;
            parentSessionId?: string | null;
            kind: "capture" | "reshoot" | "reselection";
            createdAt: string;
            exportedAt?: string | null;
          }>
        >("capture_list_sessions", { projectId: p.projectId });
        const hydratedSessions: CaptureSessionItem[] = [];
        for (const s of sessions) {
          const frames = await invoke<CaptureFrameItem[]>("capture_list_frames", {
            sessionId: s.sessionId,
          });
          hydratedSessions.push({ ...s, frames });
        }
        hydrated.push({ ...p, sessions: hydratedSessions });
      }
      return hydrated;
    },
    async createProject(name) {
      const p = await invoke<{
        projectId: string;
        name: string;
        createdAt: string;
        updatedAt: string;
      }>("capture_create_project", { name });
      return { ...p, sessions: [] };
    },
    async renameProject(projectId, name) {
      await invoke("capture_rename_project", { projectId, name });
    },
    async estimateExport(projectId, sessionIds) {
      return invoke<ExportEstimate>("capture_estimate_export", { projectId, sessionIds });
    },
    async cancelExport() {
      await invoke("capture_cancel_export");
    },
    async onExportProgress(cb) {
      return listen<ExportProgress>("capture-export-progress", (ev) => cb(ev.payload));
    },
    async deleteProjectImpact(projectId) {
      return invoke<DeleteProjectImpact>("capture_project_delete_impact", { projectId });
    },
    async deleteProject(projectId) {
      await invoke("capture_delete_project", { projectId });
    },
    async createSession(projectId, parentSessionId, kind) {
      const s = await invoke<{
        sessionId: string;
        projectId: string;
        parentSessionId?: string | null;
        kind: "capture" | "reshoot" | "reselection";
        createdAt: string;
        exportedAt?: string | null;
      }>("capture_create_session", { projectId, parentSessionId, kind });
      return { ...s, frames: [] };
    },
    async setFrameSelected(sessionId, frameId, selected) {
      await invoke("capture_set_frame_selected", { sessionId, frameId, selected });
    },
    async branchReselection(projectId, sourceSessionId, selectedFrameIds) {
      const s = await invoke<{
        sessionId: string;
        projectId: string;
        parentSessionId?: string | null;
        kind: "capture" | "reshoot" | "reselection";
        createdAt: string;
        exportedAt?: string | null;
      }>("capture_branch_reselection_session", {
        projectId,
        sourceSessionId,
        selectedFrameIds,
      });
      const frames = await invoke<CaptureFrameItem[]>("capture_list_frames", {
        sessionId: s.sessionId,
      });
      return { ...s, frames };
    },
    async analyzeSessionQuality(sessionId) {
      return invoke<SessionQualitySummary>("capture_analyze_session_quality", { sessionId });
    },
    async clearThumbnailCache() {
      const res = await invoke<{ freedBytes: number }>("capture_clear_thumbnail_cache");
      return res.freedBytes;
    },
    async scanQrCode() {
      const res = await invoke<{ raw: string }>("capture_scan_qr");
      return res.raw;
    },
    async parseLanQr(raw) {
      return invoke<LanPairingOffer>("capture_lan_parse_qr", { raw });
    },
    async sendLanPackage(req) {
      return invoke<LanSendResult>("capture_lan_send", req);
    },
    async cancelLanSend() {
      await invoke("capture_lan_cancel_send");
    },
    async clearLanCache() {
      await invoke("capture_lan_clear_cache");
    },
    async onLanSendProgress(cb) {
      return listen<LanSendProgress>("capture-lan-send-progress", (ev) => cb(ev.payload));
    },
    async setCaptureLocks(aeLocked, awbLocked) {
      return invoke<{ aeLocked: boolean; awbLocked: boolean }>("capture_set_capture_locks", {
        aeLocked,
        awbLocked,
      });
    },
    async setScreenOrientation(mode) {
      await invoke("capture_set_screen_orientation", { mode });
    },
    async placeLinkAnchor(label) {
      await invoke("capture_place_link_anchor", { label: label ?? "连接点" });
    },
    async setGhostOverlay(opts) {
      await invoke("capture_set_ghost_overlay", opts);
    },
    async resetGuidance(sessionId) {
      await invoke("capture_reset_guidance", { sessionId });
    },
    async requestArService() {
      return invoke<string>("capture_request_ar_service");
    },
    async setKeyframeCollection(enabled, imu, sessionId) {
      await invoke("capture_set_collection", { enabled, imu, sessionId });
    },
    async pollGuidance(sessionId, flags) {
      return invoke<LiveGuidance | null>("capture_poll_guidance", { sessionId, flags });
    },
    async addFreeStep(projectId, label) {
      await invoke("capture_add_free_step", { projectId, label });
    },
    async getRoutePlan(projectId, sceneKind, expectedViewNote, template = false) {
      return invoke<CaptureRoutePlan>("capture_get_route_plan", {
        template,
        projectId,
        sceneKind: sceneKind ?? null,
        expectedViewNote: expectedViewNote ?? null,
      });
    },
    async updateRouteStep(projectId, stepId, status, referenceFrameId, skipReason, notes) {
      return invoke<CaptureRoutePlan>("capture_update_route_step", {
        projectId,
        stepId,
        status,
        referenceFrameId: referenceFrameId ?? null,
        skipReason: skipReason ?? null,
        notes: notes ?? null,
      });
    },
    async setRoutePaused(projectId, paused) {
      return invoke<CaptureRoutePlan>("capture_set_route_paused", { projectId, paused });
    },
    async getNextViewpoint(projectId) {
      return invoke<NextViewpointSuggestion>("capture_get_next_viewpoint", { projectId });
    },
    async getLeaveAreaChecklist(projectId) {
      return invoke<LeaveAreaChecklist>("capture_get_leave_area_checklist", { projectId });
    },
  };
}

/**
 * Production fallback when native camera plugin is not linked.
 * Never fakes camera availability or captured frames.
 */
export function createUnavailableNativeBridge(): CapturePlatformBridge {
  const caps: DeviceCapabilities = {
    platform: "web-unlinked",
    tier: "unsupported",
    cameraPermission: "notDetermined",
    photoCapture: {
      available: false,
      reason: "当前构建未链接原生相机插件，仅可查看、整理和导出已有本地项目。",
    },
    videoCapture: { available: false, reason: "首版仅启用照片模式。" },
    cameraIntrinsics: { available: false, reason: "无原生相机内参。" },
    imu: { available: false, reason: "基础包不包含传感器轨迹。" },
    spatialTracking: { available: false, reason: "未检测到已验证的 AR 服务。" },
    depth: { available: false, reason: "无深度硬件或未验证。" },
    fileExport: { available: true, reason: null },
    hardwareVerified: false,
    isSimulator: false,
  };

  return {
    isTauriBackend: false,
    async getCapabilities() {
      return caps;
    },
    async requestCameraPermission() {
      return "denied";
    },
    async startPreview() {
      throw new Error("未链接原生相机插件，无法开启取景预览");
    },
    async stopPreview() {},
    async takeKeyframe() {
      throw new Error("未链接原生相机插件，无法拍摄照片");
    },
    async exportPackage(_projectId, projectName, sessionIds, frameCount, estimatedBytes) {
      return {
        status: "failed",
        frameCount,
        estimatedBytes,
        message: `请通过原生文件选择器完成「${projectName}」(${sessionIds.length} 个会话) 的 .gsCapture 导出。`,
      };
    },
    async getAvailableSpaceBytes() {
      return null;
    },
  };
}

/**
 * Clearly-labeled browser simulator strictly for local UI debugging.
 * Never used in production builds (`import.meta.env.DEV` guard).
 */
export function createDevSimulatorBridge(): CapturePlatformBridge {
  let permission: DeviceCapabilities["cameraPermission"] = "notDetermined";
  let seq = 0;

  return {
    isTauriBackend: false,
    async getCapabilities() {
      return {
        platform: "browser-dev-sim",
        tier: "photoOnly",
        cameraPermission: permission,
        photoCapture: { available: true, reason: null },
        videoCapture: { available: false, reason: "模拟模式仅支持基础拍照" },
        cameraIntrinsics: { available: false, reason: "模拟模式无标定内参" },
        imu: { available: false, reason: "模拟模式无 IMU" },
        spatialTracking: { available: false, reason: "模拟模式无 AR 追踪" },
        depth: { available: false, reason: "模拟模式无深度" },
        fileExport: { available: true, reason: null },
        hardwareVerified: false,
        isSimulator: true,
      };
    },
    async requestCameraPermission() {
      permission = "granted";
      return permission;
    },
    async startPreview() { return { mode: "visual", supportsAuto: true }; },
    async pollGuidance() {
      return {
        kind: seq ? "readyForCapture" : "needFirstFrame",
        headline: "模拟取景", reason: "开发模式",
        autoTriggerShutter: true, candidateId: String(seq + 1),
        autoDegraded: false, recommendedFps: 1,
      };
    },
    async stopPreview() {},
    async takeKeyframe() {
      seq += 1;
      return {
        frameId: String(seq).padStart(6, "0"),
        width: 4032,
        height: 3024,
        byteLen: 1_850_000,
        tUs: seq * 420_000,
      };
    },
    async exportPackage(_projectId, projectName, sessionIds, frameCount, estimatedBytes) {
      return {
        status: "succeeded",
        packageId: `pkg_sim_${Date.now().toString(36)}`,
        frameCount,
        estimatedBytes,
        targetLabel: `${projectName}.gsCapture`,
        message: `调试模拟：已生成 ${sessionIds.length} 个会话、${frameCount} 张照片的 v1 导出预览。`,
      };
    },
    async getAvailableSpaceBytes() {
      return 32 * 1024 * 1024 * 1024;
    },
  };
}

export function createCaptureBridge(): CapturePlatformBridge {
  if (isTauriRuntime()) {
    return createTauriCaptureBridge();
  }
  if (import.meta.env.DEV) {
    return createDevSimulatorBridge();
  }
  return createUnavailableNativeBridge();
}

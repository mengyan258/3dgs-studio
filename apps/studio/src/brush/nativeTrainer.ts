import { invoke } from "@tauri-apps/api/core";
import { listen, UnlistenFn } from "@tauri-apps/api/event";
import {
  ControlAck,
  MetricPoint,
  NativeEngineInfo,
  NativeTrainSession,
  NativeTrainStartRequest,
  PreviewConfig,
  ProcessLogPayload,
  TrainingStateEvent,
  TrainProgressPayload,
} from "../types";
import { DecodedPreviewFrame, decodePreviewFrame } from "./previewProtocol";

export interface WebGpuSupportInfo {
  supported: boolean;
  adapterName?: string;
  reason?: string;
}

export interface LiveBrushState {
  projectDir: string | null;
  isTraining: boolean;
  isPaused: boolean;
  phaseLabel: string;
  versionId: string | null;
  versionName: string | null;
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
  savingModel: boolean;
}

export interface BrushTrainerCallbacks {
  onStateChange: (state: LiveBrushState) => void;
  onProgress: (progress: TrainProgressPayload, metric: MetricPoint | undefined, projectDir: string) => void;
  onLog: (entry: ProcessLogPayload) => void;
  onFinished?: (plyPath: string, projectDir: string) => void;
  onError?: (message: string) => void;
}

export async function probeWebGpuSupport(): Promise<WebGpuSupportInfo> {
  if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
    return {
      supported: false,
      reason: "当前 WebView 未提供实时预览需要的 WebGPU 接口",
    };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) {
      return {
        supported: false,
        reason: "未检测到可用的 WebGPU 显卡渲染适配器 (requestAdapter 返回 null)",
      };
    }
    const info = (adapter as unknown as { info?: { device?: string; description?: string; vendor?: string } }).info;
    const adapterName =
      info?.description || info?.device || info?.vendor || "WebGPU High-Performance Adapter";
    return { supported: true, adapterName };
  } catch (err) {
    return { supported: false, reason: String(err) };
  }
}

export async function getNativeEngineInfo(): Promise<NativeEngineInfo> {
  return invoke<NativeEngineInfo>("get_native_engine_info");
}

export async function createRenderOnlyWebGpuDevice(): Promise<GPUDevice> {
  if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
    throw new Error("当前 WebView 未提供实时预览需要的 WebGPU 接口");
  }
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: "high-performance",
  });
  if (!adapter) {
    throw new Error("无法获取 WebGPU 显卡渲染适配器");
  }
  return adapter.requestDevice();
}

export const IDLE_BRUSH_STATE: LiveBrushState = {
  projectDir: null,
  isTraining: false,
  isPaused: false,
  phaseLabel: "空闲",
  versionId: null,
  versionName: null,
  splatCount: 0,
  gpuInUseBytes: null,
  gpuReservedBytes: null,
  gpuPeakInUseBytes: null,
  shDegree: 3,
  sceneScale: null,
  upAxis: null,
  trainViews: null,
  evalViews: null,
  lastPsnr: null,
  lastSsim: null,
  savingModel: false,
};

class NativeTrainerController {
  private sessionId: string | null = null;
  private lastEventSeq = 0n;
  private lastPreviewSeq = 0n;
  private previewInFlight = false;
  private previewEnabled = true;
  private pausedSnapshotFetched = false;
  private lastCurveSampleAt = 0;
  private lastStatus: string | null = null;
  private unlistenState: UnlistenFn | null = null;
  private listenPromise: Promise<void> | null = null;
  private listeners = new Set<BrushTrainerCallbacks>();
  private state: LiveBrushState = { ...IDLE_BRUSH_STATE };

  subscribe(cb: BrushTrainerCallbacks): () => void {
    this.listeners.add(cb);
    cb.onStateChange({ ...this.state });
    void this.ensureListening();
    return () => {
      this.listeners.delete(cb);
    };
  }

  getState(): LiveBrushState {
    return { ...this.state };
  }

  getSessionId(): string | null {
    return this.sessionId;
  }

  getStatus(): string | null {
    return this.lastStatus;
  }

  isPreviewEnabled(): boolean {
    return this.previewEnabled;
  }

  private updateState(patch: Partial<LiveBrushState>) {
    this.state = { ...this.state, ...patch };
    const snap = { ...this.state };
    for (const cb of this.listeners) {
      cb.onStateChange(snap);
    }
  }

  private emitLog(line: string, stream: "system" | "stdout" | "stderr" = "system") {
    const payload: ProcessLogPayload = { stage: "train", stream, line };
    for (const cb of this.listeners) {
      cb.onLog(payload);
    }
  }

  private emitProgress(progress: TrainProgressPayload, metric: MetricPoint | undefined, projectDir: string) {
    for (const cb of this.listeners) {
      cb.onProgress(progress, metric, projectDir);
    }
  }

  async ensureListening(): Promise<void> {
    if (this.unlistenState) return;
    if (!this.listenPromise) {
      this.listenPromise = listen<TrainingStateEvent>("training-state", (ev) => {
        this.applyRemoteState(ev.payload);
      })
        .then((fn) => {
          this.unlistenState = fn;
        })
        .catch(() => {
          this.listenPromise = null;
        });
    }
    return this.listenPromise;
  }

  private applyRemoteState(ev: TrainingStateEvent) {
    if (this.sessionId && ev.sessionId !== this.sessionId) {
      // Ignore stale events from previous sessions once a newer session is active,
      // unless we have no active session yet and backend is running.
      if (this.state.isTraining) return;
    }

    let seq = 0n;
    try {
      seq = BigInt(ev.eventSeq || "0");
    } catch {
      seq = 0n;
    }
    if (this.sessionId === ev.sessionId && seq <= this.lastEventSeq) {
      return;
    }
    if (this.sessionId !== ev.sessionId) {
      this.sessionId = ev.sessionId;
      this.lastPreviewSeq = 0n;
      this.pausedSnapshotFetched = false;
    }
    this.lastEventSeq = seq;
    this.lastStatus = ev.status;

    const isTerminal =
      ev.status === "completed" ||
      ev.status === "cancelled" ||
      ev.status === "failed" ||
      ev.status === "interrupted";
    const isPaused = ev.status === "paused" || ev.status === "pausing";
    if (!isPaused) {
      this.pausedSnapshotFetched = false;
    }

    this.updateState({
      projectDir: ev.projectDir,
      isTraining: !isTerminal,
      isPaused,
      phaseLabel: ev.phaseLabel || ev.status,
      versionId: ev.versionId,
      versionName: ev.versionName,
      splatCount: ev.splatCount,
      gpuInUseBytes: ev.gpuInUseBytes ?? null,
      gpuReservedBytes: ev.gpuReservedBytes ?? null,
      gpuPeakInUseBytes: ev.gpuPeakInUseBytes ?? null,
      shDegree: ev.shDegree,
      sceneScale: ev.sceneScale,
      upAxis: ev.upAxis,
      trainViews: ev.trainViews,
      evalViews: ev.evalViews,
      lastPsnr: ev.lastPsnr,
      lastSsim: ev.lastSsim,
      savingModel: ev.status === "exporting",
    });

    if (ev.iter > 0 || ev.status === "running" || ev.status === "completed") {
      const speed =
        ev.stepsPerSec !== null && Number.isFinite(ev.stepsPerSec)
          ? `${ev.stepsPerSec.toFixed(1)} it/s`
          : null;
      const eta =
        ev.etaSecs !== null && Number.isFinite(ev.etaSecs) ? formatEta(ev.etaSecs) : null;
      const progress: TrainProgressPayload = {
        step: ev.iter,
        totalSteps: ev.totalIters,
        percent: ev.percent,
        loss: null,
        psnr: ev.lastPsnr,
        iterMs: ev.iterMs,
        speed,
        eta,
        rawLine: `Step ${ev.iter}/${ev.totalIters}`,
      };
      const now = performance.now();
      let metric: MetricPoint | undefined;
      if (now - this.lastCurveSampleAt >= 1000 && ev.iter > 0) {
        this.lastCurveSampleAt = now;
        metric = {
          step: ev.iter,
          loss: null,
          psnr: ev.lastPsnr,
          iterMs: ev.iterMs,
        };
      }
      this.emitProgress(progress, metric, ev.projectDir);
    }

    if (ev.status === "completed" && ev.outputPlyPath) {
      for (const cb of this.listeners) {
        cb.onFinished?.(ev.outputPlyPath, ev.projectDir);
      }
    } else if (ev.status === "failed") {
      for (const cb of this.listeners) {
        cb.onError?.(ev.message);
      }
    }
  }

  async recoverState(sessionId?: string): Promise<TrainingStateEvent | null> {
    try {
      const snap = await invoke<TrainingStateEvent | null>("get_training_state", {
        sessionId: sessionId ?? this.sessionId,
      });
      if (snap) {
        this.applyRemoteState(snap);
      }
      return snap;
    } catch {
      return null;
    }
  }

  async startTraining(params: NativeTrainStartRequest): Promise<NativeTrainSession> {
    if (this.state.isTraining) {
      throw new Error("已有正在运行的原生训练任务");
    }

    await this.ensureListening();

    this.sessionId = null;
    this.lastEventSeq = 0n;
    this.lastPreviewSeq = 0n;
    this.pausedSnapshotFetched = false;
    this.lastCurveSampleAt = 0;
    this.lastStatus = "preparing";

    this.updateState({
      ...IDLE_BRUSH_STATE,
      projectDir: params.projectDir,
      isTraining: true,
      phaseLabel: "正在准备原生训练...",
    });

    try {
      const session = await invoke<NativeTrainSession>("start_native_training", {
        req: {
          ...params,
          previewEnabled: params.previewEnabled ?? this.previewEnabled,
          previewMaxPoints: params.previewMaxPoints ?? 100000,
          previewMaxHz: params.previewMaxHz ?? 1.0,
          previewMaxBytes: params.previewMaxBytes ?? 8 * 1024 * 1024,
        },
      });
      this.sessionId = session.sessionId;
      this.updateState({
        versionId: session.versionId,
        versionName: session.versionName,
      });
      await this.recoverState(session.sessionId);
      return session;
    } catch (err) {
      this.updateState({
        isTraining: false,
        isPaused: false,
        phaseLabel: "启动失败",
        savingModel: false,
      });
      throw err;
    }
  }

  async setPaused(nextPaused: boolean): Promise<void> {
    if (!this.sessionId || !this.state.isTraining) return;
    try {
      const ack = await invoke<ControlAck>(
        nextPaused ? "pause_training" : "resume_training",
        { sessionId: this.sessionId }
      );
      if (ack.state) {
        this.applyRemoteState(ack.state);
      }
    } catch (err) {
      this.emitLog(`[brush-native Error] 切换暂停状态失败: ${String(err)}`, "stderr");
    }
  }

  async cancelTraining(reason = "任务已由用户手动停止"): Promise<void> {
    if (!this.sessionId) return;
    try {
      const ack = await invoke<ControlAck>("cancel_training", {
        sessionId: this.sessionId,
        reason,
      });
      if (ack.state) {
        this.applyRemoteState(ack.state);
      }
    } catch (err) {
      this.emitLog(`[brush-native Error] 取消训练失败: ${String(err)}`, "stderr");
    }
  }

  async setPreviewEnabled(enabled: boolean): Promise<void> {
    if (enabled && !this.previewEnabled) this.pausedSnapshotFetched = false;
    this.previewEnabled = enabled;
    if (!this.sessionId || !this.state.isTraining) return;
    try {
      await invoke<PreviewConfig>("set_training_preview", {
        req: {
          sessionId: this.sessionId,
          enabled,
        },
      });
    } catch {
      // Session may have already finished
    }
  }

  async fetchNextPreviewFrame(): Promise<DecodedPreviewFrame | null> {
    if (!this.sessionId || !this.state.isTraining || !this.previewEnabled) {
      return null;
    }
    if (typeof document !== "undefined" && document.hidden) {
      return null;
    }
    if (this.state.isPaused && this.pausedSnapshotFetched) {
      return null;
    }
    if (this.previewInFlight) {
      return null;
    }

    const sid = this.sessionId;
    this.previewInFlight = true;
    try {
      const raw = await invoke<ArrayBuffer>("get_training_preview", {
        sessionId: sid,
        lastSeenSeq: Number(this.lastPreviewSeq),
      });
      if (!raw || raw.byteLength === 0) {
        return null;
      }
      if (this.sessionId !== sid) {
        return null;
      }
      const decoded = decodePreviewFrame(raw, sid);
      if (decoded.header.snapshotSeq <= this.lastPreviewSeq) {
        return null;
      }
      this.lastPreviewSeq = decoded.header.snapshotSeq;
      if (this.state.isPaused) {
        this.pausedSnapshotFetched = true;
      }
      return decoded;
    } catch (err) {
      this.emitLog(`[brush-native Preview] 丢弃异常预览帧: ${String(err)}`, "stderr");
      return null;
    } finally {
      this.previewInFlight = false;
    }
  }
}

export const nativeTrainer = new NativeTrainerController();

function formatEta(secs: number): string {
  if (!Number.isFinite(secs) || secs < 0) return "";
  const s = Math.round(secs);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

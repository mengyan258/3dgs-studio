import { invoke } from "@tauri-apps/api/core";
import type {
  BrushApp as BrushAppType,
  BrushMessage,
  Training as BrushTrainingType,
} from "../brush-wasm/brush_js";
import brushWasmManifest from "../brush-wasm/brush-wasm-manifest.json";
import {
  MetricPoint,
  ProcessLogPayload,
  TrainProgressPayload,
  WebTrainSession,
} from "../types";

export interface WebGpuSupportInfo {
  supported: boolean;
  adapterName?: string;
  reason?: string;
}

export interface WebTrainStartParams {
  projectDir: string;
  staticPort: number;
  geometryRunId: string | null;
  maskSetId: string | null;
  useMasks: boolean;
  maxIterations: number;
  maxResolution: number;
  maxSplats: number;
  shDegree: number;
  evalEvery: number;
  evalSplitEvery: number | null;
  extraArgs: string;
}

export interface LiveBrushState {
  isTraining: boolean;
  isPaused: boolean;
  phaseLabel: string;
  versionId: string | null;
  versionName: string | null;
  splatCount: number;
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
  onProgress: (progress: TrainProgressPayload, metric?: MetricPoint) => void;
  onLog: (entry: ProcessLogPayload) => void;
  onFinished?: (plyPath: string) => void;
  onError?: (message: string) => void;
}

interface SharedRuntime {
  adapter: GPUAdapter;
  adapterInfo: {
    vendor?: string;
    architecture?: string;
    device?: string;
    description?: string;
  };
  device: GPUDevice;
  app: BrushAppType;
}

let sharedRuntimePromise: Promise<SharedRuntime> | null = null;
let wasmModulePromise: Promise<typeof import("../brush-wasm/brush_js")> | null = null;

async function loadBrushModule() {
  if (!wasmModulePromise) {
    wasmModulePromise = import("../brush-wasm/brush_js");
  }
  return wasmModulePromise;
}

export async function probeWebGpuSupport(): Promise<WebGpuSupportInfo> {
  if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
    return {
      supported: false,
      reason: "当前 WebView2 环境未暴露 navigator.gpu（需要支持 WebGPU 的 Edge WebView2 运行时）",
    };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) {
      return {
        supported: false,
        reason: "未检测到可用的 WebGPU 显卡适配器 (requestAdapter 返回 null)",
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

export async function getSharedBrushRuntime(): Promise<SharedRuntime> {
  if (!sharedRuntimePromise) {
    sharedRuntimePromise = (async () => {
      if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
        throw new Error("当前 WebView2 不支持 WebGPU (navigator.gpu 不可用)");
      }
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance",
      });
      if (!adapter) {
        throw new Error("无法获取 WebGPU 显卡适配器");
      }

      const features = [...adapter.features].filter(
        (f) => f !== ("mappable-primary-buffers" as GPUFeatureName)
      ) as GPUFeatureName[];
      const requiredLimits: Record<string, number> = {};
      for (const k in adapter.limits) {
        const v = (adapter.limits as unknown as Record<string, number>)[k];
        if (typeof v === "number") requiredLimits[k] = v;
      }

      const device = await adapter.requestDevice({
        requiredFeatures: features,
        requiredLimits,
      });

      const mod = await loadBrushModule();
      const app = new mod.BrushApp();
      app.initExisting(adapter, device, device.queue);
      const rawInfo = (
        adapter as unknown as {
          info?: {
            vendor?: string;
            architecture?: string;
            device?: string;
            description?: string;
          };
        }
      ).info;
      const adapterInfo = {
        vendor: rawInfo?.vendor,
        architecture: rawInfo?.architecture,
        device: rawInfo?.device,
        description: rawInfo?.description,
      };
      return { adapter, adapterInfo, device, app };
    })().catch((err) => {
      sharedRuntimePromise = null;
      throw err;
    });
  }
  return sharedRuntimePromise;
}

class BrushTrainerController {
  private activeTraining: BrushTrainingType | null = null;
  private activeSession: WebTrainSession | null = null;
  private activeStaticPort: number | null = null;
  private paused = false;
  private resumeWaiter: (() => void) | null = null;
  private cancelRequested = false;
  private lastIter = 0;
  private lastPsnr: number | null = null;
  private listeners = new Set<BrushTrainerCallbacks>();

  private state: LiveBrushState = {
    isTraining: false,
    isPaused: false,
    phaseLabel: "空闲",
    versionId: null,
    versionName: null,
    splatCount: 0,
    shDegree: 3,
    sceneScale: null,
    upAxis: null,
    trainViews: null,
    evalViews: null,
    lastPsnr: null,
    lastSsim: null,
    savingModel: false,
  };

  subscribe(cb: BrushTrainerCallbacks): () => void {
    this.listeners.add(cb);
    cb.onStateChange({ ...this.state });
    return () => {
      this.listeners.delete(cb);
    };
  }

  getState(): LiveBrushState {
    return { ...this.state };
  }

  getCurrentTraining(): BrushTrainingType | null {
    return this.activeTraining;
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

  private emitProgress(progress: TrainProgressPayload, metric?: MetricPoint) {
    for (const cb of this.listeners) {
      cb.onProgress(progress, metric);
    }
  }

  setPaused(nextPaused: boolean) {
    if (!this.state.isTraining) return;
    this.paused = nextPaused;
    this.updateState({
      isPaused: nextPaused,
      phaseLabel: nextPaused ? "已暂停" : "正在训练",
    });
    this.emitLog(nextPaused ? "[brush-js] 训练已暂停" : "[brush-js] 恢复训练");
    if (!nextPaused && this.resumeWaiter) {
      this.resumeWaiter();
      this.resumeWaiter = null;
    }
  }

  async cancelTraining(reason = "任务已由用户手动停止") {
    if (!this.state.isTraining && !this.activeTraining && !this.activeSession) {
      return;
    }
    this.cancelRequested = true;
    if (this.resumeWaiter) {
      this.resumeWaiter();
      this.resumeWaiter = null;
    }
    this.paused = false;

    const training = this.activeTraining;
    this.activeTraining = null;
    if (training) {
      try {
        training.free();
      } catch {
        // ignore
      }
    }

    const session = this.activeSession;
    this.activeSession = null;
    this.updateState({
      isTraining: false,
      isPaused: false,
      phaseLabel: "已停止",
      savingModel: false,
    });
    this.emitLog(`[brush-js] ${reason}`);

    if (session) {
      try {
        await invoke("abort_web_train", {
          req: {
            projectDir: this.lastProjectDir,
            versionId: session.versionId,
            modelDir: session.modelDir,
            runDir: session.runDir,
            status: "cancelled",
            message: reason,
          },
        });
      } catch (err) {
        this.emitLog(`[brush-js Error] 清理已取消训练会话失败: ${String(err)}`, "stderr");
      }
    }
  }

  private lastProjectDir = "";

  async startTraining(params: WebTrainStartParams): Promise<void> {
    if (this.state.isTraining) {
      throw new Error("已有正在运行的 WebGPU 训练任务");
    }

    this.cancelRequested = false;
    this.paused = false;
    this.lastIter = 0;
    this.lastPsnr = null;
    this.lastProjectDir = params.projectDir;
    this.activeStaticPort = params.staticPort;

    this.updateState({
      isTraining: true,
      isPaused: false,
      phaseLabel: "初始化 WebGPU...",
      splatCount: 0,
      sceneScale: null,
      upAxis: null,
      trainViews: null,
      evalViews: null,
      lastPsnr: null,
      lastSsim: null,
      savingModel: false,
    });

    let session: WebTrainSession | null = null;
    const trainStartedMs = performance.now();
    const requestedParams = {
      geometryRunId: params.geometryRunId,
      maskSetId: params.maskSetId,
      useMasks: params.useMasks,
      maxIterations: params.maxIterations,
      maxResolution: params.maxResolution,
      maxSplats: params.maxSplats,
      shDegree: params.shDegree,
      evalEvery: params.evalEvery,
      evalSplitEvery: params.evalSplitEvery,
      extraArgs: params.extraArgs,
    };
    let capturedInitialConfig: Record<string, unknown> | null = null;
    let capturedResolvedConfig: Record<string, unknown> | null = null;

    try {
      const runtime = await getSharedBrushRuntime();
      const mod = await loadBrushModule();

      this.updateState({ phaseLabel: "正在物化隔离数据集..." });
      session = await invoke<WebTrainSession>("prepare_web_train", {
        req: {
          projectDir: params.projectDir,
          geometryRunId: params.geometryRunId,
          maskSetId: params.maskSetId,
          useMasks: params.useMasks,
          requestedParams,
          webgpuAdapter: runtime.adapterInfo,
        },
      });
      this.activeSession = session;

      this.updateState({
        versionId: session.versionId,
        versionName: session.versionName,
        phaseLabel: "正在传输数据集到 WASM VFS...",
      });

      const datasetUrl = `http://127.0.0.1:${params.staticPort}/dataset.zip?dir=${encodeURIComponent(
        session.inputDatasetDir
      )}`;
      this.emitLog(
        `[brush-js] 开始加载数据集 ${session.versionName} (${session.versionId}) -> ${datasetUrl}`
      );

      if (this.cancelRequested) {
        throw new Error("训练已取消");
      }

      const currentSession = session;
      let configPersistError: Error | null = null;
      const training = runtime.app.startTrainingFromUrl(
        datasetUrl,
        async (initialConfig: Record<string, unknown>) => {
          if (this.cancelRequested) return null;
          capturedInitialConfig = { ...initialConfig };
          const nextConfig: Record<string, unknown> = {
            ...initialConfig,
            "total-train-iters": params.maxIterations,
            "max-resolution": params.maxResolution,
            "max-splats": params.maxSplats,
            "sh-degree": params.shDegree,
            "eval-every": params.evalEvery,
            "invert-masks": false,
            "rerun-enabled": false,
          };
          if (params.evalSplitEvery && params.evalSplitEvery > 0) {
            nextConfig["eval-split-every"] = params.evalSplitEvery;
          }
          applyExtraCliArgs(nextConfig, params.extraArgs);
          capturedResolvedConfig = { ...nextConfig };
          try {
            await invoke("update_web_train_config", {
              req: {
                runDir: currentSession.runDir,
                modelDir: currentSession.modelDir,
                requestedParams,
                initialBrushConfig: capturedInitialConfig,
                resolvedBrushConfig: capturedResolvedConfig,
                webgpuAdapter: runtime.adapterInfo,
              },
            });
          } catch (persistErr) {
            const msg = `保存训练配置失败: ${String(persistErr)}`;
            configPersistError = new Error(msg);
            this.emitLog(`[brush-js Error] ${msg}`, "stderr");
            return null;
          }
          this.emitLog(
            `[brush-js] 训练参数: steps=${nextConfig["total-train-iters"]}, maxRes=${nextConfig["max-resolution"]}, maxSplats=${nextConfig["max-splats"]}, sh=${nextConfig["sh-degree"]}, evalSplit=${nextConfig["eval-split-every"] ?? "off"}`
          );
          this.updateState({ phaseLabel: "正在加载图像、点云并编译 WebGPU 着色器..." });
          return nextConfig;
        }
      );

      this.activeTraining = training;
      await this.pumpLoop(
        training,
        session,
        mod.BrushMessageKind,
        params.maxIterations,
        () => ({
          requestedParams,
          initialBrushConfig: capturedInitialConfig,
          resolvedBrushConfig: capturedResolvedConfig,
          webGpuAdapter: runtime.adapterInfo,
          elapsedSecs: Number(((performance.now() - trainStartedMs) / 1000).toFixed(2)),
        }),
        () => configPersistError
      );
    } catch (err) {
      const msg = String(err);
      if (!this.cancelRequested) {
        this.emitLog(`[brush-js Error] ${msg}`, "stderr");
        for (const cb of this.listeners) {
          cb.onError?.(msg);
        }
        if (session && this.activeSession === session) {
          await invoke("abort_web_train", {
            req: {
              projectDir: params.projectDir,
              versionId: session.versionId,
              modelDir: session.modelDir,
              runDir: session.runDir,
              status: "failed",
              message: `WebGPU 训练失败: ${msg}`,
            },
          }).catch((abortErr) => {
            this.emitLog(`[brush-js Error] 清理失败训练会话失败: ${String(abortErr)}`, "stderr");
          });
        }
      }
      if (this.activeTraining) {
        try {
          this.activeTraining.free();
        } catch {
          // ignore
        }
        this.activeTraining = null;
      }
      this.activeSession = null;
      this.updateState({
        isTraining: false,
        isPaused: false,
        phaseLabel: this.cancelRequested ? "已取消" : "训练失败",
        savingModel: false,
      });
      if (!this.cancelRequested) {
        throw err;
      }
    }
  }

  private async pumpLoop(
    training: BrushTrainingType,
    session: WebTrainSession,
    Kind: typeof import("../brush-wasm/brush_js").BrushMessageKind,
    totalSteps: number,
    getRunMetadata: () => {
      requestedParams: Record<string, unknown>;
      initialBrushConfig: Record<string, unknown> | null;
      resolvedBrushConfig: Record<string, unknown> | null;
      webGpuAdapter: Record<string, unknown>;
      elapsedSecs: number;
    },
    getConfigPersistError: () => Error | null
  ) {
    const STEPS_PER_BATCH = 5;
    let isFirstBatch = true;
    let lastSampleTime = performance.now();
    let lastSampleIter = 0;
    let finishedNormally = false;

    while (true) {
      while (this.paused) {
        await new Promise<void>((resolve) => {
          this.resumeWaiter = resolve;
        });
      }

      if (this.cancelRequested || this.activeTraining !== training) {
        return;
      }

      const batchSteps = isFirstBatch ? 1 : STEPS_PER_BATCH;
      isFirstBatch = false;
      const msgs = await training.trainSteps(batchSteps);
      const persistErr = getConfigPersistError();
      if (persistErr) {
        throw persistErr;
      }
      if (this.cancelRequested || this.activeTraining !== training) {
        return;
      }
      if (msgs.length === 0) {
        finishedNormally = true;
        break;
      }

      for (const msg of msgs) {
        this.handleBrushMessage(
          msg,
          Kind,
          totalSteps,
          () => {
            const now = performance.now();
            const dtMs = now - lastSampleTime;
            const dIter = (msg.iter ?? this.lastIter) - lastSampleIter;
            if (dtMs > 250 && dIter > 0) {
              const iterMs = dtMs / dIter;
              const sps = (dIter * 1000) / dtMs;
              lastSampleTime = now;
              lastSampleIter = msg.iter ?? this.lastIter;
              return { iterMs, sps };
            }
            return null;
          }
        );
        if (msg.kind === Kind.DoneTraining) {
          finishedNormally = true;
        }
        msg.free();
      }

      if (finishedNormally) {
        break;
      }
    }

    if (this.cancelRequested || this.activeTraining !== training) {
      return;
    }

    // Export final splats to PLY and persist to project model_versions
    this.updateState({ phaseLabel: "正在导出并保存 PLY 模型...", savingModel: true });
    this.emitLog("[brush-js] 训练迭代完成，正在从 WebGPU Buffer 导出最终 PLY...");

    const splats = training.currentSplats();
    if (!splats || splats.numSplats === 0) {
      throw new Error("训练结束但未生成任何高斯点 (splats 为空)");
    }

    const metaSnapshot = getRunMetadata();
    const finalSplatCount = splats.numSplats;
    const finalShDegree = splats.shDegree;
    const plyBytes = await splats.exportPly();
    splats.free();

    const saveUrl = `http://127.0.0.1:${this.activeStaticPort}/save-ply?path=${encodeURIComponent(
      session.plyPath
    )}`;
    const saveBody = new Uint8Array(plyBytes.byteLength);
    saveBody.set(plyBytes);
    const resp = await fetch(saveUrl, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: saveBody,
    });
    if (!resp.ok) {
      const text = await resp.text();
      throw new Error(`保存 PLY 失败 (${resp.status}): ${text}`);
    }

    this.emitLog(
      `[brush-js] 已保存模型 (${(plyBytes.byteLength / (1024 * 1024)).toFixed(2)} MB): ${session.plyPath}`
    );

    const trainConfigRecord = {
      requestedParams: metaSnapshot.requestedParams,
      initialBrushConfig: metaSnapshot.initialBrushConfig,
      resolvedBrushConfig: metaSnapshot.resolvedBrushConfig,
      webGpuAdapter: metaSnapshot.webGpuAdapter,
      elapsedSecs: metaSnapshot.elapsedSecs,
      finalSplatCount,
      finalShDegree,
      trainViews: this.state.trainViews,
      evalViews: this.state.evalViews,
      sceneScale: this.state.sceneScale,
      upAxis: this.state.upAxis,
      lastPsnr: this.state.lastPsnr,
      lastSsim: this.state.lastSsim,
    };

    let mergedToolVersions: Record<string, unknown> = {};
    if (session.toolVersionsJson) {
      try {
        mergedToolVersions = JSON.parse(session.toolVersionsJson) as Record<string, unknown>;
      } catch {
        mergedToolVersions = {};
      }
    }
    mergedToolVersions = {
      ...mergedToolVersions,
      brushVersion: `${brushWasmManifest.crateName} ${brushWasmManifest.crateVersion} (WebGPU / ${brushWasmManifest.upstreamCommit.slice(0, 7)})`,
      brushWasm: brushWasmManifest,
      webGpuAdapter: metaSnapshot.webGpuAdapter,
      requestedParams: metaSnapshot.requestedParams,
      resolvedBrushConfig: metaSnapshot.resolvedBrushConfig,
      elapsedSecs: metaSnapshot.elapsedSecs,
      finalSplatCount,
      lastPsnr: this.state.lastPsnr,
      lastSsim: this.state.lastSsim,
    };

    await invoke("complete_web_train", {
      req: {
        projectDir: this.lastProjectDir,
        versionId: session.versionId,
        versionName: session.versionName,
        runDir: session.runDir,
        modelDir: session.modelDir,
        plyPath: session.plyPath,
        totalSteps: this.lastIter || totalSteps,
        finalLoss: null,
        geometryRunId: session.geometryRunId,
        maskSetId: session.maskSetId,
        datasetSummaryJson: session.datasetSummaryJson,
        toolVersionsJson: JSON.stringify(mergedToolVersions),
        trainConfig: trainConfigRecord,
      },
    });

    try {
      training.free();
    } catch {
      // ignore
    }
    this.activeTraining = null;
    this.activeSession = null;
    this.updateState({
      isTraining: false,
      isPaused: false,
      phaseLabel: "训练完成",
      savingModel: false,
    });
    for (const cb of this.listeners) {
      cb.onFinished?.(session.plyPath);
    }
  }

  private handleBrushMessage(
    msg: BrushMessage,
    Kind: typeof import("../brush-wasm/brush_js").BrushMessageKind,
    totalSteps: number,
    samplePerf: () => { iterMs: number; sps: number } | null
  ) {
    switch (msg.kind) {
      case Kind.NewProcess:
        this.updateState({ phaseLabel: "正在启动 Brush WASM..." });
        break;
      case Kind.StartLoading:
        this.updateState({ phaseLabel: `正在加载数据集 (${msg.name ?? ""})...` });
        this.emitLog(`[brush-js] 正在解析数据集: ${msg.name ?? ""}`);
        break;
      case Kind.DatasetLoaded: {
        const tv = msg.trainViews ?? 0;
        const ev = msg.evalViews ?? 0;
        this.updateState({ trainViews: tv, evalViews: ev, phaseLabel: "初始化高斯点云..." });
        this.emitLog(`[brush-js] 数据集就绪: ${tv} 训练视角 / ${ev} 验证视角`);
        break;
      }
      case Kind.SplatsUpdated: {
        const patch: Partial<LiveBrushState> = {};
        if (msg.numSplats !== undefined) patch.splatCount = msg.numSplats;
        if (msg.shDegree !== undefined) patch.shDegree = msg.shDegree;
        if (msg.sceneScale !== undefined) patch.sceneScale = msg.sceneScale;
        const up = msg.upAxis;
        if (up && up.length === 3) patch.upAxis = [up[0], up[1], up[2]];
        this.updateState(patch);
        break;
      }
      case Kind.DoneLoading:
        this.updateState({ phaseLabel: "正在训练 (WebGPU)" });
        this.emitLog("[brush-js] 初始高斯点云已上传至 WebGPU，开始迭代优化");
        break;
      case Kind.TrainStep: {
        const step = msg.iter ?? this.lastIter;
        this.lastIter = step;
        const pct = totalSteps > 0 ? Math.min(100, (step / totalSteps) * 100) : 0;
        const perf = samplePerf();
        const remaining = totalSteps > step && perf ? ((totalSteps - step) / perf.sps) : null;
        const payload: TrainProgressPayload = {
          step,
          totalSteps,
          percent: pct,
          loss: null,
          psnr: this.lastPsnr,
          iterMs: perf ? perf.iterMs : null,
          speed: perf ? `${perf.sps.toFixed(1)} it/s` : null,
          eta: remaining !== null ? formatEta(remaining) : null,
          rawLine: `Step ${step}/${totalSteps}`,
        };
        const metric: MetricPoint | undefined = perf
          ? { step, loss: null, psnr: this.lastPsnr, iterMs: perf.iterMs }
          : undefined;
        this.emitProgress(payload, metric);
        break;
      }
      case Kind.RefineStep:
        if (msg.numSplats !== undefined) {
          this.updateState({ splatCount: msg.numSplats });
        }
        break;
      case Kind.EvalResult: {
        const psnr = msg.psnr ?? null;
        const ssim = msg.ssim ?? null;
        this.lastPsnr = psnr;
        this.updateState({ lastPsnr: psnr, lastSsim: ssim });
        this.emitLog(
          `[brush-js Eval @ ${msg.iter ?? 0}] PSNR=${psnr?.toFixed(2) ?? "—"} dB, SSIM=${
            ssim?.toFixed(3) ?? "—"
          }`,
          "stdout"
        );
        break;
      }
      case Kind.DoneTraining:
        this.updateState({ phaseLabel: "正在导出模型..." });
        break;
      case Kind.Warning:
        if (msg.text) {
          this.emitLog(`[brush-js Warning] ${msg.text}`, "stderr");
        }
        break;
    }
  }
}

export const brushTrainer = new BrushTrainerController();

function formatEta(secs: number): string {
  if (!Number.isFinite(secs) || secs < 0) return "";
  const s = Math.round(secs);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

function applyExtraCliArgs(cfg: Record<string, unknown>, extraArgs: string) {
  const tokens = extraArgs.trim().split(/\s+/).filter(Boolean);
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (!tok.startsWith("--")) continue;
    const eqIdx = tok.indexOf("=");
    let key: string;
    let rawVal: string | null = null;
    if (eqIdx >= 0) {
      key = tok.slice(2, eqIdx);
      rawVal = tok.slice(eqIdx + 1);
    } else {
      key = tok.slice(2);
      const next = tokens[i + 1];
      if (next && !next.startsWith("--")) {
        rawVal = next;
        i++;
      }
    }
    if (!key) continue;
    if (rawVal === null) {
      cfg[key] = true;
    } else if (rawVal === "true") {
      cfg[key] = true;
    } else if (rawVal === "false") {
      cfg[key] = false;
    } else if (!Number.isNaN(Number(rawVal)) && rawVal.trim() !== "") {
      cfg[key] = Number(rawVal);
    } else {
      cfg[key] = rawVal;
    }
  }
}

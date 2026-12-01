/* tslint:disable */
/* eslint-disable */
/**
 * The `ReadableStreamType` enum.
 *
 * *This API requires the following crate features to be activated: `ReadableStreamType`*
 */

export type ReadableStreamType = "bytes";

/**
 * Owns the Brush runtime state (wgpu device, panic hook, etc.). Holds nothing
 * per-training-run — each [`Self::start_training_from_directory`] call
 * returns a fresh [`Training`] you drive yourself.
 */
export class BrushApp {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Initialize Brush against an existing `(GPUAdapter, GPUDevice, GPUQueue)`
     * triple. Use this when the host app already has a WebGPU device and
     * wants Brush to train on the same one — splat buffers exposed via
     * [`BrushSplats::buffers`] then bind directly into the host's render
     * pipelines without copies.
     */
    initExisting(adapter: any, device: any, queue: any): void;
    /**
     * Initialize Brush with its own internal `GPUDevice`.
     */
    init(): Promise<void>;
    /**
     * Construct a `BrushApp`. Installs the wasm panic hook + logger and
     * applies the global `CubeCL` config. You must `await app.init()`
     * (or call `app.initExisting(...)`) before starting any training.
     */
    constructor();
    /**
     * Start training from a directory picked via `window.showDirectoryPicker()`.
     *
     * `config_fn` is called once with the initial [`TrainStreamConfig`] —
     * loaded from `args.txt` in the chosen directory if present, defaults
     * otherwise — serialized as a plain JS object. It must return a Promise
     * resolving to the final config (or `null` to abort).
     *
     * The returned [`Training`] owns the underlying message stream. Drive it
     * with `await training.trainSteps(N)`. To cancel, just drop it
     * (`training.free()` synchronously, or let GC do it eventually) — Rust's
     * normal future cancellation tears down any pending Burn work.
     *
     * To pause, just stop pumping; the training loop back-pressures
     * because nothing is consuming messages.
     */
    startTrainingFromDirectory(handle: FileSystemDirectoryHandle, config_fn: Function): Training;
    /**
     * Start training from an HTTP/HTTPS URL (e.g. a local dataset `.zip` served by Tauri).
     */
    startTrainingFromUrl(url: string, config_fn: Function): Training;
}

/**
 * Opaque wrapper around the Rust [`ProcessMessage`] enum.
 */
export class BrushMessage {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    readonly elapsedMs: number | undefined;
    readonly evalViews: number | undefined;
    readonly iter: number | undefined;
    readonly kind: BrushMessageKind;
    readonly name: string | undefined;
    readonly numSplats: number | undefined;
    readonly psnr: number | undefined;
    readonly sceneScale: number | undefined;
    readonly shDegree: number | undefined;
    readonly ssim: number | undefined;
    readonly text: string | undefined;
    readonly trainViews: number | undefined;
    readonly upAxis: Float32Array | undefined;
}

export enum BrushMessageKind {
    NewProcess = 0,
    StartLoading = 1,
    SplatsUpdated = 2,
    DatasetLoaded = 3,
    TrainStep = 4,
    RefineStep = 5,
    EvalResult = 6,
    DoneTraining = 7,
    DoneLoading = 8,
    Warning = 9,
}

/**
 * Snapshot of the GPU buffers backing a [`BrushSplats`]. All three buffers
 * live on the [`GPUDevice`] Brush is training on, so they can be bound
 * directly to render pipelines on that same device with no copies.
 */
export class BrushSplatBuffers {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Per-splat raw (pre-sigmoid) opacities `[N]`.
     */
    readonly rawOpacities: any;
    /**
     * Spherical-harmonics coefficients `[N, n_coeffs, 3]`, where
     * `n_coeffs = (sh_degree + 1)^2`.
     */
    readonly shCoeffs: any;
    /**
     * Packed `[N, 10]` `GPUBuffer`. Each row is
     * `means(3) | rotation_xyzw(4) | log_scales(3)`, stride 40 bytes.
     * Bind as a vertex buffer with attributes at offsets 0 / 12 / 28.
     */
    readonly transforms: any;
}

export class BrushSplats {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * All three GPU buffers backing this snapshot. Returns `null` if Brush
     * isn't running on the WebGPU backend.
     */
    buffers(): BrushSplatBuffers | undefined;
    /**
     * Serialize this splat snapshot into a binary PLY buffer (`Uint8Array`).
     */
    exportPly(): Promise<Uint8Array>;
    readonly numSplats: number;
    readonly shDegree: number;
}

export class IntoUnderlyingByteSource {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    cancel(): void;
    pull(controller: ReadableByteStreamController): Promise<any>;
    start(controller: ReadableByteStreamController): void;
    readonly autoAllocateChunkSize: number;
    readonly type: ReadableStreamType;
}

export class IntoUnderlyingSink {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    abort(reason: any): Promise<any>;
    close(): Promise<any>;
    write(chunk: any): Promise<any>;
}

export class IntoUnderlyingSource {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    cancel(): void;
    pull(controller: ReadableStreamDefaultController): Promise<any>;
}

/**
 * A single training run. Owns the underlying brush-process stream + splat
 * view; dropping it cancels the run.
 */
export class Training {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Snapshot the current splats. Returns `null` if no splats have been
     * produced yet.
     */
    currentSplats(): BrushSplats | undefined;
    /**
     * Drive the training stream until `steps` `TrainStep` events have been
     * emitted (or the stream ends), and return every message produced along
     * the way.
     *
     * On the first call this also yields the loading-phase messages
     * (`StartLoading`, `Dataset`, initial `SplatsUpdated`, `DoneLoading`,
     * then the first `steps` `TrainStep`s). Returns an empty array when
     * the stream is fully exhausted — that's the JS host's "stop pumping"
     * signal.
     *
     * Internal `TrainConfig` echoes are filtered (implementation detail of
     * brush-process). Errors propagate as a Promise rejection; messages
     * collected before the error are dropped — re-stream a fresh
     * [`Training`] if recovery is needed.
     */
    trainSteps(steps: number): Promise<BrushMessage[]>;
}

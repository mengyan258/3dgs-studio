import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";
import {
  BarChart3,
  Box,
  CheckCircle2,
  Filter,
  FolderOpen,
  Move3d,
  Redo2,
  RefreshCw,
  RotateCcw,
  Save,
  SaveAll,
  Scissors,
  SquareDashed,
  Trash2,
  Undo2,
} from "lucide-react";
import {
  CropBox,
  MarqueeDeleteAction,
  MarqueeStep,
  PlyStats,
  PlyTransform,
  ProcessPlyResponse,
  ProcessPlyResult,
} from "../types";
import {
  attachFirstPersonControls,
  setSplatNavigationScale,
  CoordMode,
  createSplatViewer,
  disposeSplatViewer,
  formatBytes,
  frameViewerToBounds,
  getCameraUpVec,
  getInitCameraPos,
  inferSceneFormat,
  initializeModelView,
} from "../utils/splatViewerUtils";
import { useModelInitialView } from "../utils/useModelInitialView";
import { InitialViewControls } from "./InitialViewControls";
import { ProcessTab } from "../utils/hashRouter";

interface ModelProcessViewportProps {
  projectDir: string;
  staticPort: number | null;
  activeModelPath: string;
  activeTab: ProcessTab;
  onTabChange: (tab: ProcessTab) => void;
  onModelPathChange: (path: string) => void;
  onProjectMutated: () => void;
  onSystemLog: (msg: string) => void;
}

interface EditorSnapshot {
  enableCrop: boolean;
  cropBox: CropBox;
  minOpacityProb: number;
  useMaxScale: boolean;
  maxScaleExp: number;
  useMinScale: boolean;
  minScaleExp: number;
  useOutlierFilter: boolean;
  outlierSigma: number;
  transform: PlyTransform;
  deleteActions: MarqueeDeleteAction[];
}

const DEFAULT_TRANSFORM: PlyTransform = {
  translate: [0, 0, 0],
  rotateDeg: [0, 0, 0],
  scale: 1,
};

function makeInitialEditorState(s?: PlyStats | null): EditorSnapshot {
  return {
    enableCrop: false,
    cropBox: s
      ? {
          minX: Number(s.minX.toFixed(2)),
          maxX: Number(s.maxX.toFixed(2)),
          minY: Number(s.minY.toFixed(2)),
          maxY: Number(s.maxY.toFixed(2)),
          minZ: Number(s.minZ.toFixed(2)),
          maxZ: Number(s.maxZ.toFixed(2)),
        }
      : { minX: -5, maxX: 5, minY: -5, maxY: 5, minZ: -5, maxZ: 5 },
    minOpacityProb: 0,
    useMaxScale: false,
    maxScaleExp: s
      ? s.p99ScaleExp > 0
        ? Number(s.p99ScaleExp.toFixed(4))
        : Number(s.maxScaleExp.toFixed(4)) || 1
      : 1,
    useMinScale: false,
    minScaleExp: 0.0001,
    useOutlierFilter: false,
    outlierSigma: 3.0,
    transform: { ...DEFAULT_TRANSFORM, translate: [0, 0, 0], rotateDeg: [0, 0, 0] },
    deleteActions: [],
  };
}

function snapshotsEqual(a: EditorSnapshot, b: EditorSnapshot): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

export const ModelProcessViewport: React.FC<ModelProcessViewportProps> = ({
  projectDir,
  staticPort,
  activeModelPath,
  activeTab,
  onTabChange: setActiveTab,
  onModelPathChange,
  onProjectMutated,
  onSystemLog,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<GaussianSplats3D.Viewer | null>(null);
  const cropGroupRef = useRef<THREE.Group | null>(null);
  const boxHelperRef = useRef<THREE.Box3Helper | null>(null);
  const statsRef = useRef<PlyStats | null>(null);
  const hasFramedRef = useRef(false);
  const viewerReadyRef = useRef(false);

  const [stats, setStats] = useState<PlyStats | null>(null);
  const [loadingStats, setLoadingStats] = useState(false);
  const [loadingModel, setLoadingModel] = useState(false);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const initialViewController = useModelInitialView(projectDir, activeModelPath, onSystemLog);
  const {
    coordMode, setCoordMode, flipX180, setFlipX180, initialViewRef, ready: initialViewReady,
  } = initialViewController;
  const [reloadNonce, setReloadNonce] = useState(0);

  // Unified In-Memory Editor State + Undo/Redo History
  const [editor, setEditor] = useState<EditorSnapshot>(() => makeInitialEditorState(null));
  const [undoStack, setUndoStack] = useState<EditorSnapshot[]>([]);
  const [redoStack, setRedoStack] = useState<EditorSnapshot[]>([]);
  const baselineRef = useRef<EditorSnapshot>(makeInitialEditorState(null));
  const dragStartSnapRef = useRef<EditorSnapshot | null>(null);

  const [saving, setSaving] = useState(false);
  const [lastResult, setLastResult] = useState<ProcessPlyResult | null>(null);

  // 2D Screen-space Marquee Selection state (ephemeral selection before Delete)
  const [marqueeMode, setMarqueeMode] = useState(false);
  const [selectCombineOp, setSelectCombineOp] = useState<"replace" | "add" | "subtract">("replace");
  const [selectionSteps, setSelectionSteps] = useState<MarqueeStep[]>([]);
  const [selectedCount, setSelectedCount] = useState(0);
  const [previewKeptCount, setPreviewKeptCount] = useState<number | null>(null);
  const [marqueeDrag, setMarqueeDrag] = useState<{
    startX: number;
    startY: number;
    curX: number;
    curY: number;
    effectiveOp: "replace" | "add" | "subtract";
  } | null>(null);

  const origColorsRef = useRef<Uint8Array | null>(null);
  const origMaxScalesRef = useRef<Float32Array | null>(null);
  const worldTransformRef = useRef<{
    pos: THREE.Vector3;
    quat: THREE.Quaternion;
    scale: number;
  }>({
    pos: new THREE.Vector3(),
    quat: new THREE.Quaternion(),
    scale: 1,
  });

  const isPly = activeModelPath.toLowerCase().endsWith(".ply");
  const isDirty = useMemo(() => !snapshotsEqual(editor, baselineRef.current), [editor]);

  // Discrete commit helper (every step is pushed to undoStack)
  const commitEdit = useCallback((updater: (prev: EditorSnapshot) => EditorSnapshot) => {
    setEditor((prev) => {
      const next = updater(prev);
      if (snapshotsEqual(prev, next)) return prev;
      setUndoStack((u) => [...u.slice(-79), prev]);
      setRedoStack([]);
      return next;
    });
  }, []);

  // Slider drag helpers: smooth live update + 1 single undo step on release
  const beginSliderDrag = useCallback(() => {
    if (!dragStartSnapRef.current) {
      dragStartSnapRef.current = editor;
    }
  }, [editor]);

  const endSliderDrag = useCallback(() => {
    const startSnap = dragStartSnapRef.current;
    dragStartSnapRef.current = null;
    if (!startSnap) return;
    setEditor((curr) => {
      if (!snapshotsEqual(startSnap, curr)) {
        setUndoStack((u) => [...u.slice(-79), startSnap]);
        setRedoStack([]);
      }
      return curr;
    });
  }, []);

  const handleUndo = useCallback(() => {
    if (selectionSteps.length > 0) {
      setSelectionSteps((prev) => prev.slice(0, -1));
      return;
    }
    setUndoStack((prevUndo) => {
      if (prevUndo.length === 0) return prevUndo;
      const target = prevUndo[prevUndo.length - 1];
      setEditor((curr) => {
        setRedoStack((r) => [...r, curr]);
        return target;
      });
      return prevUndo.slice(0, -1);
    });
  }, [selectionSteps.length]);

  const handleRedo = useCallback(() => {
    setRedoStack((prevRedo) => {
      if (prevRedo.length === 0) return prevRedo;
      const target = prevRedo[prevRedo.length - 1];
      setEditor((curr) => {
        setUndoStack((u) => [...u.slice(-79), curr]);
        return target;
      });
      return prevRedo.slice(0, -1);
    });
  }, []);

  // Analyze PLY stats whenever model path or reloadNonce changes
  useEffect(() => {
    let cancelled = false;
    hasFramedRef.current = false;
    setStats(null);
    statsRef.current = null;
    setSelectionSteps([]);
    setSelectedCount(0);
    setPreviewKeptCount(null);
    origColorsRef.current = null;
    origMaxScalesRef.current = null;

    if (!activeModelPath || !isPly) {
      setLoadingStats(false);
      const empty = makeInitialEditorState(null);
      baselineRef.current = empty;
      setEditor(empty);
      setUndoStack([]);
      setRedoStack([]);
      return;
    }

    setLoadingStats(true);
    invoke<PlyStats>("get_ply_stats", { path: activeModelPath })
      .then((s) => {
        if (cancelled) return;
        setStats(s);
        statsRef.current = s;
        const init = makeInitialEditorState(s);
        baselineRef.current = init;
        setEditor(init);
        setUndoStack([]);
        setRedoStack([]);
      })
      .catch((err) => {
        if (!cancelled) onSystemLog(`[Process] 读取模型统计信息失败: ${String(err)}`);
      })
      .finally(() => { if (!cancelled) setLoadingStats(false); });
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeModelPath, isPly, reloadNonce, onSystemLog]);

  // Mount Viewer with dynamicScene=true and alphaThreshold=0 so all in-memory filters preview accurately
  useEffect(() => {
    if (!activeModelPath || !staticPort || !containerRef.current || !initialViewReady) {
      return;
    }

    let disposed = false;
    let detachWalk: (() => void) | null = null;
    viewerReadyRef.current = false;
    hasFramedRef.current = false;
    setLoadingModel(true);
    setViewerError(null);

    const container = containerRef.current;

    const threeScene = new THREE.Scene();
    threeScene.background = new THREE.Color("#0b0f17");

    const grid = new THREE.GridHelper(20, 20, 0x334155, 0x1e293b);
    threeScene.add(grid);

    const axes = new THREE.AxesHelper(1.5);
    threeScene.add(axes);

    const cropGroup = new THREE.Group();
    threeScene.add(cropGroup);
    cropGroupRef.current = cropGroup;

    const box3 = new THREE.Box3(
      new THREE.Vector3(editor.cropBox.minX, editor.cropBox.minY, editor.cropBox.minZ),
      new THREE.Vector3(editor.cropBox.maxX, editor.cropBox.maxY, editor.cropBox.maxZ)
    );
    const helper = new THREE.Box3Helper(box3, 0x38bdf8);
    helper.visible = editor.enableCrop;
    cropGroup.add(helper);
    boxHelperRef.current = helper;

    const saved = initialViewRef.current;
    const initial = saved?.coordMode === coordMode && saved.flipX180 === flipX180 ? saved : null;
    const viewer = createSplatViewer(container, {
      threeScene,
      dynamicScene: true,
      cameraUp: initial?.up ?? getCameraUpVec(coordMode),
      initialCameraPosition: initial?.position ?? getInitCameraPos(coordMode),
      initialCameraLookAt: initial?.target ?? [0, 0, 0],
      sharedMemoryForWorkers: false,
      selfDrivenMode: true,
      useBuiltInControls: false,
    });
    viewerRef.current = viewer;
    detachWalk = attachFirstPersonControls(viewer);

    const url = `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(
      activeModelPath
    )}&t=${reloadNonce}`;

    try {
      viewer
        .addSplatScene(url, {
          format: inferSceneFormat(activeModelPath),
          splatAlphaRemovalThreshold: 0,
          showLoadingUI: false,
          rotation: flipX180 ? [1, 0, 0, 0] : [0, 0, 0, 1],
        })
        .then(() => {
          if (!disposed) {
            viewer.start();
            setSplatNavigationScale(viewer);
            viewerReadyRef.current = true;
            hasFramedRef.current = initializeModelView(
              viewer, statsRef.current, coordMode, flipX180, initialViewRef.current
            );
            setLoadingModel(false);
          }
        })
        .catch((err: unknown) => {
          if (!disposed) {
            setLoadingModel(false);
            const msg = err instanceof Error ? err.message : String(err);
            setViewerError(`模型加载失败: ${msg}`);
            onSystemLog(`[Process] 模型加载失败: ${msg}`);
          }
        });
    } catch (err: unknown) {
      if (!disposed) {
        setLoadingModel(false);
        const msg = err instanceof Error ? err.message : String(err);
        setViewerError(`模型加载异常: ${msg}`);
        onSystemLog(`[Process] 模型加载异常: ${msg}`);
      }
    }

    return () => {
      disposed = true;
      viewerReadyRef.current = false;
      if (detachWalk) detachWalk();
      origColorsRef.current = null;
      origMaxScalesRef.current = null;
      boxHelperRef.current = null;
      cropGroupRef.current = null;
      if (viewerRef.current) {
        try {
          disposeSplatViewer(viewerRef.current);
        } catch {
          // ignore
        }
        viewerRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeModelPath, staticPort, coordMode, flipX180, reloadNonce, initialViewReady]);

  useEffect(() => {
    if (viewerReadyRef.current && !hasFramedRef.current && stats) {
      hasFramedRef.current = initializeModelView(
        viewerRef.current, stats, coordMode, flipX180, initialViewRef.current
      );
    }
  }, [stats, loadingModel, coordMode, flipX180, initialViewRef]);

  // Sync live crop box + live spatial transform on both SplatScene and Box3Helper
  useEffect(() => {
    if (boxHelperRef.current) {
      boxHelperRef.current.visible = editor.enableCrop;
      boxHelperRef.current.box.set(
        new THREE.Vector3(editor.cropBox.minX, editor.cropBox.minY, editor.cropBox.minZ),
        new THREE.Vector3(editor.cropBox.maxX, editor.cropBox.maxY, editor.cropBox.maxZ)
      );
    }

    const userEuler = new THREE.Euler(
      THREE.MathUtils.degToRad(editor.transform.rotateDeg[0]),
      THREE.MathUtils.degToRad(editor.transform.rotateDeg[1]),
      THREE.MathUtils.degToRad(editor.transform.rotateDeg[2]),
      "XYZ"
    );
    const userQuat = new THREE.Quaternion().setFromEuler(userEuler);
    const flipQuat = flipX180
      ? new THREE.Quaternion(1, 0, 0, 0)
      : new THREE.Quaternion(0, 0, 0, 1);
    const worldQuat = flipQuat.clone().multiply(userQuat);

    const [tx, ty, tz] = editor.transform.translate;
    const worldPos = flipX180
      ? new THREE.Vector3(tx, -ty, -tz)
      : new THREE.Vector3(tx, ty, tz);
    const s = Math.max(editor.transform.scale, 0.01);
    worldTransformRef.current = {
      pos: worldPos.clone(),
      quat: worldQuat.clone(),
      scale: s,
    };

    if (cropGroupRef.current) {
      cropGroupRef.current.position.copy(worldPos);
      cropGroupRef.current.quaternion.copy(worldQuat);
      cropGroupRef.current.scale.set(s, s, s);
    }

    const viewer = viewerRef.current as unknown as {
      getSplatScene?: (idx: number) => {
        position: THREE.Vector3;
        quaternion: THREE.Quaternion;
        scale: THREE.Vector3;
      } | null;
      getSplatMesh?: () => { updateTransforms?: () => void } | null;
    } | null;

    if (viewer && !loadingModel) {
      try {
        const scene = viewer.getSplatScene?.(0);
        if (scene) {
          scene.position.copy(worldPos);
          scene.quaternion.copy(worldQuat);
          scene.scale.set(s, s, s);
          viewer.getSplatMesh?.()?.updateTransforms?.();
        }
      } catch {
        // ignore if scene is not ready yet
      }
    }
  }, [editor.cropBox, editor.enableCrop, editor.transform, flipX180, loadingModel]);

  const commitDeleteSelection = useCallback(
    (deleteUnselected = false) => {
      if (selectionSteps.length === 0) return;
      const stepsCopy = [...selectionSteps];
      commitEdit((prev) => ({
        ...prev,
        deleteActions: [...prev.deleteActions, { steps: stepsCopy, deleteUnselected }],
      }));
      setSelectionSteps([]);
    },
    [selectionSteps, commitEdit]
  );

  // Suspend navigation while dragging a selection rectangle.
  useEffect(() => {
    const v = viewerRef.current as unknown as {
      controls?: { enabled: boolean };
    } | null;
    if (v?.controls) {
      v.controls.enabled = !marqueeMode;
    }
  }, [marqueeMode, loadingModel]);

  // Real-time in-memory preview for ALL filters (crop, opacity, scale, outlier, marquee delete + selection highlight)
  useEffect(() => {
    if (loadingModel) return;
    const viewer = viewerRef.current as unknown as {
      renderer?: THREE.WebGLRenderer;
      getSplatMesh?: () => {
        getSplatCount?: () => number;
        getSplatScaleAndRotation?: (
          idx: number,
          outScale: THREE.Vector3,
          outRot: THREE.Quaternion,
          applySceneTransform?: boolean
        ) => void;
        renderer?: THREE.WebGLRenderer;
        updateDataTexture?: (
          paddedData: Uint32Array,
          texture: THREE.DataTexture,
          textureSize: THREE.Vector2,
          textureProps: unknown,
          elementsPerTexel: number,
          elementsPerSplat: number,
          bytesPerElement: number,
          from: number,
          to: number
        ) => void;
        splatDataTextures?: {
          baseData?: { centers?: Float32Array; colors?: Uint8Array };
          centerColors?: {
            data?: Uint32Array;
            texture?: THREE.DataTexture;
            size?: THREE.Vector2;
          };
        };
      } | null;
      forceRenderNextFrame?: () => void;
    } | null;

    const splatMesh = viewer?.getSplatMesh?.();
    const baseData = splatMesh?.splatDataTextures?.baseData;
    const ccDesc = splatMesh?.splatDataTextures?.centerColors;
    if (!splatMesh || !baseData?.centers || !baseData?.colors || !ccDesc?.data || !ccDesc?.texture) {
      return;
    }

    const splatCount = splatMesh.getSplatCount?.() ?? Math.floor(baseData.colors.length / 4);
    if (splatCount <= 0) return;

    if (!origColorsRef.current || origColorsRef.current.length !== splatCount * 4) {
      origColorsRef.current = new Uint8Array(baseData.colors.subarray(0, splatCount * 4));
    }

    if (
      (!origMaxScalesRef.current || origMaxScalesRef.current.length !== splatCount) &&
      splatMesh.getSplatScaleAndRotation
    ) {
      const scalesArr = new Float32Array(splatCount);
      const tmpScale = new THREE.Vector3();
      const tmpRot = new THREE.Quaternion();
      for (let i = 0; i < splatCount; i++) {
        splatMesh.getSplatScaleAndRotation(i, tmpScale, tmpRot, false);
        scalesArr[i] = Math.max(tmpScale.x, tmpScale.y, tmpScale.z);
      }
      origMaxScalesRef.current = scalesArr;
    }

    const origColors = origColorsRef.current;
    const origMaxScales = origMaxScalesRef.current;
    const centers = baseData.centers;
    const colors = baseData.colors;
    const padded = ccDesc.data;

    const evalSteps = (steps: MarqueeStep[], x: number, y: number, z: number): boolean => {
      let selected = false;
      for (let s = 0; s < steps.length; s++) {
        const step = steps[s];
        if (step.kind === "invert") {
          selected = !selected;
        } else if (step.clipMatrix && step.ndcMin && step.ndcMax) {
          const e = step.clipMatrix;
          const cw = e[3] * x + e[7] * y + e[11] * z + e[15];
          let inside = false;
          if (cw > 1e-6) {
            const invW = 1 / cw;
            const nx = (e[0] * x + e[4] * y + e[8] * z + e[12]) * invW;
            const ny = (e[1] * x + e[5] * y + e[9] * z + e[13]) * invW;
            const nz = (e[2] * x + e[6] * y + e[10] * z + e[14]) * invW;
            inside =
              nx >= step.ndcMin[0] &&
              nx <= step.ndcMax[0] &&
              ny >= step.ndcMin[1] &&
              ny <= step.ndcMax[1] &&
              nz >= -1 &&
              nz <= 1;
          }
          if (step.op === "add") selected = selected || inside;
          else if (step.op === "subtract") selected = selected && !inside;
          else selected = inside;
        }
      }
      return selected;
    };

    const useCrop = editor.enableCrop;
    const cb = editor.cropBox;
    const minAlphaByte = editor.minOpacityProb > 0 ? editor.minOpacityProb * 255 : 0;
    const checkMaxScale = editor.useMaxScale && editor.maxScaleExp > 0 && origMaxScales !== null;
    const checkMinScale = editor.useMinScale && editor.minScaleExp > 0 && origMaxScales !== null;
    const checkOutlier = editor.useOutlierFilter && editor.outlierSigma > 0 && stats !== null;
    const cx = stats?.centroid[0] ?? 0;
    const cy = stats?.centroid[1] ?? 0;
    const cz = stats?.centroid[2] ?? 0;
    const outlierLimitSq = stats
      ? Math.pow(stats.avgRadius + editor.outlierSigma * stats.stdRadius, 2)
      : Infinity;

    const delActions = editor.deleteActions;
    const hasDeletes = delActions.length > 0;
    const hasSelection = selectionSteps.length > 0;

    let selCnt = 0;
    let keptCnt = 0;

    for (let i = 0; i < splatCount; i++) {
      const pIdx = i * 3;
      const cIdx = i * 4;
      const x = centers[pIdx];
      const y = centers[pIdx + 1];
      const z = centers[pIdx + 2];
      const origA = origColors[cIdx + 3];

      let removed = false;
      if (useCrop) {
        if (x < cb.minX || x > cb.maxX || y < cb.minY || y > cb.maxY || z < cb.minZ || z > cb.maxZ) {
          removed = true;
        }
      }
      if (!removed && minAlphaByte > 0 && origA < minAlphaByte) {
        removed = true;
      }
      if (!removed && origMaxScales) {
        const ms = origMaxScales[i];
        if ((checkMaxScale && ms > editor.maxScaleExp) || (checkMinScale && ms < editor.minScaleExp)) {
          removed = true;
        }
      }
      if (!removed && checkOutlier) {
        const dx = x - cx;
        const dy = y - cy;
        const dz = z - cz;
        if (dx * dx + dy * dy + dz * dz > outlierLimitSq) {
          removed = true;
        }
      }
      if (!removed && hasDeletes) {
        for (let d = 0; d < delActions.length; d++) {
          const act = delActions[d];
          const inSel = evalSteps(act.steps, x, y, z);
          if ((act.deleteUnselected && !inSel) || (!act.deleteUnselected && inSel)) {
            removed = true;
            break;
          }
        }
      }

      if (removed) {
        colors[cIdx + 3] = 0;
        padded[cIdx] =
          (origColors[cIdx] | (origColors[cIdx + 1] << 8) | (origColors[cIdx + 2] << 16)) >>> 0;
        continue;
      }

      keptCnt++;
      const isSelected = hasSelection && evalSteps(selectionSteps, x, y, z);
      if (isSelected) {
        selCnt++;
        const r = 255;
        const g = Math.min(255, Math.round(origColors[cIdx + 1] * 0.25 + 145));
        const b = 20;
        const a = Math.min(255, Math.max(origA, 130));
        colors[cIdx] = r;
        colors[cIdx + 1] = g;
        colors[cIdx + 2] = b;
        colors[cIdx + 3] = a;
        padded[cIdx] = (r | (g << 8) | (b << 16) | (a << 24)) >>> 0;
      } else {
        const r = origColors[cIdx];
        const g = origColors[cIdx + 1];
        const b = origColors[cIdx + 2];
        colors[cIdx] = r;
        colors[cIdx + 1] = g;
        colors[cIdx + 2] = b;
        colors[cIdx + 3] = origA;
        padded[cIdx] = (r | (g << 8) | (b << 16) | (origA << 24)) >>> 0;
      }
    }

    setSelectedCount(selCnt);
    setPreviewKeptCount(keptCnt);

    const renderer = splatMesh.renderer || viewer?.renderer;
    const texProps = renderer ? renderer.properties.get(ccDesc.texture) : null;
    if (
      texProps &&
      (texProps as { __webglTexture?: unknown }).__webglTexture &&
      splatMesh.updateDataTexture &&
      ccDesc.size
    ) {
      splatMesh.updateDataTexture(
        padded,
        ccDesc.texture,
        ccDesc.size,
        texProps,
        4,
        4,
        4,
        0,
        splatCount - 1
      );
    } else {
      ccDesc.texture.needsUpdate = true;
    }
    viewer?.forceRenderNextFrame?.();
  }, [editor, selectionSteps, loadingModel, stats]);

  const buildRequestPayload = useCallback(
    (outputPath: string) => ({
      inputPath: activeModelPath,
      outputPath,
      projectDir: null,
      registerVersion: false,
      versionName: null,
      cropBox: editor.enableCrop ? editor.cropBox : null,
      minOpacityProb: editor.minOpacityProb > 0 ? editor.minOpacityProb : null,
      minScaleExp: editor.useMinScale && editor.minScaleExp > 0 ? editor.minScaleExp : null,
      maxScaleExp: editor.useMaxScale && editor.maxScaleExp > 0 ? editor.maxScaleExp : null,
      maxOutlierSigma:
        editor.useOutlierFilter && editor.outlierSigma > 0 ? editor.outlierSigma : null,
      transform: editor.transform,
      marqueeOps: editor.deleteActions.length > 0 ? editor.deleteActions : null,
    }),
    [activeModelPath, editor]
  );

  // Save in-place to the current file (only writes to disk when user explicitly clicks Save / Ctrl+S)
  const handleSaveInPlace = useCallback(async () => {
    if (!activeModelPath || !isPly || !isDirty || saving) return;
    setSaving(true);
    try {
      const resp = await invoke<ProcessPlyResponse>("process_ply", {
        req: buildRequestPayload(activeModelPath),
      });
      setLastResult(resp.result);
      onSystemLog(
        `[Process] 已保存修改到当前文件: 保留 ${resp.result.keptCount.toLocaleString()} / ${resp.result.originalCount.toLocaleString()} 点 -> ${resp.result.outputPath}`
      );
      onProjectMutated();
      setReloadNonce((n) => n + 1);
    } catch (err) {
      onSystemLog(`[Save Error] ${String(err)}`);
    } finally {
      setSaving(false);
    }
  }, [activeModelPath, isPly, isDirty, saving, buildRequestPayload, onSystemLog, onProjectMutated]);

  // Save As a separate file
  const handleSaveAs = async () => {
    if (!activeModelPath || !isPly || saving) return;
    const defaultOut = activeModelPath.replace(/\.ply$/i, "_copy.ply");
    const target = await save({
      defaultPath: defaultOut,
      filters: [{ name: "PLY Point Cloud", extensions: ["ply"] }],
    });
    if (!target) return;

    setSaving(true);
    try {
      const resp = await invoke<ProcessPlyResponse>("process_ply", {
        req: buildRequestPayload(target),
      });
      setLastResult(resp.result);
      onSystemLog(
        `[Process] 已另存为: 保留 ${resp.result.keptCount.toLocaleString()} / ${resp.result.originalCount.toLocaleString()} 点 -> ${resp.result.outputPath}`
      );
      onModelPathChange(resp.result.outputPath);
    } catch (err) {
      onSystemLog(`[Save As Error] ${String(err)}`);
    } finally {
      setSaving(false);
    }
  };

  // Global keyboard shortcuts: M, Delete/Backspace, Esc, Ctrl+Z, Ctrl+Y / Ctrl+Shift+Z, Ctrl+S
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        handleSaveInPlace();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        handleRedo();
        return;
      }
      if (e.key === "m" || e.key === "M") {
        setMarqueeMode((prev) => !prev);
      } else if (e.key === "Delete" || e.key === "Backspace") {
        if (selectionSteps.length > 0) {
          e.preventDefault();
          commitDeleteSelection(false);
        }
      } else if (e.key === "Escape") {
        if (marqueeDrag) {
          setMarqueeDrag(null);
        } else if (selectionSteps.length > 0) {
          setSelectionSteps([]);
        } else {
          setMarqueeMode(false);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    handleSaveInPlace,
    handleUndo,
    handleRedo,
    selectionSteps.length,
    marqueeDrag,
    commitDeleteSelection,
  ]);

  const handleMarqueePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!marqueeMode || e.button !== 0 || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const effectiveOp: "replace" | "add" | "subtract" = e.shiftKey
      ? "add"
      : e.altKey
      ? "subtract"
      : selectCombineOp;
    setMarqueeDrag({ startX: x, startY: y, curX: x, curY: y, effectiveOp });
  };

  const handleMarqueePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!marqueeDrag || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
    setMarqueeDrag((prev) => (prev ? { ...prev, curX: x, curY: y } : null));
  };

  const handleMarqueePointerUp = () => {
    if (!marqueeDrag || !containerRef.current) return;
    const drag = marqueeDrag;
    setMarqueeDrag(null);

    const w = Math.abs(drag.curX - drag.startX);
    const h = Math.abs(drag.curY - drag.startY);
    if (w < 4 || h < 4) return;

    const rect = containerRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const v = viewerRef.current as unknown as { camera?: THREE.Camera } | null;
    if (!v?.camera) return;
    v.camera.updateMatrixWorld(true);

    const { pos, quat, scale } = worldTransformRef.current;
    const worldMat = new THREE.Matrix4().compose(
      pos,
      quat,
      new THREE.Vector3(scale, scale, scale)
    );
    const clipMat = new THREE.Matrix4()
      .multiplyMatrices(v.camera.projectionMatrix, v.camera.matrixWorldInverse)
      .multiply(worldMat);

    const xMin = Math.min(drag.startX, drag.curX);
    const xMax = Math.max(drag.startX, drag.curX);
    const yMin = Math.min(drag.startY, drag.curY);
    const yMax = Math.max(drag.startY, drag.curY);

    const nextStep: MarqueeStep = {
      kind: "rect",
      clipMatrix: Array.from(clipMat.elements),
      ndcMin: [(xMin / rect.width) * 2 - 1, -((yMax / rect.height) * 2 - 1)],
      ndcMax: [(xMax / rect.width) * 2 - 1, -((yMin / rect.height) * 2 - 1)],
      op: drag.effectiveOp,
    };

    setSelectionSteps((prev) => (drag.effectiveOp === "replace" ? [nextStep] : [...prev, nextStep]));
  };

  const handlePickModel = async () => {
    const selected = await open({
      multiple: false,
      filters: [{ name: "PLY Point Cloud", extensions: ["ply"] }],
    });
    if (typeof selected === "string") {
      onModelPathChange(selected);
    }
  };

  const resetCropToFull = (shrinkFactor = 1) => {
    if (!stats) return;
    if (shrinkFactor >= 1) {
      commitEdit((prev) => ({
        ...prev,
        enableCrop: true,
        cropBox: {
          minX: Number(stats.minX.toFixed(2)),
          maxX: Number(stats.maxX.toFixed(2)),
          minY: Number(stats.minY.toFixed(2)),
          maxY: Number(stats.maxY.toFixed(2)),
          minZ: Number(stats.minZ.toFixed(2)),
          maxZ: Number(stats.maxZ.toFixed(2)),
        },
      }));
      return;
    }
    const cx = (stats.minX + stats.maxX) * 0.5;
    const cy = (stats.minY + stats.maxY) * 0.5;
    const cz = (stats.minZ + stats.maxZ) * 0.5;
    const hx = (stats.maxX - stats.minX) * 0.5 * shrinkFactor;
    const hy = (stats.maxY - stats.minY) * 0.5 * shrinkFactor;
    const hz = (stats.maxZ - stats.minZ) * 0.5 * shrinkFactor;
    commitEdit((prev) => ({
      ...prev,
      enableCrop: true,
      cropBox: {
        minX: Number((cx - hx).toFixed(2)),
        maxX: Number((cx + hx).toFixed(2)),
        minY: Number((cy - hy).toFixed(2)),
        maxY: Number((cy + hy).toFixed(2)),
        minZ: Number((cz - hz).toFixed(2)),
        maxZ: Number((cz + hz).toFixed(2)),
      },
    }));
  };

  const bumpRotation = (axisIdx: 0 | 1 | 2, deltaDeg: number) => {
    commitEdit((prev) => {
      const next: [number, number, number] = [...prev.transform.rotateDeg] as [
        number,
        number,
        number
      ];
      let val = next[axisIdx] + deltaDeg;
      while (val > 180) val -= 360;
      while (val < -180) val += 360;
      next[axisIdx] = Number(val.toFixed(1));
      return {
        ...prev,
        transform: { ...prev.transform, rotateDeg: next },
      };
    });
  };

  const centerModelAtOrigin = () => {
    if (!stats) return;
    const s = Math.max(editor.transform.scale, 0.01);
    commitEdit((prev) => ({
      ...prev,
      transform: {
        ...prev.transform,
        translate: [
          Number((-stats.centroid[0] * s).toFixed(3)),
          Number((-stats.centroid[1] * s).toFixed(3)),
          Number((-stats.centroid[2] * s).toFixed(3)),
        ],
      },
    }));
  };

  const estimatedLowOpacityCount = useMemo(() => {
    if (!stats || !stats.hasOpacity || editor.minOpacityProb <= 0) return 0;
    let sum = 0;
    for (const b of stats.opacityHist) {
      if (b.maxVal <= editor.minOpacityProb) sum += b.count;
      else if (b.minVal < editor.minOpacityProb) {
        const frac = (editor.minOpacityProb - b.minVal) / Math.max(b.maxVal - b.minVal, 1e-4);
        sum += Math.round(b.count * frac);
      }
    }
    return sum;
  }, [stats, editor.minOpacityProb]);

  const maxOpBucketCount = useMemo(
    () => Math.max(1, ...(stats?.opacityHist.map((b) => b.count) ?? [1])),
    [stats]
  );
  const maxScaleBucketCount = useMemo(
    () => Math.max(1, ...(stats?.scaleHist.map((b) => b.count) ?? [1])),
    [stats]
  );

  return (
    <div className="viewport-panel">
      <div className="viewport-toolbar">
        <div className="toolbar-actions" style={{ flexWrap: "wrap" }}>
          <button className="icon-btn" onClick={handlePickModel}>
            <FolderOpen size={14} /> 选择 .ply 模型
          </button>
          <button
            className="icon-btn"
            onClick={() => setReloadNonce((n) => n + 1)}
            disabled={!activeModelPath}
          >
            <RefreshCw size={14} /> 刷新视口
          </button>
          <button
            className="icon-btn"
            onClick={() =>
              frameViewerToBounds(viewerRef.current, statsRef.current, coordMode, flipX180, "iso")
            }
            disabled={!activeModelPath}
          >
            <RotateCcw size={14} /> 重置视角
          </button>
          <InitialViewControls
            controller={initialViewController}
            viewerRef={viewerRef}
            disabled={!activeModelPath || loadingModel || !!viewerError}
          />
          <select
            className="coord-select"
            value={coordMode}
            onChange={(e) => setCoordMode(e.target.value as CoordMode)}
          >
            <option value="y-down">COLMAP / Brush (Y↓)</option>
            <option value="y-up">Three.js (Y↑)</option>
            <option value="z-up">Z-Up (Z↑)</option>
          </select>
          <button
            className={`icon-btn ${flipX180 ? "active-btn" : ""}`}
            onClick={() => setFlipX180((f) => !f)}
            disabled={!activeModelPath}
          >
            翻转 180°
          </button>
        </div>

        <div className="toolbar-actions" style={{ flexWrap: "wrap" }}>
          <button
            className={`icon-btn ${marqueeMode ? "active-btn" : ""}`}
            onClick={() => setMarqueeMode((m) => !m)}
            disabled={!activeModelPath || !isPly}
            title="开启后按住左键拖拽框选（Shift 加选 · Alt 减选 · 快捷键 M）"
          >
            <SquareDashed size={14} /> {marqueeMode ? "框选模式 (M)" : "矩形框选 (M)"}
          </button>
          {selectedCount > 0 && (
            <>
              <span className="tag-warn-pill">已选 {selectedCount.toLocaleString()} 点</span>
              <button
                className="danger-btn"
                style={{ padding: "4px 10px" }}
                onClick={() => commitDeleteSelection(false)}
                title="删除当前高亮选中的伪影（快捷键 Delete / Backspace）"
              >
                <Trash2 size={13} /> 删除选中 (Del)
              </button>
              <button
                className="icon-btn"
                onClick={() => setSelectionSteps([])}
                title="取消当前选择 (Esc)"
              >
                取消选择
              </button>
            </>
          )}

          <button
            className="icon-btn"
            disabled={undoStack.length === 0 && selectionSteps.length === 0}
            onClick={handleUndo}
            title="撤销上一步操作 (Ctrl+Z)"
          >
            <Undo2 size={14} /> 撤销
            {undoStack.length > 0 ? ` (${undoStack.length})` : ""}
          </button>
          <button
            className="icon-btn"
            disabled={redoStack.length === 0}
            onClick={handleRedo}
            title="重做 (Ctrl+Y)"
          >
            <Redo2 size={14} />
          </button>

          <span className="port-badge">
            {loadingStats
              ? "正在分析..."
              : stats
              ? previewKeptCount !== null && previewKeptCount !== stats.vertexCount
                ? `预览 ${previewKeptCount.toLocaleString()} / ${stats.vertexCount.toLocaleString()} 点`
                : `${stats.vertexCount.toLocaleString()} 点 · ${formatBytes(stats.fileSizeBytes)}`
              : "未分析"}
          </span>
        </div>
      </div>

      <div className="viewport-body split-workbench">
        <div
          className="preview-wrap"
          style={{
            flex: 1,
            minWidth: 0,
            cursor: marqueeMode ? "crosshair" : "default",
            userSelect: "none",
          }}
          onPointerDown={handleMarqueePointerDown}
          onPointerMove={handleMarqueePointerMove}
          onPointerUp={handleMarqueePointerUp}
        >
          <div ref={containerRef} className="three-canvas-host" tabIndex={0} />
          {marqueeDrag && (
            <div
              className={`marquee-rect ${
                marqueeDrag.effectiveOp === "subtract" ? "subtract" : "select"
              }`}
              style={{
                left: Math.min(marqueeDrag.startX, marqueeDrag.curX),
                top: Math.min(marqueeDrag.startY, marqueeDrag.curY),
                width: Math.abs(marqueeDrag.curX - marqueeDrag.startX),
                height: Math.abs(marqueeDrag.curY - marqueeDrag.startY),
              }}
            />
          )}
          {activeModelPath && !loadingModel && !viewerError && (
            <div className="nav-hint">
              {marqueeMode ? (
                <>
                  <strong>框选模式</strong>：拖拽框选伪影 · <strong>Shift</strong> 加选 ·{" "}
                  <strong>Alt</strong> 减选 · 选好按 <strong>Del</strong> 删除 ·{" "}
                  <strong>Ctrl+Z</strong> 撤销 · <strong>M / Esc</strong> 退出
                </>
              ) : (
                <>
                  {isDirty ? (
                    <strong style={{ color: "#fbbf24" }}>● 内存中有未保存修改 · </strong>
                  ) : null}
                  <strong>第一人称</strong>：拖拽原地转头 · 滚轮前后移动 · <strong>W/A/S/D</strong> 行走 ·{" "}
                  <strong>Q/E</strong> 升降 · <strong>Shift</strong> 加速 ·{" "}
                  按 <strong>M</strong> 框选 ·{" "}
                  {selectedCount > 0 ? (
                    <>
                      按 <strong>Del</strong> 删除已选 {selectedCount.toLocaleString()} 点 ·{" "}
                    </>
                  ) : null}
                  <strong>Ctrl+Z</strong> 撤销 · <strong>Ctrl+S</strong> 保存
                </>
              )}
            </div>
          )}
          {!activeModelPath && (
            <div className="empty-overlay">
              <p>请先选择一个训练好的 .ply 模型文件进行编辑</p>
              <button className="primary-btn" onClick={handlePickModel}>
                <FolderOpen size={15} /> 选择 .ply 文件
              </button>
            </div>
          )}
          {activeModelPath && (loadingModel || !initialViewReady) && (
            <div className="empty-overlay">
              <p>正在加载可编辑三维模型...</p>
            </div>
          )}
          {viewerError && (
            <div className="empty-overlay error-text">
              <p>{viewerError}</p>
            </div>
          )}
        </div>

        {/* Dedicated Right Processing Workbench */}
        <aside className="workbench-aside process-aside">
          <div className="process-tabs">
            <button
              className={`process-tab-btn ${activeTab === "crop" ? "active" : ""}`}
              onClick={() => setActiveTab("crop")}
            >
              <Box size={13} /> 裁剪
            </button>
            <button
              className={`process-tab-btn ${activeTab === "filter" ? "active" : ""}`}
              onClick={() => setActiveTab("filter")}
            >
              <Filter size={13} /> 去噪
            </button>
            <button
              className={`process-tab-btn ${activeTab === "transform" ? "active" : ""}`}
              onClick={() => setActiveTab("transform")}
            >
              <Move3d size={13} /> 姿态
            </button>
            <button
              className={`process-tab-btn ${activeTab === "stats" ? "active" : ""}`}
              onClick={() => setActiveTab("stats")}
            >
              <BarChart3 size={13} /> 统计
            </button>
          </div>

          <div className="process-body">
            {/* Tab 1: Marquee Select->Delete & Bounding Box Crop */}
            {activeTab === "crop" && (
              <div className="process-stack">
                <div className="aside-card">
                  <div className="field-row">
                    <strong>1. 框选伪影（先选中高亮，再删除）</strong>
                    <span className="badge">已选 {selectedCount.toLocaleString()} 点</span>
                  </div>
                  <div
                    className="segmented"
                    style={{ width: "100%", display: "grid", gridTemplateColumns: "1fr 1fr 1fr" }}
                  >
                    <button
                      className={selectCombineOp === "replace" ? "active" : ""}
                      onClick={() => setSelectCombineOp("replace")}
                    >
                      新建选区
                    </button>
                    <button
                      className={selectCombineOp === "add" ? "active" : ""}
                      onClick={() => setSelectCombineOp("add")}
                      title="也可以按住 Shift 拖拽加选"
                    >
                      加选 (Shift)
                    </button>
                    <button
                      className={selectCombineOp === "subtract" ? "active" : ""}
                      onClick={() => setSelectCombineOp("subtract")}
                      title="也可以按住 Alt 拖拽减选"
                    >
                      减选 (Alt)
                    </button>
                  </div>
                  <div style={{ display: "flex", gap: 6 }}>
                    <button
                      className={marqueeMode ? "primary-btn" : "icon-btn"}
                      style={{ flex: 1 }}
                      disabled={!activeModelPath || !isPly}
                      onClick={() => setMarqueeMode((m) => !m)}
                    >
                      <SquareDashed size={13} /> {marqueeMode ? "退出框选 (M)" : "开始框选 (M)"}
                    </button>
                    <button
                      className="mini-btn"
                      disabled={selectionSteps.length === 0}
                      onClick={() => setSelectionSteps((prev) => [...prev, { kind: "invert" }])}
                    >
                      反选
                    </button>
                    <button
                      className="mini-btn"
                      disabled={selectionSteps.length === 0}
                      onClick={() => setSelectionSteps([])}
                    >
                      取消
                    </button>
                  </div>

                  <div style={{ display: "flex", gap: 6 }}>
                    <button
                      className="danger-btn"
                      style={{ flex: 1, opacity: selectedCount === 0 ? 0.45 : 1 }}
                      disabled={selectedCount === 0}
                      onClick={() => commitDeleteSelection(false)}
                    >
                      <Trash2 size={13} /> 删除选中 (Del)
                    </button>
                    <button
                      className="icon-btn"
                      disabled={selectedCount === 0}
                      onClick={() => commitDeleteSelection(true)}
                      title="保留选区内的点，删除选区外所有点"
                    >
                      仅保留选中
                    </button>
                  </div>

                  {editor.deleteActions.length > 0 && (
                    <div
                      className="field-row"
                      style={{ paddingTop: 4, borderTop: "1px solid var(--border)" }}
                    >
                      <span style={{ fontSize: 11.5, color: "#94a3b8" }}>
                        已内存删除 ({editor.deleteActions.length} 步)
                      </span>
                      <button
                        className="mini-btn"
                        onClick={() =>
                          commitEdit((prev) => ({ ...prev, deleteActions: [] }))
                        }
                      >
                        清空删除记录
                      </button>
                    </div>
                  )}
                </div>

                <label className="checkbox-row" style={{ color: "#e2e8f0", fontWeight: 600 }}>
                  <input
                    type="checkbox"
                    checked={editor.enableCrop}
                    onChange={(e) =>
                      commitEdit((prev) => ({ ...prev, enableCrop: e.target.checked }))
                    }
                  />
                  2. 启用空间包围盒裁剪 (实时预览)
                </label>

                {!stats ? (
                  <div className="empty-hint">加载 .ply 后自动识别点云空间边界</div>
                ) : (
                  <>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      <button className="mini-btn" onClick={() => resetCropToFull(1)}>
                        重置全范围
                      </button>
                      <button className="mini-btn" onClick={() => resetCropToFull(0.8)}>
                        居中收缩 80%
                      </button>
                      <button className="mini-btn" onClick={() => resetCropToFull(0.6)}>
                        居中收缩 60%
                      </button>
                    </div>

                    {(["X", "Y", "Z"] as const).map((axis) => {
                      const minKey = `min${axis}` as keyof CropBox;
                      const maxKey = `max${axis}` as keyof CropBox;
                      const bMin = stats[minKey];
                      const bMax = stats[maxKey];
                      return (
                        <div key={axis} className="crop-axis">
                          <div className="crop-axis-label">
                            <span>{axis} 轴范围</span>
                            <span style={{ fontFamily: "monospace", fontSize: 11 }}>
                              {editor.cropBox[minKey].toFixed(2)} ~{" "}
                              {editor.cropBox[maxKey].toFixed(2)}
                            </span>
                          </div>
                          <div className="crop-sliders">
                            <input
                              type="range"
                              disabled={!editor.enableCrop}
                              min={bMin}
                              max={bMax}
                              step={0.05}
                              value={editor.cropBox[minKey]}
                              onPointerDown={beginSliderDrag}
                              onPointerUp={endSliderDrag}
                              onBlur={endSliderDrag}
                              onChange={(e) => {
                                const val = Number(e.target.value);
                                setEditor((prev) => ({
                                  ...prev,
                                  cropBox: {
                                    ...prev.cropBox,
                                    [minKey]: Math.min(val, prev.cropBox[maxKey]),
                                  },
                                }));
                              }}
                            />
                            <input
                              type="range"
                              disabled={!editor.enableCrop}
                              min={bMin}
                              max={bMax}
                              step={0.05}
                              value={editor.cropBox[maxKey]}
                              onPointerDown={beginSliderDrag}
                              onPointerUp={endSliderDrag}
                              onBlur={endSliderDrag}
                              onChange={(e) => {
                                const val = Number(e.target.value);
                                setEditor((prev) => ({
                                  ...prev,
                                  cropBox: {
                                    ...prev.cropBox,
                                    [maxKey]: Math.max(val, prev.cropBox[minKey]),
                                  },
                                }));
                              }}
                            />
                          </div>
                          <div className="two-col">
                            <input
                              type="number"
                              step={0.1}
                              disabled={!editor.enableCrop}
                              value={editor.cropBox[minKey]}
                              onChange={(e) => {
                                const val = Number(e.target.value);
                                commitEdit((prev) => ({
                                  ...prev,
                                  cropBox: {
                                    ...prev.cropBox,
                                    [minKey]: Math.min(val, prev.cropBox[maxKey]),
                                  },
                                }));
                              }}
                            />
                            <input
                              type="number"
                              step={0.1}
                              disabled={!editor.enableCrop}
                              value={editor.cropBox[maxKey]}
                              onChange={(e) => {
                                const val = Number(e.target.value);
                                commitEdit((prev) => ({
                                  ...prev,
                                  cropBox: {
                                    ...prev.cropBox,
                                    [maxKey]: Math.max(val, prev.cropBox[minKey]),
                                  },
                                }));
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </>
                )}
              </div>
            )}

            {/* Tab 2: Gaussian Attribute Filtering */}
            {activeTab === "filter" && (
              <div className="process-stack">
                <div className="aside-card">
                  <div className="field-row">
                    <strong>低透明度杂点过滤 (实时预览)</strong>
                    <span className="badge">
                      {editor.minOpacityProb > 0
                        ? `≥ ${(editor.minOpacityProb * 100).toFixed(0)}%`
                        : "未启用"}
                    </span>
                  </div>
                  {stats && !stats.hasOpacity ? (
                    <div className="empty-hint">当前 PLY 不包含 opacity 属性</div>
                  ) : (
                    <>
                      <input
                        type="range"
                        min={0}
                        max={0.95}
                        step={0.01}
                        value={editor.minOpacityProb}
                        onPointerDown={beginSliderDrag}
                        onPointerUp={endSliderDrag}
                        onBlur={endSliderDrag}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setEditor((prev) => ({ ...prev, minOpacityProb: val }));
                        }}
                      />
                      <div className="field-row" style={{ fontSize: 11, color: "#94a3b8" }}>
                        <span>剔除半透明雾状漂浮物</span>
                        {editor.minOpacityProb > 0 && stats && (
                          <span>约移除 ~{estimatedLowOpacityCount.toLocaleString()} 点</span>
                        )}
                      </div>
                    </>
                  )}
                </div>

                <div className="aside-card">
                  <label className="checkbox-row" style={{ color: "#e2e8f0", fontWeight: 600 }}>
                    <input
                      type="checkbox"
                      checked={editor.useMaxScale}
                      disabled={Boolean(stats && !stats.hasScale)}
                      onChange={(e) =>
                        commitEdit((prev) => ({ ...prev, useMaxScale: e.target.checked }))
                      }
                    />
                    限制最大高斯尺度 (实时剔除大浮块)
                  </label>
                  {stats && !stats.hasScale ? (
                    <div className="empty-hint">当前 PLY 不包含 scale_0/1/2 属性</div>
                  ) : (
                    <>
                      <div className="two-col">
                        <input
                          type="number"
                          step={0.01}
                          min={0.0001}
                          disabled={!editor.useMaxScale}
                          value={editor.maxScaleExp}
                          onChange={(e) => {
                            const val = Number(e.target.value);
                            commitEdit((prev) => ({ ...prev, maxScaleExp: val }));
                          }}
                        />
                        <div style={{ display: "flex", gap: 4 }}>
                          <button
                            className="mini-btn"
                            disabled={!stats?.p95ScaleExp}
                            onClick={() => {
                              if (stats) {
                                commitEdit((prev) => ({
                                  ...prev,
                                  useMaxScale: true,
                                  maxScaleExp: Number(stats.p95ScaleExp.toFixed(4)),
                                }));
                              }
                            }}
                          >
                            P95
                          </button>
                          <button
                            className="mini-btn"
                            disabled={!stats?.p99ScaleExp}
                            onClick={() => {
                              if (stats) {
                                commitEdit((prev) => ({
                                  ...prev,
                                  useMaxScale: true,
                                  maxScaleExp: Number(stats.p99ScaleExp.toFixed(4)),
                                }));
                              }
                            }}
                          >
                            P99
                          </button>
                        </div>
                      </div>
                      <label className="checkbox-row" style={{ marginTop: 4 }}>
                        <input
                          type="checkbox"
                          checked={editor.useMinScale}
                          disabled={Boolean(stats && !stats.hasScale)}
                          onChange={(e) =>
                            commitEdit((prev) => ({ ...prev, useMinScale: e.target.checked }))
                          }
                        />
                        剔除极小噪点 (Scale ≥)
                      </label>
                      {editor.useMinScale && (
                        <input
                          type="number"
                          step={0.0001}
                          min={0}
                          value={editor.minScaleExp}
                          onChange={(e) => {
                            const val = Number(e.target.value);
                            commitEdit((prev) => ({ ...prev, minScaleExp: val }));
                          }}
                        />
                      )}
                    </>
                  )}
                </div>

                <div className="aside-card">
                  <label className="checkbox-row" style={{ color: "#e2e8f0", fontWeight: 600 }}>
                    <input
                      type="checkbox"
                      checked={editor.useOutlierFilter}
                      onChange={(e) =>
                        commitEdit((prev) => ({ ...prev, useOutlierFilter: e.target.checked }))
                      }
                    />
                    统计离群半径过滤 (σ 倍标准差)
                  </label>
                  <div className="field-row">
                    <input
                      type="range"
                      min={1.5}
                      max={6.0}
                      step={0.1}
                      disabled={!editor.useOutlierFilter}
                      value={editor.outlierSigma}
                      onPointerDown={beginSliderDrag}
                      onPointerUp={endSliderDrag}
                      onBlur={endSliderDrag}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setEditor((prev) => ({ ...prev, outlierSigma: val }));
                      }}
                      style={{ flex: 1 }}
                    />
                    <span style={{ fontFamily: "monospace", fontSize: 12 }}>
                      {editor.outlierSigma.toFixed(1)}σ
                    </span>
                  </div>
                  {stats && (
                    <div className="empty-hint" style={{ padding: 0, textAlign: "left" }}>
                      保留距质心 ≤{" "}
                      {(stats.avgRadius + editor.outlierSigma * stats.stdRadius).toFixed(2)} 的点
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Tab 3: Spatial Transform Calibration */}
            {activeTab === "transform" && (
              <div className="process-stack">
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <button
                    className="mini-btn"
                    onClick={() =>
                      commitEdit((prev) => ({
                        ...prev,
                        transform: {
                          translate: [0, 0, 0],
                          rotateDeg: [0, 0, 0],
                          scale: 1,
                        },
                      }))
                    }
                  >
                    重置全部变换
                  </button>
                  <button
                    className="mini-btn"
                    disabled={!stats}
                    onClick={centerModelAtOrigin}
                    title="将点云质心平移到世界坐标原点 (0, 0, 0)"
                  >
                    质心移至原点
                  </button>
                </div>

                <div className="aside-card">
                  <strong>旋转校准 (度 · 实时预览，保存后写入文件)</strong>
                  {(["X", "Y", "Z"] as const).map((axis, idx) => {
                    const i = idx as 0 | 1 | 2;
                    return (
                      <div key={axis} className="crop-axis">
                        <div className="crop-axis-label">
                          <span>绕 {axis} 轴</span>
                          <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                            <button className="mini-btn" onClick={() => bumpRotation(i, -90)}>
                              -90°
                            </button>
                            <button className="mini-btn" onClick={() => bumpRotation(i, 90)}>
                              +90°
                            </button>
                            <button className="mini-btn" onClick={() => bumpRotation(i, 180)}>
                              180°
                            </button>
                          </div>
                        </div>
                        <div className="field-row">
                          <input
                            type="range"
                            min={-180}
                            max={180}
                            step={0.5}
                            value={editor.transform.rotateDeg[i]}
                            onPointerDown={beginSliderDrag}
                            onPointerUp={endSliderDrag}
                            onBlur={endSliderDrag}
                            onChange={(e) => {
                              const val = Number(e.target.value);
                              setEditor((prev) => {
                                const next = [...prev.transform.rotateDeg] as [
                                  number,
                                  number,
                                  number
                                ];
                                next[i] = val;
                                return {
                                  ...prev,
                                  transform: { ...prev.transform, rotateDeg: next },
                                };
                              });
                            }}
                            style={{ flex: 1 }}
                          />
                          <input
                            type="number"
                            step={0.5}
                            style={{ width: 68 }}
                            value={editor.transform.rotateDeg[i]}
                            onChange={(e) => {
                              const val = Number(e.target.value);
                              commitEdit((prev) => {
                                const next = [...prev.transform.rotateDeg] as [
                                  number,
                                  number,
                                  number
                                ];
                                next[i] = val;
                                return {
                                  ...prev,
                                  transform: { ...prev.transform, rotateDeg: next },
                                };
                              });
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div className="aside-card">
                  <strong>平移偏移 (Translate)</strong>
                  <div className="three-col">
                    {(["X", "Y", "Z"] as const).map((axis, idx) => (
                      <div key={axis} className="field">
                        <label>{axis}</label>
                        <input
                          type="number"
                          step={0.1}
                          value={editor.transform.translate[idx]}
                          onChange={(e) => {
                            const val = Number(e.target.value);
                            commitEdit((prev) => {
                              const next = [...prev.transform.translate] as [
                                number,
                                number,
                                number
                              ];
                              next[idx] = val;
                              return {
                                ...prev,
                                transform: { ...prev.transform, translate: next },
                              };
                            });
                          }}
                        />
                      </div>
                    ))}
                  </div>
                </div>

                <div className="aside-card">
                  <div className="field-row">
                    <strong>均匀缩放 (Scale)</strong>
                    <span className="badge">{editor.transform.scale.toFixed(2)}×</span>
                  </div>
                  <div className="field-row">
                    <input
                      type="range"
                      min={0.1}
                      max={5}
                      step={0.05}
                      value={editor.transform.scale}
                      onPointerDown={beginSliderDrag}
                      onPointerUp={endSliderDrag}
                      onBlur={endSliderDrag}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setEditor((prev) => ({
                          ...prev,
                          transform: { ...prev.transform, scale: val },
                        }));
                      }}
                      style={{ flex: 1 }}
                    />
                    <input
                      type="number"
                      step={0.05}
                      min={0.01}
                      style={{ width: 72 }}
                      value={editor.transform.scale}
                      onChange={(e) => {
                        const val = Math.max(0.01, Number(e.target.value) || 1);
                        commitEdit((prev) => ({
                          ...prev,
                          transform: { ...prev.transform, scale: val },
                        }));
                      }}
                    />
                  </div>
                </div>
              </div>
            )}

            {/* Tab 4: PLY Stats & Histograms */}
            {activeTab === "stats" && (
              <div className="process-stack">
                {!stats ? (
                  <div className="empty-hint">加载 .ply 文件后展示属性分布与统计分析</div>
                ) : (
                  <>
                    <div className="aside-card">
                      <strong>点云基础统计</strong>
                      <div className="kv-grid">
                        <span>磁盘总点数</span>
                        <strong>{stats.vertexCount.toLocaleString()}</strong>
                        <span>内存预览保留</span>
                        <strong>
                          {previewKeptCount !== null ? previewKeptCount.toLocaleString() : "-"}
                        </strong>
                        <span>文件体积</span>
                        <strong>{formatBytes(stats.fileSizeBytes)}</strong>
                        <span>平均半径 / σ</span>
                        <strong>
                          {stats.avgRadius.toFixed(2)} / {stats.stdRadius.toFixed(2)}
                        </strong>
                        <span>属性完整性</span>
                        <strong>
                          {stats.hasOpacity ? "Opacity " : ""}
                          {stats.hasScale ? "Scale " : ""}
                          {stats.hasRotation ? "Rot" : ""}
                        </strong>
                      </div>
                    </div>

                    {stats.opacityHist.length > 0 && (
                      <div className="aside-card">
                        <div className="field-row">
                          <strong>Opacity 分布 (0 ~ 1)</strong>
                          <span className="badge">
                            均值 {(stats.meanOpacityProb * 100).toFixed(0)}%
                          </span>
                        </div>
                        <div className="hist-chart">
                          {stats.opacityHist.map((b, i) => (
                            <div
                              key={i}
                              className="hist-col"
                              title={`${b.label}: ${b.count.toLocaleString()} 点`}
                            >
                              <div className="hist-bar-track">
                                <div
                                  className={`hist-bar-fill ${
                                    editor.minOpacityProb > 0 && b.maxVal <= editor.minOpacityProb
                                      ? "filtered"
                                      : ""
                                  }`}
                                  style={{
                                    height: `${Math.max(4, (b.count / maxOpBucketCount) * 100)}%`,
                                  }}
                                />
                              </div>
                              <span className="hist-lbl">{(i * 0.1).toFixed(1)}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {stats.scaleHist.length > 0 && (
                      <div className="aside-card">
                        <div className="field-row">
                          <strong>Max Scale 分布 (线性)</strong>
                          <span className="badge">P99: {stats.p99ScaleExp.toFixed(3)}</span>
                        </div>
                        <div className="hist-chart">
                          {stats.scaleHist.map((b, i) => (
                            <div
                              key={i}
                              className="hist-col"
                              title={`${b.minVal.toFixed(4)} ~ ${b.maxVal.toFixed(4)}: ${b.count.toLocaleString()} 点`}
                            >
                              <div className="hist-bar-track">
                                <div
                                  className="hist-bar-fill scale"
                                  style={{
                                    height: `${Math.max(4, (b.count / maxScaleBucketCount) * 100)}%`,
                                  }}
                                />
                              </div>
                              <span className="hist-lbl">{b.label}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            )}
          </div>

          {/* Sticky Footer: In-place Save (Ctrl+S) vs Save As */}
          <div className="process-footer">
            {lastResult && !isDirty && (
              <div className="process-result-banner">
                <CheckCircle2 size={14} color="#4ade80" />
                <div>
                  <div>
                    已落盘 <strong>{lastResult.keptCount.toLocaleString()}</strong> /{" "}
                    {lastResult.originalCount.toLocaleString()} 点 ·{" "}
                    {formatBytes(lastResult.fileSizeBytes)}
                  </div>
                  <div style={{ fontSize: 11, color: "#94a3b8" }}>
                    裁框 -{lastResult.removedByBounds.toLocaleString()} · 框选 -
                    {lastResult.removedByMarquee.toLocaleString()} · 透明 -
                    {lastResult.removedByOpacity.toLocaleString()} · 尺度 -
                    {lastResult.removedByScale.toLocaleString()} · 离群 -
                    {lastResult.removedByOutlier.toLocaleString()}
                  </div>
                </div>
              </div>
            )}

            <div className="field-row" style={{ fontSize: 11.5 }}>
              <span style={{ color: isDirty ? "#fbbf24" : "#94a3b8" }}>
                {isDirty ? `● 内存中待保存（可撤销 ${undoStack.length} 步）` : "✓ 与磁盘文件一致"}
              </span>
              {isDirty && (
                <button
                  className="mini-btn"
                  onClick={() => {
                    commitEdit(() => baselineRef.current);
                    setSelectionSteps([]);
                  }}
                >
                  全部还原
                </button>
              )}
            </div>

            <div style={{ display: "flex", gap: 8 }}>
              <button
                className="primary-btn"
                style={{ flex: 1 }}
                disabled={saving || !isPly || !isDirty}
                onClick={handleSaveInPlace}
                title="将内存中的所有修改覆盖保存到当前 .ply 文件 (Ctrl+S)"
              >
                <Save size={14} /> {saving ? "正在写入磁盘..." : "保存 (Ctrl+S)"}
              </button>
              <button
                className="icon-btn"
                disabled={saving || !isPly}
                onClick={handleSaveAs}
                title="另存为一个新的 .ply 文件"
              >
                <SaveAll size={14} /> 另存为
              </button>
            </div>

            <div className="empty-hint" style={{ padding: 0, textAlign: "left", fontSize: 11 }}>
              <Scissors size={11} style={{ verticalAlign: "middle", marginRight: 4 }} />
              所有编辑仅在内存中实时预览，点击「保存」才写入当前文件。
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
};

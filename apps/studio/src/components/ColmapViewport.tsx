import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import * as THREE from "three";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import { FirstPersonControls } from "../utils/firstPersonControls";
import { getSparsePreviewSphere } from "../utils/sparsePreviewBounds";
import {
  buildDefaultDisplayFlipMatrix,
  buildViewerMatrix,
  composeAlignmentTransform,
  computePlaneNormalFromThreePoints,
  IDENTITY_MAT3,
  isSameEuler,
  pivotToViewerSpace,
  rotationFromTo,
  roundTenths,
  Vec3,
} from "../utils/geometryAlignment";
import { AlignmentDraft, GeometryAlignmentPanel } from "./GeometryAlignmentPanel";
import { TrajectoryDiagnosticsPanel } from "./TrajectoryDiagnosticsPanel";
import {
  Activity,
  Camera,
  CheckCircle2,
  Compass,
  Eye,
  EyeOff,
  GitCommitHorizontal,
  Maximize2,
  Sparkles,
} from "lucide-react";
import {
  AlignmentBasis,
  ColmapProgressPayload,
  ColmapSparseSnapshot,
  GeometryAlignmentRecord,
  GeometryAlignmentState,
  GeometryDiagnosticsReport,
  GeometryProgressPayload,
  GroundPlaneCandidate,
  TrajectorySegmentDiagnostic,
} from "../types";

interface Props {
  snapshot: ColmapSparseSnapshot | null;
  progress: ColmapProgressPayload | null;
  geometryProgress?: GeometryProgressPayload | null;
  isRunning: boolean;
  runningEngine?: "colmap" | "vggt" | string | null;
  hasColmap: boolean;
  keepImageCount: number;
  staticPort?: number | null;
  colmapStatus?: "running" | "completed" | "failed" | "cancelled" | null;
  onAlignmentSaved?: (runId: string) => void;
}

function fitPreview(controls: FirstPersonControls, sphere: THREE.Sphere) {
  const worldSphere = sphere.clone();
  worldSphere.center.multiply(new THREE.Vector3(1, -1, -1));
  controls.frameSphere(worldSphere, new THREE.Vector3(1.15, 0.75, 1.35));
}

export const ColmapViewport: React.FC<Props> = ({
  snapshot,
  progress,
  geometryProgress,
  isRunning,
  runningEngine,
  hasColmap,
  keepImageCount,
  staticPort,
  colmapStatus,
  onAlignmentSaved,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<FirstPersonControls | null>(null);
  const worldGroupRef = useRef<THREE.Group | null>(null);
  const axesRef = useRef<THREE.AxesHelper | null>(null);
  const gizmoPivotRef = useRef<THREE.Object3D | null>(null);
  const gizmoRef = useRef<TransformControls | null>(null);
  const gizmoDraggingRef = useRef(false);
  const pointsObjRef = useRef<THREE.Points | null>(null);
  const frustumsObjRef = useRef<THREE.LineSegments | null>(null);
  const trajObjRef = useRef<THREE.Line | null>(null);
  const diagOverlayGroupRef = useRef<THREE.Group | null>(null);
  const planeOverlayGroupRef = useRef<THREE.Group | null>(null);

  const prevCameraIdsRef = useRef<Set<number>>(new Set());
  const fittedRunRef = useRef<Pick<ColmapSparseSnapshot, "projectDir" | "runId"> | null>(null);

  const [showFrustums, setShowFrustums] = useState(true);
  const [showTrajectory, setShowTrajectory] = useState(true);
  const [pointSize, setPointSize] = useState(0.035);
  const [dismissedDoneBanner, setDismissedDoneBanner] = useState(false);

  // Coordinate alignment editor state (GA-P0-02)
  const [alignOpen, setAlignOpen] = useState(false);
  const [alignLoading, setAlignLoading] = useState(false);
  const [alignSaving, setAlignSaving] = useState(false);
  const [alignError, setAlignError] = useState<string | null>(null);
  const [alignSavedBanner, setAlignSavedBanner] = useState<string | null>(null);
  const [alignState, setAlignState] = useState<GeometryAlignmentState | null>(null);
  const [rawSnapshot, setRawSnapshot] = useState<ColmapSparseSnapshot | null>(null);
  const [alignDraft, setAlignDraft] = useState<AlignmentDraft>({
    basis: "identity",
    manualEulerDeg: [0, 0, 0],
    pivot: [0, 0, 0],
    gravityUp: null,
    planeNormal: null,
    planeFlip: false,
    selectedGroundId: null,
    showOriginal: false,
    showGizmo: false,
  });

  // 3-point ground plane picking state (GA-P1-02)
  const [pickingPlane, setPickingPlane] = useState(false);
  const [pickedPoints, setPickedPoints] = useState<Vec3[]>([]);
  const [pickError, setPickError] = useState<string | null>(null);
  const pickingPlaneRef = useRef(false);
  pickingPlaneRef.current = pickingPlane;

  // Trajectory & point cloud diagnostics state (GA-P1-01)
  const [diagOpen, setDiagOpen] = useState(false);
  const [diagLoading, setDiagLoading] = useState(false);
  const [diagError, setDiagError] = useState<string | null>(null);
  const [diagReport, setDiagReport] = useState<GeometryDiagnosticsReport | null>(null);
  const [selectedSegId, setSelectedSegId] = useState<string | null>(null);

  const canAlign =
    !isRunning &&
    !!snapshot &&
    snapshot.stage === "final" &&
    !!snapshot.projectDir &&
    !!snapshot.runId;

  const activeRunKey = snapshot?.projectDir && snapshot?.runId
    ? `${snapshot.projectDir}::${snapshot.runId}`
    : null;
  const displaySnapshot =
    alignOpen && rawSnapshot && rawSnapshot.runId === snapshot?.runId
      ? rawSnapshot
      : snapshot;
  const previewSphere = useMemo(
    () => displaySnapshot && getSparsePreviewSphere(displaySnapshot),
    [displaySnapshot]
  );

  // Reset draft & diagnostics whenever geometry run switches or starts running.
  useEffect(() => {
    setAlignOpen(false);
    setAlignState(null);
    setRawSnapshot(null);
    setAlignError(null);
    setAlignSavedBanner(null);
    setPickingPlane(false);
    setPickedPoints([]);
    setPickError(null);
    setDiagOpen(false);
    setDiagReport(null);
    setDiagError(null);
    setSelectedSegId(null);
  }, [activeRunKey]);

  useEffect(() => {
    if (isRunning && (alignOpen || diagOpen)) {
      setAlignOpen(false);
      setDiagOpen(false);
      setPickingPlane(false);
    }
  }, [isRunning, alignOpen, diagOpen]);

  const draftFromState = useCallback((st: GeometryAlignmentState): AlignmentDraft => {
    if (st.activeRecord && !st.sourceHashMismatch && !st.corruptedError) {
      return {
        basis: st.activeRecord.basis,
        manualEulerDeg: [...st.activeRecord.manualEulerDeg] as [number, number, number],
        pivot: [...st.activeRecord.pivot] as [number, number, number],
        // The saved auto-rotation maps the measured up vector to [0,-1,0].
        // Recover it even if the original acquisition batch has been removed.
        gravityUp: st.activeRecord.basis === "explicit_gravity"
          ? st.activeRecord.autoRotation[1].map(v => -v) as Vec3
          : null,
        planeNormal: null,
        planeFlip: false,
        selectedGroundId: null,
        showOriginal: false,
        showGizmo: false,
      };
    }
    return {
      basis: "identity",
      manualEulerDeg: [0, 0, 0],
      pivot: [...st.defaultPivot] as [number, number, number],
      gravityUp: null,
      planeNormal: null,
      planeFlip: false,
      selectedGroundId: null,
      showOriginal: false,
      showGizmo: false,
    };
  }, []);

  const loadAlignmentEditorData = useCallback(async () => {
    if (!snapshot?.projectDir || !snapshot?.runId) return;
    const reqRunId = snapshot.runId;
    setAlignLoading(true);
    setAlignError(null);
    setAlignSavedBanner(null);
    try {
      const [st, raw] = await Promise.all([
        invoke<GeometryAlignmentState>("get_geometry_alignment", {
          projectDir: snapshot.projectDir,
          runId: reqRunId,
        }),
        invoke<ColmapSparseSnapshot>("get_geometry_sparse_data", {
          projectDir: snapshot.projectDir,
          runId: reqRunId,
          modelPlyPath: null,
          applyAlignment: false,
        }),
      ]);
      setAlignState(st);
      setRawSnapshot(raw);
      setAlignDraft(draftFromState(st));
    } catch (err) {
      setAlignError(String(err));
    } finally {
      setAlignLoading(false);
    }
  }, [snapshot?.projectDir, snapshot?.runId, draftFromState]);

  const handleToggleAlign = () => {
    if (!canAlign) return;
    if (alignOpen) {
      setAlignOpen(false);
      return;
    }
    setAlignOpen(true);
    void loadAlignmentEditorData();
  };

  const alignDirty = useMemo(() => {
    if (!alignState) return false;
    const baseline = draftFromState(alignState);
    if (baseline.basis !== alignDraft.basis) return true;
    if (alignDraft.basis === "explicit_gravity" && baseline.gravityUp && alignDraft.gravityUp
        && !isSameEuler(baseline.gravityUp, alignDraft.gravityUp)) return true;
    if (!isSameEuler(baseline.manualEulerDeg, alignDraft.manualEulerDeg)) return true;
    return false;
  }, [alignState, alignDraft, draftFromState]);

  const handleToggleDiag = async () => {
    if (!canAlign || !snapshot?.projectDir || !snapshot?.runId) return;
    if (diagOpen) {
      setDiagOpen(false);
      return;
    }
    setDiagOpen(true);
    if (diagReport && diagReport.geometryRunId === snapshot.runId) return;
    setDiagLoading(true);
    setDiagError(null);
    try {
      const rep = await invoke<GeometryDiagnosticsReport>("get_geometry_diagnostics", {
        projectDir: snapshot.projectDir,
        runId: snapshot.runId,
      });
      setDiagReport(rep);
    } catch (err) {
      setDiagError(String(err));
    } finally {
      setDiagLoading(false);
    }
  };

  const handleSelectDiagSegment = useCallback(
    (seg: TrajectorySegmentDiagnostic) => {
      setSelectedSegId(seg.segmentId);
      const controls = controlsRef.current;
      const worldGroup = worldGroupRef.current;
      if (!controls || !worldGroup || !displaySnapshot) return;
      const camA = displaySnapshot.cameras.find((c) => c.imageId === seg.fromImageId);
      const camB = displaySnapshot.cameras.find((c) => c.imageId === seg.toImageId);
      if (!camA || !camB) return;
      worldGroup.updateMatrixWorld(true);
      const pa = new THREE.Vector3(...camA.position).applyMatrix4(worldGroup.matrixWorld);
      const pb = new THREE.Vector3(...camB.position).applyMatrix4(worldGroup.matrixWorld);
      const mid = pa.clone().add(pb).multiplyScalar(0.5);
      const span = Math.max(pa.distanceTo(pb) * 0.9, (previewSphere?.radius ?? 2) * 0.25);
      controls.frameSphere(new THREE.Sphere(mid, span), new THREE.Vector3(1.1, 0.7, 1.1));
    },
    [displaySnapshot, previewSphere]
  );

  const handleTogglePickPlane = useCallback(() => {
    setPickError(null);
    setPickingPlane((v) => !v);
  }, []);

  const handleSelectGroundCandidate = useCallback((cand: GroundPlaneCandidate) => {
    setPickingPlane(false);
    setPickedPoints([]);
    setPickError(null);
    setAlignSavedBanner(null);
    setAlignError(null);
    setAlignDraft((prev) => ({
      ...prev,
      basis: "manual_plane",
      planeNormal: [...cand.normal] as [number, number, number],
      planeFlip: false,
      selectedGroundId: cand.id,
      showOriginal: false,
    }));
  }, []);

  const handleClearPickedPoints = useCallback(() => {
    setPickedPoints([]);
    setPickError(null);
    setAlignDraft((prev) => ({
      ...prev,
      planeNormal: null,
      planeFlip: false,
      selectedGroundId: null,
      basis: prev.basis === "manual_plane" ? "identity" : prev.basis,
    }));
  }, []);

  const handleFlipPlaneNormal = useCallback(() => {
    setAlignSavedBanner(null);
    setAlignDraft((prev) => {
      if (!prev.planeNormal) return prev;
      const flipped: Vec3 = [
        -prev.planeNormal[0],
        -prev.planeNormal[1],
        -prev.planeNormal[2],
      ];
      return {
        ...prev,
        planeNormal: flipped,
        planeFlip: !prev.planeFlip,
        basis: "manual_plane",
        showOriginal: false,
      };
    });
  }, []);

  const currentAutoRotation = useMemo(() => {
    if (!alignState) return IDENTITY_MAT3;
    if (alignDraft.basis === "camera_up") return alignState.cameraUpCandidate.autoRotation;
    if (alignDraft.basis === "trajectory_plane") return alignState.trajectoryPlaneCandidate.autoRotation;
    if (alignDraft.basis === "explicit_gravity" && alignDraft.gravityUp) {
      return rotationFromTo(alignDraft.gravityUp, [0, -1, 0]) ?? IDENTITY_MAT3;
    }
    if (alignDraft.basis === "manual_plane" && alignDraft.planeNormal) {
      return rotationFromTo(alignDraft.planeNormal, [0, -1, 0]) ?? IDENTITY_MAT3;
    }
    return IDENTITY_MAT3;
  }, [alignState, alignDraft.basis, alignDraft.planeNormal, alignDraft.gravityUp]);

  const handleChangeDraft = useCallback((patch: Partial<AlignmentDraft>) => {
    setAlignSavedBanner(null);
    setAlignError(null);
    setAlignDraft((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleSaveAlign = async () => {
    if (!snapshot?.projectDir || !snapshot?.runId || !alignState) return;
    setAlignSaving(true);
    setAlignError(null);
    setAlignSavedBanner(null);
    try {
      const saved = await invoke<GeometryAlignmentRecord>("save_geometry_alignment", {
        projectDir: snapshot.projectDir,
        runId: snapshot.runId,
        params: {
          basis: alignDraft.basis as AlignmentBasis,
          manualEulerDeg: alignDraft.manualEulerDeg,
          pivot: alignDraft.pivot,
          gravityUp: alignDraft.basis === "explicit_gravity" ? alignDraft.gravityUp : null,
          planeNormal: alignDraft.basis === "manual_plane" ? alignDraft.planeNormal : null,
        },
      });
      const updatedState: GeometryAlignmentState = {
        ...alignState,
        activeRecord: saved,
        sourceHashMismatch: false,
        corruptedError: null,
        revisionHistoryCount: Math.max(alignState.revisionHistoryCount + 1, saved.revision),
      };
      setAlignState(updatedState);
      setAlignDraft((prev) => ({
        ...prev,
        basis: saved.basis,
        manualEulerDeg: [...saved.manualEulerDeg] as [number, number, number],
        pivot: [...saved.pivot] as [number, number, number],
        showOriginal: false,
      }));
      setAlignSavedBanner(`已保存修订 r${saved.revision}`);
      onAlignmentSaved?.(snapshot.runId);
    } catch (err) {
      setAlignError(String(err));
    } finally {
      setAlignSaving(false);
    }
  };

  useEffect(() => {
    if (isRunning) {
      setDismissedDoneBanner(false);
    }
  }, [isRunning]);

  // Initialize Three.js scene once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#0b0f17");

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 400;
    const camera = new THREE.PerspectiveCamera(50, width / height, 0.01, 5000);
    camera.position.set(4, 3, 5);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    const controls = new FirstPersonControls(camera, renderer.domElement);

    const grid = new THREE.GridHelper(20, 20, 0x1e293b, 0x141c2b);
    scene.add(grid);

    const axes = new THREE.AxesHelper(2);
    axes.visible = false;
    scene.add(axes);

    // COLMAP is Y-down; default viewer matrix D = Rx(180°) maps data space into Y-up.
    const worldGroup = new THREE.Group();
    worldGroup.matrixAutoUpdate = false;
    worldGroup.matrix.copy(buildDefaultDisplayFlipMatrix());
    scene.add(worldGroup);

    const diagOverlayGroup = new THREE.Group();
    worldGroup.add(diagOverlayGroup);
    diagOverlayGroupRef.current = diagOverlayGroup;

    const planeOverlayGroup = new THREE.Group();
    worldGroup.add(planeOverlayGroup);
    planeOverlayGroupRef.current = planeOverlayGroup;

    const gizmoPivot = new THREE.Object3D();
    gizmoPivot.rotation.order = "ZYX";
    scene.add(gizmoPivot);

    const gizmo = new TransformControls(camera, renderer.domElement);
    gizmo.setMode("rotate");
    gizmo.setSpace("world");
    gizmo.setSize(0.75);
    const gizmoHelper = gizmo.getHelper();
    gizmoHelper.visible = false;
    gizmo.enabled = false;
    scene.add(gizmoHelper);

    const onDraggingChanged = (event: { value: unknown }) => {
      const dragging = Boolean(event.value);
      gizmoDraggingRef.current = dragging;
      controls.enabled = !dragging;
    };
    const onGizmoChange = () => {
      if (!gizmoDraggingRef.current) return;
      const e = gizmoPivot.rotation;
      const deg: [number, number, number] = [
        roundTenths(THREE.MathUtils.radToDeg(e.x)),
        roundTenths(THREE.MathUtils.radToDeg(e.y)),
        roundTenths(THREE.MathUtils.radToDeg(e.z)),
      ];
      setAlignSavedBanner(null);
      setAlignDraft((prev) => ({
        ...prev,
        manualEulerDeg: deg,
        showOriginal: false,
      }));
    };
    gizmo.addEventListener("dragging-changed", onDraggingChanged);
    gizmo.addEventListener("objectChange", onGizmoChange);

    sceneRef.current = scene;
    cameraRef.current = camera;
    controlsRef.current = controls;
    worldGroupRef.current = worldGroup;
    axesRef.current = axes;
    gizmoPivotRef.current = gizmoPivot;
    gizmoRef.current = gizmo;

    const ro = new ResizeObserver(() => {
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w > 0 && h > 0) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    ro.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      gizmo.removeEventListener("dragging-changed", onDraggingChanged);
      gizmo.removeEventListener("objectChange", onGizmoChange);
      gizmo.detach();
      gizmo.dispose();
      controls.dispose();
      gizmoRef.current = null;
      gizmoPivotRef.current = null;
      diagOverlayGroupRef.current = null;
      planeOverlayGroupRef.current = null;
      axesRef.current = null;
      controlsRef.current = null;
      cameraRef.current = null;
      fittedRunRef.current = null;
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Apply live coordinate alignment matrix (D * T_align) & sync axes/gizmo without rebuilding point cloud.
  useEffect(() => {
    const worldGroup = worldGroupRef.current;
    const axes = axesRef.current;
    const gizmo = gizmoRef.current;
    const gizmoPivot = gizmoPivotRef.current;
    if (!worldGroup) return;

    if (!alignOpen || !rawSnapshot || rawSnapshot.runId !== snapshot?.runId || alignDraft.showOriginal) {
      worldGroup.matrix.copy(buildDefaultDisplayFlipMatrix());
    } else {
      const { q, b } = composeAlignmentTransform(
        currentAutoRotation,
        alignDraft.manualEulerDeg,
        alignDraft.pivot
      );
      worldGroup.matrix.copy(buildViewerMatrix(q, b));
    }
    worldGroup.matrixWorldNeedsUpdate = true;

    if (axes) {
      axes.visible = alignOpen;
      if (previewSphere) {
        const s = Math.max(0.5, previewSphere.radius * 0.45);
        axes.scale.set(s, s, s);
      }
    }

    if (gizmo && gizmoPivot) {
      const active = alignOpen && !alignDraft.showOriginal && alignDraft.showGizmo && !!alignState?.supported;
      if (active) {
        gizmoPivot.position.copy(pivotToViewerSpace(alignDraft.pivot));
        if (!gizmoDraggingRef.current) {
          gizmoPivot.rotation.set(
            THREE.MathUtils.degToRad(alignDraft.manualEulerDeg[0]),
            THREE.MathUtils.degToRad(alignDraft.manualEulerDeg[1]),
            THREE.MathUtils.degToRad(alignDraft.manualEulerDeg[2]),
            "ZYX"
          );
        }
        if (gizmo.object !== gizmoPivot) {
          gizmo.attach(gizmoPivot);
        }
        gizmo.getHelper().visible = true;
        gizmo.enabled = true;
      } else {
        if (gizmo.object) {
          gizmo.detach();
        }
        gizmo.getHelper().visible = false;
        gizmo.enabled = false;
      }
    }
  }, [
    alignOpen,
    rawSnapshot,
    snapshot?.runId,
    alignDraft,
    alignState?.supported,
    currentAutoRotation,
    previewSphere,
  ]);

  useEffect(() => {
    if (!snapshot || !previewSphere) {
      fittedRunRef.current = null;
      prevCameraIdsRef.current = new Set();
      return;
    }

    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;

    const { radius } = previewSphere;
    // Both walking and the wheel use the scale of the framed reconstruction.
    controls.setSceneRadius(radius);
    camera.near = radius * 0.002;
    camera.far = Math.max(5000, radius * 1000);
    camera.updateProjectionMatrix();

    const { projectDir, runId } = snapshot;
    const fittedRun = fittedRunRef.current;
    if (!fittedRun || fittedRun.projectDir !== projectDir || fittedRun.runId !== runId) {
      fittedRunRef.current = { projectDir, runId };
      prevCameraIdsRef.current = new Set();
      fitPreview(controls, previewSphere);
    }
  }, [snapshot, previewSphere]);

  // Update point cloud & camera frustums whenever snapshot updates
  useEffect(() => {
    const worldGroup = worldGroupRef.current;
    if (!worldGroup) return;

    // Clear previous geometry objects
    if (pointsObjRef.current) {
      worldGroup.remove(pointsObjRef.current);
      pointsObjRef.current.geometry.dispose();
      (pointsObjRef.current.material as THREE.Material).dispose();
      pointsObjRef.current = null;
    }
    if (frustumsObjRef.current) {
      worldGroup.remove(frustumsObjRef.current);
      frustumsObjRef.current.geometry.dispose();
      (frustumsObjRef.current.material as THREE.Material).dispose();
      frustumsObjRef.current = null;
    }
    if (trajObjRef.current) {
      worldGroup.remove(trajObjRef.current);
      trajObjRef.current.geometry.dispose();
      (trajObjRef.current.material as THREE.Material).dispose();
      trajObjRef.current = null;
    }

    if (!displaySnapshot || !previewSphere) return;

    // 1. Sparse Point Cloud (THREE.Points)
    if (displaySnapshot.positions.length >= 3) {
      const ptGeo = new THREE.BufferGeometry();
      const posArr = new Float32Array(displaySnapshot.positions);
      const colArr = new Uint8Array(displaySnapshot.colors);
      ptGeo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
      ptGeo.setAttribute("color", new THREE.BufferAttribute(colArr, 3, true));
      const ptMat = new THREE.PointsMaterial({
        size: pointSize,
        vertexColors: true,
        sizeAttenuation: true,
      });
      const points = new THREE.Points(ptGeo, ptMat);
      worldGroup.add(points);
      pointsObjRef.current = points;
    }

    const frustumDepth = previewSphere.radius * 0.055;

    // 2. All Camera Frustums merged into ONE THREE.LineSegments (8 segments = 16 vertices per camera)
    if (displaySnapshot.cameras.length > 0) {
      const numCams = displaySnapshot.cameras.length;
      const verts = new Float32Array(numCams * 16 * 3);
      const cols = new Float32Array(numCams * 16 * 3);
      const trajVerts = new Float32Array(numCams * 3);

      const q = new THREE.Quaternion();
      const p = new THREE.Vector3();
      const v0 = new THREE.Vector3();
      const v1 = new THREE.Vector3();
      const v2 = new THREE.Vector3();
      const v3 = new THREE.Vector3();
      const v4 = new THREE.Vector3();

      const nextIds = new Set<number>();
      let vOffset = 0;

      const pushSeg = (a: THREE.Vector3, b: THREE.Vector3, r: number, g: number, bl: number) => {
        verts[vOffset] = a.x;
        verts[vOffset + 1] = a.y;
        verts[vOffset + 2] = a.z;
        cols[vOffset] = r;
        cols[vOffset + 1] = g;
        cols[vOffset + 2] = bl;

        verts[vOffset + 3] = b.x;
        verts[vOffset + 4] = b.y;
        verts[vOffset + 5] = b.z;
        cols[vOffset + 3] = r;
        cols[vOffset + 4] = g;
        cols[vOffset + 5] = bl;
        vOffset += 6;
      };

      displaySnapshot.cameras.forEach((cam, idx) => {
        nextIds.add(cam.imageId);
        const isNew =
          displaySnapshot.stage === "snapshot" &&
          prevCameraIdsRef.current.size > 0 &&
          !prevCameraIdsRef.current.has(cam.imageId);

        // Highlight newly registered cameras in bright emerald, existing in sky cyan
        const r = isNew ? 0.2 : 0.22;
        const g = isNew ? 0.95 : 0.74;
        const b = isNew ? 0.6 : 0.98;

        p.set(cam.position[0], cam.position[1], cam.position[2]);
        q.set(cam.quaternion[0], cam.quaternion[1], cam.quaternion[2], cam.quaternion[3]);

        trajVerts[idx * 3] = p.x;
        trajVerts[idx * 3 + 1] = p.y;
        trajVerts[idx * 3 + 2] = p.z;

        const halfH = Math.tan(cam.fovY * 0.5) * frustumDepth;
        const halfW = halfH * cam.aspect;

        v0.copy(p);
        v1.set(-halfW, -halfH, frustumDepth).applyQuaternion(q).add(p);
        v2.set(halfW, -halfH, frustumDepth).applyQuaternion(q).add(p);
        v3.set(halfW, halfH, frustumDepth).applyQuaternion(q).add(p);
        v4.set(-halfW, halfH, frustumDepth).applyQuaternion(q).add(p);

        pushSeg(v0, v1, r, g, b);
        pushSeg(v0, v2, r, g, b);
        pushSeg(v0, v3, r, g, b);
        pushSeg(v0, v4, r, g, b);
        pushSeg(v1, v2, r, g, b);
        pushSeg(v2, v3, r, g, b);
        pushSeg(v3, v4, r, g, b);
        pushSeg(v4, v1, r, g, b);
      });

      prevCameraIdsRef.current = nextIds;

      const frustumGeo = new THREE.BufferGeometry();
      frustumGeo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
      frustumGeo.setAttribute("color", new THREE.BufferAttribute(cols, 3));
      const frustumMat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.88,
      });
      const frustumLines = new THREE.LineSegments(frustumGeo, frustumMat);
      frustumLines.visible = showFrustums;
      worldGroup.add(frustumLines);
      frustumsObjRef.current = frustumLines;

      // 3. Camera Trajectory Line
      const trajGeo = new THREE.BufferGeometry();
      trajGeo.setAttribute("position", new THREE.BufferAttribute(trajVerts, 3));
      const trajMat = new THREE.LineBasicMaterial({
        color: 0xf59e0b,
        transparent: true,
        opacity: 0.7,
      });
      const trajLine = new THREE.Line(trajGeo, trajMat);
      trajLine.visible = showTrajectory;
      worldGroup.add(trajLine);
      trajObjRef.current = trajLine;
    }
  }, [displaySnapshot, previewSphere, pointSize, showFrustums, showTrajectory]);

  // Toggle visibility without rebuilding geometry
  useEffect(() => {
    if (frustumsObjRef.current) frustumsObjRef.current.visible = showFrustums;
  }, [showFrustums]);

  useEffect(() => {
    if (trajObjRef.current) trajObjRef.current.visible = showTrajectory;
  }, [showTrajectory]);

  useEffect(() => {
    if (pointsObjRef.current) {
      (pointsObjRef.current.material as THREE.PointsMaterial).size = pointSize;
    }
  }, [pointSize]);

  // 3-point ground plane raycasting click handler (GA-P1-02)
  useEffect(() => {
    const container = containerRef.current;
    if (!container || !pickingPlane || !alignOpen) return;

    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const onPointerUp = (ev: PointerEvent) => {
      if (!pickingPlaneRef.current || ev.button !== 0) return;
      const controls = controlsRef.current;
      const camera = cameraRef.current;
      const points = pointsObjRef.current;
      const worldGroup = worldGroupRef.current;
      if (!controls || controls.didDrag || !camera || !points || !worldGroup) return;

      const rect = container.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      ndc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      ndc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;

      const threshold = Math.max(0.02, (previewSphere?.radius ?? 2) * 0.025);
      raycaster.params.Points = { threshold };
      raycaster.setFromCamera(ndc, camera);
      const hits = raycaster.intersectObject(points, false);
      if (hits.length === 0) {
        setPickError("未命中稀疏点，请靠近地面点云再点击");
        return;
      }
      worldGroup.updateMatrixWorld(true);
      const invMat = worldGroup.matrixWorld.clone().invert();
      const localPt = hits[0].point.clone().applyMatrix4(invMat);
      const newPt: Vec3 = [localPt.x, localPt.y, localPt.z];

      setPickedPoints((prev) => {
        const next = prev.length >= 3 ? [newPt] : [...prev, newPt];
        if (next.length === 3) {
          const check = computePlaneNormalFromThreePoints(next[0], next[1], next[2], false);
          if (!check.ok) {
            setPickError(check.reason);
            // Keep previous valid preview; let user pick again.
            return prev;
          }
          setPickError(null);
          setAlignSavedBanner(null);
          setAlignDraft((d) => ({
            ...d,
            basis: "manual_plane",
            planeNormal: check.normal,
            planeFlip: false,
            showOriginal: false,
          }));
          setPickingPlane(false);
        } else {
          setPickError(null);
        }
        return next;
      });
    };

    container.addEventListener("pointerup", onPointerUp);
    return () => container.removeEventListener("pointerup", onPointerUp);
  }, [pickingPlane, alignOpen, previewSphere]);

  // Render picked plane markers, triangle, and normal arrow inside worldGroup (GA-P1-02)
  useEffect(() => {
    const group = planeOverlayGroupRef.current;
    if (!group) return;
    while (group.children.length > 0) {
      const child = group.children.pop()!;
      if ((child as THREE.Mesh).geometry) (child as THREE.Mesh).geometry.dispose();
      const mat = (child as THREE.Mesh).material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    }
    if (!alignOpen) return;

    // If a RANSAC candidate plane is selected (without 3 picked points), show its disc & normal arrow.
    if (pickedPoints.length === 0 && alignDraft.selectedGroundId && alignState?.groundPlaneReport) {
      const cand = alignState.groundPlaneReport.candidates.find(
        (c) => c.id === alignDraft.selectedGroundId
      );
      if (cand) {
        const center = new THREE.Vector3(...cand.center);
        const dir = new THREE.Vector3(...(alignDraft.planeNormal ?? cand.normal)).normalize();
        const rad = Math.max(0.8, (previewSphere?.radius ?? 2) * 0.4);
        const discGeo = new THREE.CircleGeometry(rad, 32);
        const discMat = new THREE.MeshBasicMaterial({
          color: cand.classification === "ground_candidate" ? 0x34d399 : 0xfbbf24,
          transparent: true,
          opacity: 0.16,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        const disc = new THREE.Mesh(discGeo, discMat);
        disc.position.copy(center);
        disc.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), dir);
        group.add(disc);
        const len = Math.max(0.5, (previewSphere?.radius ?? 2) * 0.25);
        group.add(
          new THREE.ArrowHelper(
            dir,
            center,
            len,
            cand.classification === "ground_candidate" ? 0x34d399 : 0xfbbf24,
            len * 0.22,
            len * 0.12
          )
        );
      }
      return;
    }

    if (pickedPoints.length === 0) return;

    const r = Math.max(0.03, (previewSphere?.radius ?? 2) * 0.015);
    const sphereGeo = new THREE.SphereGeometry(r, 12, 12);
    const sphereMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    for (const pt of pickedPoints) {
      const m = new THREE.Mesh(sphereGeo, sphereMat);
      m.position.set(pt[0], pt[1], pt[2]);
      group.add(m);
    }

    if (pickedPoints.length === 3) {
      const [p0, p1, p2] = pickedPoints;
      const triGeo = new THREE.BufferGeometry();
      const verts = new Float32Array([
        p0[0], p0[1], p0[2],
        p1[0], p1[1], p1[2],
        p2[0], p2[1], p2[2],
      ]);
      triGeo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
      const triMat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.25,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      group.add(new THREE.Mesh(triGeo, triMat));

      const loopGeo = new THREE.BufferGeometry();
      loopGeo.setAttribute(
        "position",
        new THREE.BufferAttribute(
          new Float32Array([
            p0[0], p0[1], p0[2],
            p1[0], p1[1], p1[2],
            p2[0], p2[1], p2[2],
            p0[0], p0[1], p0[2],
          ]),
          3
        )
      );
      group.add(new THREE.Line(loopGeo, new THREE.LineBasicMaterial({ color: 0x7dd3fc })));

      if (alignDraft.planeNormal) {
        const center = new THREE.Vector3(
          (p0[0] + p1[0] + p2[0]) / 3,
          (p0[1] + p1[1] + p2[1]) / 3,
          (p0[2] + p1[2] + p2[2]) / 3
        );
        const dir = new THREE.Vector3(...alignDraft.planeNormal).normalize();
        const len = Math.max(0.5, (previewSphere?.radius ?? 2) * 0.25);
        const arrow = new THREE.ArrowHelper(dir, center, len, 0x34d399, len * 0.22, len * 0.12);
        group.add(arrow);
      }
    }
  }, [
    alignOpen,
    pickedPoints,
    alignDraft.planeNormal,
    alignDraft.selectedGroundId,
    alignState?.groundPlaneReport,
    previewSphere,
  ]);

  // Highlight suspicious and selected trajectory segments inside worldGroup (GA-P1-01)
  useEffect(() => {
    const group = diagOverlayGroupRef.current;
    if (!group) return;
    while (group.children.length > 0) {
      const child = group.children.pop()!;
      if ((child as THREE.Mesh).geometry) (child as THREE.Mesh).geometry.dispose();
      const mat = (child as THREE.Mesh).material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    }
    if (!diagOpen || !diagReport || !displaySnapshot) return;

    const camMap = new Map<number, [number, number, number]>();
    for (const c of displaySnapshot.cameras) {
      camMap.set(c.imageId, c.position);
    }

    const suspiciousVerts: number[] = [];
    let selectedPair: [[number, number, number], [number, number, number]] | null = null;
    for (const seg of diagReport.segments) {
      const pa = camMap.get(seg.fromImageId);
      const pb = camMap.get(seg.toImageId);
      if (!pa || !pb) continue;
      if (seg.segmentId === selectedSegId) {
        selectedPair = [pa, pb];
      } else if (seg.isSuspicious) {
        suspiciousVerts.push(pa[0], pa[1], pa[2], pb[0], pb[1], pb[2]);
      }
    }

    if (suspiciousVerts.length > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(suspiciousVerts), 3));
      const mat = new THREE.LineBasicMaterial({ color: 0xf87171, depthTest: false });
      const lines = new THREE.LineSegments(geo, mat);
      lines.renderOrder = 5;
      group.add(lines);
    }

    if (selectedPair) {
      const [pa, pb] = selectedPair;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute(
        "position",
        new THREE.BufferAttribute(new Float32Array([...pa, ...pb]), 3)
      );
      const mat = new THREE.LineBasicMaterial({ color: 0xfde047, depthTest: false });
      const line = new THREE.LineSegments(geo, mat);
      line.renderOrder = 6;
      group.add(line);

      const r = Math.max(0.04, (previewSphere?.radius ?? 2) * 0.02);
      const sGeo = new THREE.SphereGeometry(r, 12, 12);
      const sMat = new THREE.MeshBasicMaterial({ color: 0xfde047, depthTest: false });
      for (const p of selectedPair) {
        const m = new THREE.Mesh(sGeo, sMat);
        m.position.set(p[0], p[1], p[2]);
        m.renderOrder = 6;
        group.add(m);
      }
    }
  }, [diagOpen, diagReport, displaySnapshot, selectedSegId, previewSphere]);

  const handleResetView = () => {
    if (!controlsRef.current || !previewSphere) return;
    fitPreview(controlsRef.current, previewSphere);
  };

  const regRate =
    snapshot && snapshot.totalImages > 0
      ? (snapshot.registeredImages / snapshot.totalImages) * 100
      : 0;
  const regLevel = regRate >= 80 ? "ok" : regRate >= 50 ? "warn" : "bad";
  const errAvail = snapshot ? snapshot.reprojErrorAvailable : false;
  const errLevel =
    !snapshot || !errAvail
      ? "dim"
      : snapshot.meanReprojError <= 1.0
      ? "ok"
      : snapshot.meanReprojError <= 2.0
      ? "warn"
      : "bad";
  const activeEngine = runningEngine || geometryProgress?.engine || snapshot?.engine || "colmap";
  const isAi = activeEngine === "vggt" || activeEngine === "mast3r";
  const activeGeoProg = geometryProgress;

  return (
    <div className="colmap-viewport-root">
      <div ref={containerRef} className="colmap-canvas-host" />
      {snapshot && !isRunning && (
        <div className="nav-hint">
          <strong>第一人称</strong>：拖拽原地转头 · 滚轮前后移动 · 点击画布后 <strong>W/A/S/D</strong> 行走 ·{" "}
          <strong>Q/E</strong> 升降 · <strong>Shift</strong> 加速
        </div>
      )}

      {/* Top-Left Quality Check Card (hidden when diagnostics panel occupies left edge) */}
      {snapshot && !diagOpen && (
        <div className="colmap-quality-card">
          <div className="quality-card-header">
            {snapshot.stage === "final" ? (
              <>
                <CheckCircle2 size={14} className="q-icon-ok" />
                <span>
                  {snapshot.engine === "mast3r" ? "MASt3R AI 几何" : snapshot.engine === "vggt" ? "VGGT AI 几何" : "COLMAP 稀疏重建"} · 质量检查 (相对尺度)
                </span>
              </>
            ) : (
              <>
                <Sparkles size={14} className="q-icon-live" />
                <span>实时生长中 · 快照 #{snapshot.snapshotId}</span>
              </>
            )}
          </div>
          <div className="quality-metrics-grid">
            <div className="q-metric">
              <span className="q-label">
                {snapshot.engine === "vggt" || snapshot.engine === "mast3r" ? "预测覆盖帧数" : "SfM 匹配注册率"}
              </span>
              <strong className={`q-val q-${regLevel}`}>
                {snapshot.registeredImages}/{snapshot.totalImages} ({regRate.toFixed(0)}%)
              </strong>
            </div>
            <div className="q-metric">
              <span className="q-label">初始点云数</span>
              <strong className="q-val">{snapshot.pointCount.toLocaleString()}</strong>
            </div>
            <div className="q-metric">
              <span className="q-label">重投影误差</span>
              <strong className={`q-val q-${errLevel}`}>
                {errAvail ? `${snapshot.meanReprojError.toFixed(2)} px` : "不可用"}
              </strong>
            </div>
          </div>
        </div>
      )}

      {/* Top-Right Viewport Controls */}
      <div className="colmap-toolbar">
        <button
          className={`mini-btn ${showFrustums ? "active-pill" : ""}`}
          onClick={() => setShowFrustums((v) => !v)}
          title="显示/隐藏相机视锥体"
        >
          {showFrustums ? <Eye size={13} /> : <EyeOff size={13} />} 相机
        </button>
        <button
          className={`mini-btn ${showTrajectory ? "active-pill" : ""}`}
          onClick={() => setShowTrajectory((v) => !v)}
          title="显示/隐藏相机轨迹连线"
        >
          <GitCommitHorizontal size={13} /> 轨迹
        </button>
        <div className="pt-size-ctrl" title="调整稀疏点云大小">
          <span>点径</span>
          <input
            type="range"
            min={0.01}
            max={0.12}
            step={0.005}
            value={pointSize}
            onChange={(e) => setPointSize(Number(e.target.value))}
          />
        </div>
        <button
          className={`mini-btn ${diagOpen ? "active-pill" : ""}`}
          onClick={() => void handleToggleDiag()}
          disabled={!canAlign}
          title={canAlign ? "打开轨迹与点云诊断" : "重建完成后可用轨迹诊断"}
        >
          <Activity size={13} /> 轨迹诊断
        </button>
        <button
          className={`mini-btn ${alignOpen ? "active-pill" : ""}`}
          onClick={handleToggleAlign}
          disabled={!canAlign}
          title={
            canAlign
              ? "打开坐标系校正（自动调平与 XYZ 手动微调）"
              : "重建完成后可用坐标校正"
          }
        >
          <Compass size={13} /> 坐标校正
        </button>
        <button className="mini-btn" onClick={handleResetView} title="重置视角">
          <Maximize2 size={13} /> 重置视角
        </button>
      </div>

      {diagOpen && canAlign && (
        <TrajectoryDiagnosticsPanel
          report={diagReport}
          loading={diagLoading}
          error={diagError}
          selectedSegmentId={selectedSegId}
          staticPort={staticPort}
          onSelectSegment={handleSelectDiagSegment}
          onClose={() => setDiagOpen(false)}
        />
      )}

      {alignOpen && canAlign && (
        <GeometryAlignmentPanel
          state={alignState}
          loading={alignLoading}
          saving={alignSaving}
          error={alignError}
          draft={alignDraft}
          dirty={alignDirty}
          savedBanner={alignSavedBanner}
          pickingPlane={pickingPlane}
          pickedCount={pickedPoints.length}
          pickError={pickError}
          onTogglePickPlane={handleTogglePickPlane}
          onFlipPlaneNormal={handleFlipPlaneNormal}
          onClearPickedPoints={handleClearPickedPoints}
          onSelectGroundCandidate={handleSelectGroundCandidate}
          onChangeDraft={handleChangeDraft}
          onResetManual={() =>
            handleChangeDraft({ manualEulerDeg: [0, 0, 0], showOriginal: false })
          }
          onRestoreOriginal={() =>
            handleChangeDraft({
              basis: "identity",
              manualEulerDeg: [0, 0, 0],
              showOriginal: false,
            })
          }
          onCancel={() => {
            if (alignState) {
              setAlignDraft(draftFromState(alignState));
            }
            setAlignError(null);
            setAlignSavedBanner(null);
          }}
          onSave={() => void handleSaveAlign()}
          onClose={() => setAlignOpen(false)}
        />
      )}

      {/* Bottom Floating Phase Progress / Completion Bar */}
      {(isRunning ||
        (colmapStatus === "completed" &&
          (progress?.phase === "done" || activeGeoProg?.phase === "done") &&
          !dismissedDoneBanner)) && (
        <div className={`colmap-phase-overlay ${!isRunning ? "phase-done-banner" : ""}`}>
          <div className="phase-steps" style={{ justifyContent: "space-between" }}>
            {isAi ? (
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                {[
                  ["load_model", "加载模型"], ["infer", "几何推理"],
                  ...(activeEngine === "vggt" ? [["ba", "BA（可选）"]] : []),
                  ["export", "导出"], ["validate", "校验"],
                ].map(([st, label], i) => {
                  const done = !isRunning || activeGeoProg?.phase === "done";
                  const active = isRunning && activeGeoProg?.phase === st;
                  return (
                    <span
                      key={st}
                      className={`phase-pill ${done ? "done" : active ? "active" : ""}`}
                    >
                      {i + 1}. {label}
                    </span>
                  );
                })}
              </div>
            ) : (
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span
                  className={`phase-pill ${
                    !isRunning || (progress && progress.overallPercent >= 25)
                      ? "done"
                      : progress?.phase === "feature_extraction"
                      ? "active"
                      : ""
                  }`}
                >
                  1. 特征提取
                </span>
                <span
                  className={`phase-pill ${
                    !isRunning || (progress && progress.overallPercent >= 50)
                      ? "done"
                      : progress?.phase === "feature_matching"
                      ? "active"
                      : ""
                  }`}
                >
                  2. 特征匹配
                </span>
                <span
                  className={`phase-pill ${
                    !isRunning || progress?.phase === "done"
                      ? "done"
                      : progress?.phase === "mapper"
                      ? "active"
                      : ""
                  }`}
                >
                  3. 稀疏三维生长
                </span>
              </div>
            )}
            {!isRunning && (
              <button
                className="mini-btn"
                onClick={() => setDismissedDoneBanner(true)}
                title="关闭完成提示"
              >
                知道了
              </button>
            )}
          </div>
          <div className="phase-meta">
            <span>
              {!isRunning && snapshot
                ? `几何重建已完成：${snapshot.registeredImages}/${snapshot.totalImages} 帧 · ${snapshot.pointCount.toLocaleString()} 点，可检查报告后进入训练或 Mask`
                : activeGeoProg?.phaseLabel ?? progress?.phaseLabel ?? "准备中..."}
            </span>
            {isRunning && !isAi && progress && progress.total > 0 && (
              <span>
                {progress.processed} / {progress.total} ({progress.phasePercent.toFixed(0)}%)
              </span>
            )}
            {isRunning && isAi && activeGeoProg?.peakVramMb && (
              <span>显存峰值 {activeGeoProg.peakVramMb.toFixed(0)} MB</span>
            )}
            {(activeGeoProg || progress) && (
              <span>耗时 {(activeGeoProg?.elapsedSecs ?? progress?.elapsedSecs ?? 0).toFixed(0)}s</span>
            )}
          </div>
          <div className="progress-track">
            <div
              className={`progress-fill ${
                isRunning && (activeGeoProg?.indeterminate || (!activeGeoProg && !progress))
                  ? "indeterminate"
                  : ""
              }`}
              style={
                !isRunning
                  ? { width: "100%" }
                  : activeGeoProg && !activeGeoProg.indeterminate
                  ? { width: `${activeGeoProg.overallPercent}%` }
                  : progress
                  ? { width: `${progress.overallPercent}%` }
                  : undefined
              }
            />
          </div>
        </div>
      )}

      {/* Empty State when no snapshot yet and not running */}
      {!snapshot && !isRunning && (
        <div className="colmap-empty-overlay">
          <Camera size={32} style={{ opacity: 0.45 }} />
          <div>
            {hasColmap
              ? "正在加载已有几何重建点云与相机轨迹..."
              : `在左侧选择引擎并运行重建后，将在此预览 ${keepImageCount} 帧相机轨迹与稀疏点云`}
          </div>
        </div>
      )}
    </div>
  );
};

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import { Viewer, SceneFormat } from "@mkkellogg/gaussian-splats-3d";
import { attachFirstPersonControls, createSplatViewer, disposeSplatViewer, frameViewerToBounds, ViewPreset } from "../utils/splatViewerUtils";
import { Camera, Crop, PreviewModel, SceneNode, Vector } from "./types";

export type SceneTool = "select" | "translate" | "rotate" | "scale" | "crop";
export type FocusRequest = { id?: string; preset: ViewPreset };
export type ViewObject = { node: SceneNode; preview: PreviewModel };
export type PickMarker = { position: Vector; label: string; color?: string };

type LoadedScene = { position: THREE.Vector3; quaternion: THREE.Quaternion; scale: THREE.Vector3; visible: boolean };
type Runtime = {
  camera: THREE.PerspectiveCamera;
  controls: { enabled: boolean; target: THREE.Vector3; update: () => void; addEventListener: (event: string, cb: () => void) => void; removeEventListener: (event: string, cb: () => void) => void };
  renderer: THREE.WebGLRenderer;
  getSplatScene: (index: number) => LoadedScene;
  getSplatMesh: () => { getSceneIndexForSplat: (index: number) => number };
  raycaster: {
    setFromCameraAndScreenPosition: (camera: THREE.Camera, point: THREE.Vector2, size: THREE.Vector2) => void;
    intersectSplatMesh: (mesh: unknown, hits: Array<{ splatIndex: number; origin?: THREE.Vector3 }>) => void;
  };
  forceRenderNextFrame: () => void;
};

interface CanvasProps {
  port: number;
  objects: ViewObject[];
  selected: string | null;
  tool: SceneTool;
  space: "world" | "local";
  pivot: "center" | "origin";
  showGrid: boolean;
  bgColor?: string;
  walkMode?: boolean;
  cropDraft?: { nodeId: string; crop: Crop } | null;
  pickedMarkers?: PickMarker[];
  camera: { current: Camera | null };
  focus: FocusRequest | null;
  onSelect: (id: string | null) => void;
  onPickPoint?: (point: Vector, nodeId: string | null) => void;
  onCameraChange: () => void;
  onTransform: (nodeId: string, patch: Partial<SceneNode>) => void;
}

function modelBox(preview: PreviewModel): THREE.Box3 {
  const b = preview.fullBounds;
  return new THREE.Box3(new THREE.Vector3(b.minX, b.minY, b.minZ), new THREE.Vector3(b.maxX, b.maxY, b.maxZ));
}

function localPivot(preview: PreviewModel, pivot: CanvasProps["pivot"]) {
  return pivot === "center" ? modelBox(preview).getCenter(new THREE.Vector3()) : new THREE.Vector3();
}

export function pivotAdjustedTransform(
  node: SceneNode, preview: PreviewModel | undefined, pivot: CanvasProps["pivot"],
  nextRotation: SceneNode["rotationXyzw"], nextScale: number,
): Vector {
  if (!preview || pivot === "origin") return node.position;
  const local = localPivot(preview, pivot);
  const before = local.clone().applyQuaternion(new THREE.Quaternion(...node.rotationXyzw)).multiplyScalar(node.scale);
  const after = local.applyQuaternion(new THREE.Quaternion(...nextRotation)).multiplyScalar(nextScale);
  return new THREE.Vector3(...node.position).add(before).sub(after).toArray();
}

function applyNode(target: LoadedScene, node: SceneNode) {
  target.position.fromArray(node.position);
  target.quaternion.fromArray(node.rotationXyzw).normalize();
  target.scale.setScalar(node.scale);
  target.visible = node.visible;
}

export function SceneCanvas(props: CanvasProps) {
  const host = useRef<HTMLDivElement>(null);
  const latest = useRef(props);
  latest.current = props;
  const sync = useRef<(() => void) | null>(null);
  const focusAction = useRef<((focus?: FocusRequest) => void) | null>(null);
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [failed, setFailed] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [axes, setAxes] = useState<[Vector, Vector, Vector]>([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
  const key = JSON.stringify(props.objects.map(({ node, preview }) => [node.id, preview.path]));

  useEffect(() => {
    const container = host.current;
    if (!container) return;
    const modelIds = latest.current.objects.map(({ node }) => node.id);
    if (!modelIds.length) {
      setLoading(false);
      setFailed("");
      return;
    }
    const stage = new THREE.Scene();
    const grid = new THREE.GridHelper(20, 20, "#334155", "#263248");
    const box = new THREE.Box3();
    const outline = new THREE.Box3Helper(box, "#38bdf8");
    const outlineGroup = new THREE.Group();
    const cropBox = new THREE.Box3();
    const cropOutline = new THREE.Box3Helper(cropBox, "#f59e0b");
    const cropGroup = new THREE.Group();
    const markersGroup = new THREE.Group();
    const handle = new THREE.Object3D();
    outlineGroup.add(outline);
    cropGroup.add(cropOutline);
    stage.add(grid, outlineGroup, cropGroup, markersGroup, handle);
    let viewer: Viewer | null = null;
    let gizmo: TransformControls | null = null;
    let disposeEvents: (() => void) | undefined;
    let disposeWalk: (() => void) | null = null;
    let orbitControls: Runtime["controls"] | null = null;
    let live = true;
    setLoading(true);
    setProgress(0);
    setFailed("");

    async function load() {
      const initial = latest.current;
      const created = createSplatViewer(container!, {
        threeScene: stage, dynamicScene: true, selfDrivenMode: true, useBuiltInControls: true,
        sharedMemoryForWorkers: false, sphericalHarmonicsDegree: 2, enableOptionalEffects: true,
        cameraUp: initial.camera.current?.up ?? [0, 1, 0],
        initialCameraPosition: initial.camera.current?.position ?? [3, 2, 4],
        initialCameraLookAt: initial.camera.current?.target ?? [0, 0, 0],
      });
      viewer = created;
      const runtime = created as unknown as Runtime;
      if (initial.bgColor) runtime.renderer.setClearColor(new THREE.Color(initial.bgColor), 1);
      await created.addSplatScenes(initial.objects.map(({ preview }) => ({
        path: "http://127.0.0.1:" + initial.port + "/file?path=" + encodeURIComponent(preview.path),
        format: SceneFormat.Ply,
        splatAlphaRemovalThreshold: 1,
      })), false, (percent) => { if (live) setProgress(Math.round(percent)); });
      if (!live) return;
      orbitControls = runtime.controls;
      const canvas = runtime.renderer.domElement;
      const controls = new TransformControls(runtime.camera, canvas);
      gizmo = controls;
      controls.setSize(0.8);
      stage.add(controls.getHelper());
      let edit: { object: ViewObject; pivot: THREE.Vector3; patch: Partial<SceneNode> | null } | null = null;
      let lastDown: { x: number; y: number; onHandle: boolean } | null = null;
      const indexById = new Map(modelIds.map((id, index) => [id, index]));

      function updateAxesGizmo() {
        const inv = runtime.camera.quaternion.clone().invert();
        const project = (v: THREE.Vector3): Vector => {
          const r = v.applyQuaternion(inv);
          return [r.x, -r.y, r.z];
        };
        setAxes([
          project(new THREE.Vector3(1, 0, 0)),
          project(new THREE.Vector3(0, 1, 0)),
          project(new THREE.Vector3(0, 0, 1)),
        ]);
      }

      function rememberCamera(userChanged = false) {
        const ctrl = runtime.controls;
        latest.current.camera.current = {
          position: runtime.camera.position.toArray(),
          target: ctrl ? ctrl.target.toArray() : [0, 0, 0],
          up: runtime.camera.up.toArray(),
        };
        updateAxesGizmo();
        if (userChanged) latest.current.onCameraChange();
      }

      function updateOutline(node: SceneNode, preview: PreviewModel) {
        box.copy(modelBox(preview));
        outlineGroup.position.fromArray(node.position);
        outlineGroup.quaternion.fromArray(node.rotationXyzw);
        outlineGroup.scale.setScalar(node.scale);
        outlineGroup.visible = node.visible;
        const draft = latest.current.cropDraft?.nodeId === node.id ? latest.current.cropDraft.crop : node.cropLocal;
        if (draft) {
          cropBox.set(new THREE.Vector3(...draft.min), new THREE.Vector3(...draft.max));
          cropGroup.position.fromArray(node.position);
          cropGroup.quaternion.fromArray(node.rotationXyzw);
          cropGroup.scale.setScalar(node.scale);
          cropGroup.visible = node.visible;
        } else {
          cropGroup.visible = false;
        }
      }

      function syncMarkers() {
        while (markersGroup.children.length) {
          const child = markersGroup.children.pop() as THREE.Mesh;
          child.geometry.dispose();
          (child.material as THREE.Material).dispose();
        }
        const markers = latest.current.pickedMarkers ?? [];
        if (!markers.length) return;
        const sizeBase = Math.max(runtime.camera.position.distanceTo(runtime.controls?.target ?? new THREE.Vector3()) * 0.014, 0.02);
        for (const marker of markers) {
          const mesh = new THREE.Mesh(
            new THREE.SphereGeometry(sizeBase, 14, 14),
            new THREE.MeshBasicMaterial({ color: marker.color ?? "#f59e0b", depthTest: false }),
          );
          mesh.renderOrder = 999;
          mesh.position.fromArray(marker.position);
          markersGroup.add(mesh);
        }
      }

      sync.current = () => {
        const current = latest.current;
        grid.visible = current.showGrid;
        if (current.bgColor) runtime.renderer.setClearColor(new THREE.Color(current.bgColor), 1);
        else runtime.renderer.setClearColor(0x000000, 0);

        const wantWalk = Boolean(current.walkMode) && current.tool === "select" && !current.onPickPoint;
        if (wantWalk && !disposeWalk) {
          disposeWalk = attachFirstPersonControls(created);
        } else if (!wantWalk && disposeWalk) {
          disposeWalk();
          disposeWalk = null;
          if (orbitControls) runtime.controls = orbitControls;
        }

        for (const { node } of current.objects) {
          const index = indexById.get(node.id);
          if (index !== undefined && node.id !== edit?.object.node.id) applyNode(runtime.getSplatScene(index), node);
        }
        const object = current.objects.find(({ node }) => node.id === current.selected);
        if (!edit) {
          outlineGroup.visible = false;
          cropGroup.visible = false;
          if (object && indexById.has(object.node.id)) updateOutline(object.node, object.preview);
          if (object && object.node.visible && !object.node.locked && (current.tool === "translate" || current.tool === "rotate" || current.tool === "scale")) {
            const { node, preview } = object;
            handle.quaternion.fromArray(node.rotationXyzw);
            handle.position.copy(localPivot(preview, current.pivot)).applyQuaternion(handle.quaternion)
              .multiplyScalar(node.scale).add(new THREE.Vector3(...node.position));
            handle.scale.setScalar(node.scale);
            controls.setMode(current.tool);
            controls.setSpace(current.space);
            controls.attach(handle);
          } else {
            controls.detach();
          }
        }
        syncMarkers();
        updateAxesGizmo();
        runtime.forceRenderNextFrame();
      };
      focusAction.current = (request) => {
        const bound = new THREE.Box3();
        for (const { node, preview } of latest.current.objects) {
          if (request?.id ? node.id !== request.id : !node.visible) continue;
          const matrix = new THREE.Matrix4().compose(
            new THREE.Vector3(...node.position), new THREE.Quaternion(...node.rotationXyzw), new THREE.Vector3().setScalar(node.scale),
          );
          const bounds = node.cropLocal
            ? new THREE.Box3(new THREE.Vector3(...node.cropLocal.min), new THREE.Vector3(...node.cropLocal.max))
            : modelBox(preview);
          bound.union(bounds.applyMatrix4(matrix));
        }
        if (bound.isEmpty()) return;
        frameViewerToBounds(created, {
          minX: bound.min.x, minY: bound.min.y, minZ: bound.min.z, maxX: bound.max.x, maxY: bound.max.y, maxZ: bound.max.z,
        }, "y-up", false, request?.preset);
        rememberCamera(Boolean(request));
        runtime.forceRenderNextFrame();
      };

      controls.addEventListener("mouseDown", () => {
        const object = latest.current.objects.find(({ node }) => node.id === latest.current.selected);
        if (!object || object.node.locked) return;
        if (runtime.controls) runtime.controls.enabled = false;
        edit = { object, pivot: localPivot(object.preview, latest.current.pivot), patch: null };
        if (lastDown) lastDown.onHandle = true;
      });
      controls.addEventListener("objectChange", () => {
        if (!edit) return;
        const index = indexById.get(edit.object.node.id);
        if (index === undefined) return;
        const axis = controls.axis;
        const component = axis === "Y" ? handle.scale.y : axis === "Z" ? handle.scale.z : handle.scale.x;
        const scale = Math.max(0.000001, component);
        const q = handle.quaternion.clone().normalize();
        const position = handle.position.clone().sub(edit.pivot.clone().applyQuaternion(q).multiplyScalar(scale));
        const patch = { position: position.toArray(), rotationXyzw: q.toArray(), scale };
        edit.patch = patch;
        const node = { ...edit.object.node, ...patch };
        applyNode(runtime.getSplatScene(index), node);
        updateOutline(node, edit.object.preview);
        runtime.forceRenderNextFrame();
      });
      const finish = (commit: boolean) => {
        if (!edit) return;
        const { object, patch } = edit;
        edit = null;
        if (runtime.controls) runtime.controls.enabled = true;
        if (commit && patch) latest.current.onTransform(object.node.id, patch);
        else sync.current?.();
      };
      controls.addEventListener("mouseUp", () => finish(true));
      const pointerDown = (event: PointerEvent) => {
        lastDown = event.button === 0 ? { x: event.clientX, y: event.clientY, onHandle: false } : null;
      };
      const pointerUp = (event: PointerEvent) => {
        const down = lastDown;
        lastDown = null;
        if (!down || down.onHandle || Math.hypot(event.clientX - down.x, event.clientY - down.y) > 4) return;
        const bounds = canvas.getBoundingClientRect();
        const point = new THREE.Vector2(event.clientX - bounds.left, event.clientY - bounds.top);
        const hits: Array<{ splatIndex: number; origin?: THREE.Vector3 }> = [];
        const mesh = runtime.getSplatMesh();
        runtime.raycaster.setFromCameraAndScreenPosition(runtime.camera, point, new THREE.Vector2(bounds.width, bounds.height));
        runtime.raycaster.intersectSplatMesh(mesh, hits);
        const hit = hits[0];
        const hitNodeId = hit ? modelIds[mesh.getSceneIndexForSplat(hit.splatIndex)] ?? null : null;
        if (latest.current.onPickPoint) {
          if (hit?.origin) latest.current.onPickPoint([hit.origin.x, hit.origin.y, hit.origin.z], hitNodeId);
          return;
        }
        latest.current.onSelect(hitNodeId);
      };
      const cancelDrag = () => {
        if (!edit) return;
        finish(false);
        controls.reset();
      };
      const keyDown = (event: KeyboardEvent) => {
        if (event.key === "Escape" && edit) {
          event.preventDefault();
          cancelDrag();
        }
      };
      const cameraChanged = () => { if (!edit) rememberCamera(true); };
      canvas.addEventListener("pointerdown", pointerDown, true);
      canvas.addEventListener("pointerup", pointerUp);
      canvas.addEventListener("pointercancel", cancelDrag);
      orbitControls.addEventListener("end", cameraChanged);
      window.addEventListener("keydown", keyDown);
      window.addEventListener("blur", cancelDrag);
      disposeEvents = () => {
        disposeWalk?.();
        disposeWalk = null;
        rememberCamera();
        indexById.clear();
        while (markersGroup.children.length) {
          const child = markersGroup.children.pop() as THREE.Mesh;
          child.geometry.dispose();
          (child.material as THREE.Material).dispose();
        }
        canvas.removeEventListener("pointerdown", pointerDown, true);
        canvas.removeEventListener("pointerup", pointerUp);
        canvas.removeEventListener("pointercancel", cancelDrag);
        orbitControls?.removeEventListener("end", cameraChanged);
        window.removeEventListener("keydown", keyDown);
        window.removeEventListener("blur", cancelDrag);
      };
      sync.current();
      if (initial.camera.current) {
        runtime.camera.position.fromArray(initial.camera.current.position);
        runtime.camera.up.fromArray(initial.camera.current.up);
        runtime.controls.target.fromArray(initial.camera.current.target);
        runtime.controls.update();
        updateAxesGizmo();
      } else focusAction.current();
      created.start();
      setLoading(false);
    }

    void load().catch((err: unknown) => {
      if (!live) return;
      setLoading(false);
      setFailed(String(err));
    });
    return () => {
      live = false;
      disposeEvents?.();
      sync.current = null;
      focusAction.current = null;
      gizmo?.dispose();
      grid.geometry.dispose();
      grid.material.dispose();
      outline.geometry.dispose();
      cropOutline.geometry.dispose();
      const materials = [
        ...(Array.isArray(outline.material) ? outline.material : [outline.material]),
        ...(Array.isArray(cropOutline.material) ? cropOutline.material : [cropOutline.material]),
      ];
      materials.forEach((material) => material.dispose());
      if (viewer) disposeSplatViewer(viewer);
    };
  }, [key, props.port, attempt]);

  useEffect(() => {
    sync.current?.();
  }, [props.objects, props.selected, props.tool, props.space, props.pivot, props.showGrid, props.bgColor, props.walkMode, props.cropDraft, props.pickedMarkers]);
  useEffect(() => { if (props.focus) focusAction.current?.(props.focus); }, [props.focus]);

  const axisColors = ["#ef4444", "#22c55e", "#38bdf8"] as const;
  const axisLabels = ["X", "Y", "Z"] as const;

  return (
    <div className="scene-canvas-frame" style={props.bgColor ? { background: props.bgColor } : undefined}>
      <div ref={host} className="scene-canvas-host" />
      <svg className="scene-axes-gizmo" width="56" height="56" viewBox="-28 -28 56 56" aria-hidden="true">
        <circle r="24" fill="#0b0f1799" stroke="#263248" strokeWidth="1" />
        {axes.map((vec, i) => {
          const ex = vec[0] * 17;
          const ey = vec[1] * 17;
          return <g key={axisLabels[i]}>
            <line x1="0" y1="0" x2={ex} y2={ey} stroke={axisColors[i]} strokeWidth="1.8" strokeLinecap="round" />
            <text x={vec[0] * 21} y={vec[1] * 21 + 3} fill={axisColors[i]} fontSize="9" fontWeight="700" textAnchor="middle">{axisLabels[i]}</text>
          </g>;
        })}
      </svg>
      {loading && <div className="scene-canvas-message" role="status">正在载入 {props.objects.length} 个模型 · {progress}%</div>}
      {failed && <div className="scene-canvas-message" role="alert">
        {failed}<button className="mini-btn" onClick={() => setAttempt((value) => value + 1)}>重新加载</button>
      </div>}
    </div>
  );
}

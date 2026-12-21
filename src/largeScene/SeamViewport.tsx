import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { SceneFormat } from "@mkkellogg/gaussian-splats-3d";
import * as THREE from "three";
import { createSplatViewer, disposeSplatViewer, ViewerControlsLike } from "../utils/splatViewerUtils";

type Vec3 = [number, number, number];
interface Props {
  projectDir: string;
  revisionId: string;
  seamIndex: number;
  staticPort: number;
  boundsMin: Vec3;
  boundsMax: Vec3;
}
interface Preview {
  baselinePath: string | null;
  fusedPath: string | null;
}

export function SeamViewport({ projectDir, revisionId, seamIndex, staticPort, boundsMin, boundsMax }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const pose = useRef<{ eye: Vec3; target: Vec3 }>();
  const [preview, setPreview] = useState<Preview | null>(null);
  const [baseline, setBaseline] = useState(true);
  const [failure, setFailure] = useState("");
  useEffect(() => {
    let active = true;
    void invoke<Preview>("ls_inspect_seam", { projectDir, revisionId, seamIndex })
      .then((result) => { if (active) setPreview(result); })
      .catch((error) => { if (active) setFailure(String(error)); });
    return () => { active = false; };
  }, [projectDir, revisionId, seamIndex]);

  useEffect(() => {
    const host = container.current;
    const path = baseline ? preview?.baselinePath : preview?.fusedPath;
    if (!host || !path) return;
    const box = new THREE.Box3(new THREE.Vector3(...boundsMin), new THREE.Vector3(...boundsMax));
    const center = box.getCenter(new THREE.Vector3());
    const span = Math.max(box.getSize(new THREE.Vector3()).length(), 0.01);
    const scene = new THREE.Scene();
    const outline = new THREE.Box3Helper(box, 0x38bdf8);
    scene.add(outline);
    let viewer: ReturnType<typeof createSplatViewer>;
    try {
      viewer = createSplatViewer(host, {
        threeScene: scene, cameraUp: [0, -1, 0], sharedMemoryForWorkers: false,
        initialCameraPosition: pose.current?.eye ?? center.clone().add(new THREE.Vector3(1, -1, -1).multiplyScalar(span)).toArray(),
        initialCameraLookAt: pose.current?.target ?? center.toArray(),
      });
    } catch (error) {
      setFailure(String(error));
      outline.dispose();
      return;
    }
    let active = true;
    const url = `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(path)}`;
    void viewer.addSplatScene(url, { format: SceneFormat.Ply, showLoadingUI: false })
      .then(() => { if (active) viewer.start(); })
      .catch((error) => { if (active) setFailure(String(error)); });
    return () => {
      active = false;
      const v = viewer as ViewerControlsLike;
      if (v.camera && v.controls) pose.current = { eye: v.camera.position.toArray(), target: v.controls.target.toArray() };
      void disposeSplatViewer(viewer).finally(() => outline.dispose());
    };
  }, [preview, baseline, staticPort, boundsMin, boundsMax]);

  return <div className="ls-pack">
    <div className="ls-queue-actions">
      <button className="mini-btn" aria-pressed={baseline} onClick={() => setBaseline(true)}>硬切基线</button>
      <button className="mini-btn" aria-pressed={!baseline} onClick={() => setBaseline(false)}>融合结果</button>
    </div>
    <div ref={container} className="ls-pack-canvas" />
    {failure && <p className="error-text" role="alert">{failure}</p>}
    {!failure && !preview && <p className="muted">正在准备接缝样本</p>}
    {!failure && preview && !(baseline ? preview.baselinePath : preview.fusedPath) &&
      <p className="muted">这个接缝范围没有可显示的高斯点</p>}
  </div>;
}

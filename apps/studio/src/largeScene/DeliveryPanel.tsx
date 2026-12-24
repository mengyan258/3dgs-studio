import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";
import { LsQueueSnapshot } from "../types";
import { PackViewport } from "./PackViewport";
import { ScenePackView } from "./packSelection";
import { SeamViewport } from "./SeamViewport";
import "./viewports.css";

interface Seam {
  blocks: [string, string];
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  sharedTrainingViews: number;
  missingTrainingAnchors: number;
  repairedTrainingAnchors: number;
  validationAnchors: number;
  baselineValidationAnchors: number;
  fusedValidationAnchors: number;
}

interface DeliveryView {
  report: {
    revisionId: string;
    baselinePoints: string;
    fusedPoints: string;
    addedPoints: string;
    seams: Seam[];
    outsideValidationAnchors: number;
    outsideCovered: number;
  };
  baselinePath: string;
  fusedPath: string;
}

interface Props {
  queue: LsQueueSnapshot | null;
  staticPort: number | null;
  projectDir: string;
  onRetrainPrepared: (runId: string) => void;
}

interface PackSummary {
  revisionId: string;
  finestPointCount: string;
}

export function DeliveryPanel({ queue, staticPort, projectDir, onRetrainPrepared }: Props) {
  const [view, setView] = useState<DeliveryView | null>(null);
  const [pack, setPack] = useState<ScenePackView | null>(null);
  const [revisions, setRevisions] = useState<PackSummary[]>([]);
  const [mode, setMode] = useState<"seam" | "pack">("seam");
  const [seamIndex, setSeamIndex] = useState(0);
  const [task, setTask] = useState<{ id: string; label: string } | null>(null);
  const [failure, setFailure] = useState("");
  const [notice, setNotice] = useState("");
  const [retrainBlock, setRetrainBlock] = useState("");
  const generation = useRef(0);
  const runId = queue?.runId;

  useEffect(() => {
    let active = true;
    void invoke<PackSummary[]>("ls_list_scene_packs", { projectDir })
      .then((result) => { if (active) setRevisions(result); })
      .catch((e) => { if (active) setFailure(String(e)); });
    return () => { active = false; };
  }, [projectDir, pack?.revisionId]);

  useEffect(() => {
    const id = ++generation.current;
    setView(null);
    setPack(null);
    setMode("seam");
    setSeamIndex(0);
    setRetrainBlock("");
    setFailure("");
    setNotice("");
    if (!projectDir || !runId) return;
    void invoke<DeliveryView | null>("ls_read_delivery", { projectDir, runId }).then((result) => {
      if (id === generation.current) setView(result);
    }).catch((e) => {
      if (id === generation.current) setFailure(String(e));
    });
    void invoke<ScenePackView | null>("ls_open_scene_pack", { projectDir, runId }).then((result) => {
      if (id === generation.current) setPack(result);
    }).catch((e) => {
      if (id === generation.current) setFailure(String(e));
    });
    return () => { generation.current += 1; };
  }, [projectDir, runId]);

  async function run<T>(label: string, command: string, args: object, accept: (value: T) => void) {
    if (!projectDir || task) return;
    const id = crypto.randomUUID();
    const current = generation.current;
    setTask({ id, label });
    setFailure("");
    setNotice("");
    try {
      const result = await invoke<T>(command, { ...args, projectDir, taskId: id });
      if (current === generation.current) accept(result);
    } catch (e) {
      if (current === generation.current) setFailure(String(e));
    } finally {
      setTask(null);
    }
  }

  async function exportPly(baseline: boolean) {
    if (!view) return;
    const destination = await save({
      defaultPath: `${queue?.versionName ?? "large-scene"}-${baseline ? "baseline" : "fused"}.ply`,
      filters: [{ name: "高斯 PLY", extensions: ["ply"] }],
    });
    if (destination) await run("导出 PLY", "ls_export_delivery", {
      revisionId: view.report.revisionId, destination, baseline,
    }, () => setNotice(`已导出 ${destination}`));
  }

  async function transfer(copy: boolean) {
    const directory = await open({ directory: true, multiple: false });
    if (!directory || Array.isArray(directory)) return;
    if (copy && pack) {
      await run<string>("复制场景包", "ls_copy_scene_pack", {
        revisionId: pack.revisionId, destination: directory,
      }, (path) => setNotice(`已复制场景包至 ${path}`));
    } else if (!copy) {
      await run<ScenePackView>("导入场景包", "ls_import_scene_pack", { source: directory }, (result) => {
        setPack(result);
        setMode("pack");
      });
    }
  }

  async function selectRevision(revisionId: string) {
    const current = generation.current;
    try {
      const view = await invoke<ScenePackView>("ls_open_scene_pack_revision", { projectDir, revisionId });
      if (current !== generation.current) return;
      setPack(view);
      setMode("pack");
      setFailure("");
    } catch (e) {
      if (current === generation.current) setFailure(String(e));
    }
  }

  const report = view?.report;
  const seam = report?.seams[seamIndex];
  return <div className="ls-cal-container">
    <div className="ls-cal-card">
      <div className="ls-section-title">接缝检查与场景交付</div>
      <div className="ls-queue-actions">
        <button className="mini-btn" disabled={!runId || queue?.status !== "completed" || !!task}
          onClick={() => void run<DeliveryView>("生成融合修订", "ls_build_delivery", { runId }, setView)}>
          生成融合修订
        </button>
        <button className="mini-btn" disabled={!view || !!task} onClick={() => void exportPly(false)}>导出融合 PLY</button>
        <button className="mini-btn" disabled={!view || !!task} onClick={() => void exportPly(true)}>导出硬切基线</button>
        <button className="mini-btn" disabled={!report || !!task} onClick={() => report && void run<ScenePackView>(
          "发布场景包", "ls_build_scene_pack", { fusionRevision: report.revisionId }, (result) => {
            setPack(result);
            setMode("pack");
          },
        )}>发布分层场景包</button>
        <button className="mini-btn" disabled={!!task} onClick={() => void transfer(false)}>导入场景包</button>
        {pack && <button className="mini-btn" disabled={!!task} onClick={() => void transfer(true)}>复制场景包</button>}
        {task && <button className="mini-btn"
          onClick={() => void invoke("cancel_scene_export", { taskId: task.id }).catch((e) => setFailure(String(e)))}>
          取消{task.label}
        </button>}
      </div>
      {!report && <p className="muted">在队列页选择一组已完成的训练结果，然后生成融合修订。</p>}
      {report && <p className="muted">
        修订 {report.revisionId.slice(0, 12)} · 基线 {report.baselinePoints} 点 · 融合 {report.fusedPoints} 点 · 补入 {report.addedPoints} 点
      </p>}
      {queue?.status === "completed" && <div className="ls-queue-actions">
        <select aria-label="选择要重训的块" value={retrainBlock} onChange={(e) => setRetrainBlock(e.target.value)}>
          <option value="">选择要重训的块</option>
          {queue.blocks.map((block) => <option key={block.blockId} value={block.blockId}>{block.blockId}</option>)}
        </select>
        <button className="mini-btn" disabled={!retrainBlock || !!task}
          onClick={() => void run<LsQueueSnapshot>("创建局部重训队列", "ls_prepare_block_retrain", {
            runId, blockId: retrainBlock,
          }, (snapshot) => onRetrainPrepared(snapshot.runId))}>创建局部重训队列</button>
      </div>}
      {notice && <p role="status">{notice}</p>}
      {failure && <p className="error-text" role="alert">{failure}</p>}
      {revisions.length > 0 && <label>场景包修订{" "}
        <select value={pack?.revisionId ?? ""} onChange={(e) => e.target.value && void selectRevision(e.target.value)}>
          <option value="">选择要查看的修订</option>
          {revisions.map((item) => <option key={item.revisionId} value={item.revisionId}>
            {item.revisionId.slice(0, 12)} · {item.finestPointCount} 点
          </option>)}
        </select>
      </label>}
    </div>
    {pack && <div className="ls-queue-actions">
      <button className="mini-btn" aria-pressed={mode === "seam"} onClick={() => setMode("seam")}>检查接缝</button>
      <button className="mini-btn" aria-pressed={mode === "pack"} onClick={() => setMode("pack")}>分层查看</button>
    </div>}
    {mode === "pack" && pack && projectDir && <PackViewport projectDir={projectDir} pack={pack} />}
    {mode === "seam" && report && seam && projectDir && <div className="ls-cal-card">
      <label>相邻块{" "}
        <select value={seamIndex} onChange={(event) => setSeamIndex(Number(event.target.value))}>
          {report.seams.map((item, i) => <option key={item.blocks.join("/") } value={i}>{item.blocks.join(" / ")}</option>)}
        </select>
      </label>
      <p className="muted">
        共视训练图 {seam.sharedTrainingViews} 张 · 补齐 {seam.repairedTrainingAnchors} / {seam.missingTrainingAnchors} 个缺失观测点
      </p>
      <p className="muted">
        {seam.validationAnchors
          ? `接缝内验证轨迹覆盖 ${seam.baselineValidationAnchors} → ${seam.fusedValidationAnchors} / ${seam.validationAnchors}`
          : "这条接缝没有留出的验证轨迹"}
        {" · "}
        {report.outsideValidationAnchors
          ? `接缝外覆盖 ${report.outsideCovered} / ${report.outsideValidationAnchors}`
          : "接缝外没有留出的验证轨迹"}
      </p>
      {staticPort && <SeamViewport key={`${report.revisionId}:${seamIndex}`}
        {...{ projectDir, staticPort, seamIndex, boundsMin: seam.boundsMin, boundsMax: seam.boundsMax }}
        revisionId={report.revisionId} />}
    </div>}
  </div>;
}

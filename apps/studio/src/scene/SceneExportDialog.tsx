import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { save } from "@tauri-apps/plugin-dialog";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import { ExportResult, ModelInfo, SceneDocument } from "./types";
import { formatBytes } from "../utils/splatViewerUtils";

type Selection = { document: SceneDocument; scenePath: string | null; nodeIds: string[] };
type Plan = {
  pointCountUpperBound: number;
  byteUpperBound: number;
  shDegree: number;
  nodes: Array<{ nodeId: string; model: ModelInfo; cropped: boolean }>;
};
type Progress = { taskId: string; scanned: number; total: number };

export function SceneExportDialog({ document, scenePath, blocked, onClose, onDone, onPreview }: {
  document: SceneDocument;
  scenePath: string | null;
  blocked: boolean;
  onClose: () => void;
  onDone: () => void;
  onPreview: (path: string) => void;
}) {
  const [ids, setIds] = useState(() => document.nodes.filter((node) => node.visible).map((node) => node.id));
  const [nodeIssues, setNodeIssues] = useState<Map<string, string>>(new Map());
  const [register, setRegister] = useState(true);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [planning, setPlanning] = useState(false);
  const [error, setError] = useState("");
  const [progress, setProgress] = useState<Progress | null>(null);
  const [result, setResult] = useState<ExportResult | null>(null);
  const [busy, setBusy] = useState(false);
  const task = useRef<string | null>(null);

  useEffect(() => {
    let current = true;
    setPlan(null);
    setError("");
    setPlanning(ids.length > 0);
    if (ids.length) {
      invoke<Plan>("plan_scene_export", { selection: { document, scenePath, nodeIds: ids } satisfies Selection })
        .then((next) => {
          if (!current) return;
          setPlan(next);
          setNodeIssues((prev) => {
            const copy = new Map(prev);
            ids.forEach((id) => copy.delete(id));
            return copy;
          });
        })
        .catch(async (err: unknown) => {
          if (!current) return;
          setError(String(err));
          const issues = new Map<string, string>();
          await Promise.all(ids.map(async (id) => {
            try {
              await invoke<Plan>("plan_scene_export", { selection: { document, scenePath, nodeIds: [id] } satisfies Selection });
            } catch (nodeErr) {
              issues.set(id, String(nodeErr));
            }
          }));
          if (current) setNodeIssues(issues);
        })
        .finally(() => { if (current) setPlanning(false); });
    }
    return () => { current = false; };
  }, [document, ids, scenePath]);

  const excludedCount = document.nodes.length - ids.length;

  useEffect(() => {
    const listener = listen<Progress>("scene-export-progress", ({ payload }) => {
      if (task.current === payload.taskId) setProgress(payload);
    });
    return () => { void listener.then((dispose) => dispose(), () => {}); };
  }, []);

  async function run() {
    if (!plan || busy || blocked) return;
    setBusy(true);
    setError("");
    setProgress(null);
    try {
      const name = document.name.replace(/[\\/:*?"<>|]/g, "_");
      const path = await save({ defaultPath: name + ".ply", filters: [{ name: "高斯 PLY", extensions: ["ply"] }] });
      if (!path) return;
      const taskId = crypto.randomUUID();
      task.current = taskId;
      const next = await invoke<ExportResult>("start_scene_export", {
        taskId, selection: { document, scenePath, nodeIds: ids } satisfies Selection, path, registerResult: register,
      });
      setResult(next);
      onDone();
    } catch (err) {
      setError(String(err));
    } finally {
      task.current = null;
      setBusy(false);
    }
  }

  return (
    <div className="modal-backdrop workbench-overlay" onClick={() => !busy && onClose()}>
      <section className="modal-card workbench-dialog" role="dialog" aria-modal="true" aria-labelledby="scene-export-title" onClick={(event) => event.stopPropagation()}>
        <header className="modal-header">
          <h3 id="scene-export-title">导出合并 PLY</h3>
          <button className="mini-btn" disabled={busy} onClick={onClose}>关闭</button>
        </header>
        {result ? <>
          <p role="status">已导出 {result.pointCount.toLocaleString()} 个高斯点 · {formatBytes(result.bytes)}</p>
          <p className="workbench-path">{result.path}</p>
          {result.indexWarning && <p className="workbench-error" role="alert">文件已写入，登记失败。{result.indexWarning}</p>}
          <div className="workbench-actions">
            <button className="icon-btn" onClick={() => onPreview(result.path)}>预览结果</button>
            <button className="icon-btn" onClick={() => void revealItemInDir(result.path).catch((err) => setError(String(err)))}>定位文件</button>
          </div>
        </> : <>
          <div className="workbench-checklist">
            {document.nodes.map((node) => {
              const info = plan?.nodes.find((entry) => entry.nodeId === node.id);
              const issue = nodeIssues.get(node.id);
              return <label key={node.id}>
                <input type="checkbox" checked={ids.includes(node.id)} disabled={busy}
                  onChange={(event) => setIds((previous) => event.target.checked ? [...previous, node.id] : previous.filter((id) => id !== node.id))} />
                <span>{node.name}</span>
                {issue ? <small className="workbench-error" title={issue}>修订不可用（可取消勾选）</small>
                  : <small>{node.cropLocal ? "有裁剪" : ""} {info ? "SH " + info.model.shDegree : ""}</small>}
              </label>;
            })}
          </div>
          {planning && <p role="status">正在检查所选修订…</p>}
          <p className="workbench-path">
            将导出 {ids.length} 个对象{excludedCount > 0 ? `，已排除 ${excludedCount} 个` : ""}
            {plan ? ` · 最多 ${plan.pointCountUpperBound.toLocaleString()} 点 · ${formatBytes(plan.byteUpperBound)} · SH ${plan.shDegree}` : ""}
          </p>
          <label className="workbench-checkbox"><input type="checkbox" checked={register} disabled={busy}
            onChange={(event) => setRegister(event.target.checked)} /> 将结果登记到模型库</label>
          {busy && <progress max={Math.max(progress?.total ?? 1, 1)} value={progress?.scanned} aria-label="合并进度" />}
          {blocked && !busy && <p>当前有其他任务占用运行资源。</p>}
          <div className="workbench-actions">
            {busy && <button className="icon-btn" onClick={() => {
              if (task.current) void invoke("cancel_scene_export", { taskId: task.current }).catch((err) => setError(String(err)));
            }}>取消导出</button>}
            <button className="primary-btn" disabled={!plan || busy || blocked} onClick={() => void run()}>选择目标并导出</button>
          </div>
        </>}
        {error && <p className="workbench-error" role="alert">{error}</p>}
      </section>
    </div>
  );
}

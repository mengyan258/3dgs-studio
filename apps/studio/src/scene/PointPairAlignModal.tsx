import { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { Trash2 } from "lucide-react";
import { PickMarker, SceneCanvas, ViewObject } from "./SceneCanvas";
import { AlignmentResult, Camera, PointPair, Vector } from "./types";

interface Props {
  port: number;
  target: ViewObject;
  candidates: ViewObject[];
  initialReferenceId: string;
  onApply: (patch: Pick<AlignmentResult, "position" | "rotationXyzw" | "scale">) => void;
  onClose: () => void;
}

interface DraftPair {
  id: string;
  target: Vector | null; // point on reference object (world space)
  source: Vector | null; // point on aligning object (local space)
}

function fmtVec(v: Vector | null) {
  return v ? v.map((n) => n.toFixed(3)).join(", ") : "点击模型表面拾取";
}

export function PointPairAlignModal({ port, target, candidates, initialReferenceId, onApply, onClose }: Props) {
  const [refId, setRefId] = useState(initialReferenceId);
  const [pairs, setPairs] = useState<DraftPair[]>([]);
  const [activeSide, setActiveSide] = useState<{ pairId: string; side: "target" | "source" } | null>(null);
  const [solution, setSolution] = useState<AlignmentResult | null>(null);
  const [solveError, setSolveError] = useState("");
  const [previewOverlay, setPreviewOverlay] = useState(false);

  const refCamera = useRef<Camera | null>(null);
  const srcCamera = useRef<Camera | null>(null);
  const overlayCamera = useRef<Camera | null>(null);

  const reference = candidates.find((item) => item.node.id === refId) ?? candidates[0];

  const completePairs: PointPair[] = useMemo(
    () => pairs.filter((p): p is { id: string; target: Vector; source: Vector } => Boolean(p.target && p.source))
      .map((p) => ({ target: p.target, source: p.source })),
    [pairs],
  );

  useEffect(() => {
    setSolution(null);
    setSolveError("");
    if (completePairs.length < 3) return;
    let active = true;
    invoke<AlignmentResult>("solve_point_pair_alignment", { pairs: completePairs })
      .then((res) => { if (active) setSolution(res); })
      .catch((err: unknown) => { if (active) setSolveError(String(err)); });
    return () => { active = false; };
  }, [completePairs]);

  function handlePick(side: "target" | "source", point: Vector) {
    setPairs((prev) => {
      if (activeSide && activeSide.side === side) {
        const next = prev.map((p) => p.id === activeSide.pairId ? { ...p, [side]: point } : p);
        setActiveSide(null);
        return next;
      }
      const pending = prev.find((p) => p[side] === null);
      if (pending) {
        return prev.map((p) => p.id === pending.id ? { ...p, [side]: point } : p);
      }
      return [...prev, { id: crypto.randomUUID(), target: side === "target" ? point : null, source: side === "source" ? point : null }];
    });
  }

  const refMarkers: PickMarker[] = pairs.flatMap((p, index) =>
    p.target ? [{ position: p.target, label: `#${index + 1}`, color: "#38bdf8" }] : []);
  const srcMarkers: PickMarker[] = pairs.flatMap((p, index) =>
    p.source ? [{ position: p.source, label: `#${index + 1}`, color: "#f59e0b" }] : []);

  const targetLocal: ViewObject = useMemo(() => ({
    ...target,
    node: { ...target.node, position: [0, 0, 0], rotationXyzw: [0, 0, 0, 1], scale: 1, visible: true, locked: true },
  }), [target]);

  const refView: ViewObject = useMemo(() => ({
    ...reference,
    node: { ...reference.node, visible: true, locked: true },
  }), [reference]);

  const alignedOverlay: ViewObject | null = solution ? {
    ...target,
    node: {
      ...target.node,
      position: solution.position,
      rotationXyzw: solution.rotationXyzw,
      scale: solution.scale,
      visible: true,
      locked: true,
    },
  } : null;

  let completeIndex = 0;

  return (
    <div className="modal-backdrop workbench-overlay" onClick={onClose}>
      <section className="modal-card workbench-dialog workbench-align-modal" role="dialog" aria-modal="true"
        aria-labelledby="align-modal-title" onClick={(event) => event.stopPropagation()}>
        <header className="modal-header">
          <h3 id="align-modal-title">对应点辅助对齐 — {target.node.name}</h3>
          <div className="workbench-actions">
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <span>参考对象</span>
              <select value={reference.node.id} onChange={(e) => { setRefId(e.target.value); setPairs([]); }}>
                {candidates.map((c) => <option key={c.node.id} value={c.node.id}>{c.node.name}</option>)}
              </select>
            </label>
            <button className="mini-btn" disabled={!solution} aria-pressed={previewOverlay}
              onClick={() => setPreviewOverlay((v) => !v)}>
              {previewOverlay ? "返回双视图拾取" : "预览叠放"}
            </button>
            <button className="mini-btn" onClick={onClose}>取消</button>
          </div>
        </header>

        {previewOverlay && alignedOverlay ? (
          <div className="align-overlay-canvas">
            <SceneCanvas port={port} objects={[refView, alignedOverlay]} selected={null}
              tool="select" space="world" pivot="center" showGrid={true}
              camera={overlayCamera} focus={null} onSelect={() => {}} onCameraChange={() => {}} onTransform={() => {}} />
          </div>
        ) : (
          <div className="align-split-views">
            <div className="align-pane">
              <div className="align-pane-header">
                <strong>左侧 · 参考：{reference.node.name}</strong>
                <span>{activeSide?.side === "target" ? "正在重选左侧点…" : "点击模型拾取参考点"}</span>
              </div>
              <SceneCanvas port={port} objects={[refView]} selected={null} tool="select" space="world" pivot="center"
                showGrid={true} pickedMarkers={refMarkers} camera={refCamera} focus={null}
                onSelect={() => {}} onPickPoint={(pt) => handlePick("target", pt)}
                onCameraChange={() => {}} onTransform={() => {}} />
            </div>
            <div className="align-pane">
              <div className="align-pane-header">
                <strong>右侧 · 待对齐：{target.node.name}</strong>
                <span>{activeSide?.side === "source" ? "正在重选右侧点…" : "点击模型拾取对应点"}</span>
              </div>
              <SceneCanvas port={port} objects={[targetLocal]} selected={null} tool="select" space="world" pivot="center"
                showGrid={true} pickedMarkers={srcMarkers} camera={srcCamera} focus={null}
                onSelect={() => {}} onPickPoint={(pt) => handlePick("source", pt)}
                onCameraChange={() => {}} onTransform={() => {}} />
            </div>
          </div>
        )}

        <div className="align-pairs-panel">
          <div className="align-pairs-summary">
            <span>已拾取 {completePairs.length} / 至少 3 对不共线点</span>
            {solution && (
              <span className="tag-ok">
                求解成功 · 缩放 {solution.scale.toFixed(4)} · RMSE {solution.rmse.toFixed(4)}
              </span>
            )}
            {solveError && <span className="workbench-error" role="alert">{solveError}</span>}
            <span className="scene-toolbar-spacer" />
            <button className="mini-btn" disabled={!pairs.length} onClick={() => setPairs([])}>清空点对</button>
            <button className="primary-btn" disabled={!solution}
              onClick={() => solution && onApply({ position: solution.position, rotationXyzw: solution.rotationXyzw, scale: solution.scale })}>
              应用对齐
            </button>
          </div>
          <div className="align-pairs-list">
            {pairs.length === 0 ? (
              <p className="workbench-path">请在左右两个视口中分别点击同一门框、墙角或显著特征点，至少选取 3 对不在同一直线上的点。</p>
            ) : pairs.map((pair, idx) => {
              const residual = pair.target && pair.source && solution ? solution.residuals[completeIndex++] : null;
              return (
                <div key={pair.id} className="align-pair-row">
                  <strong>#{idx + 1}</strong>
                  <button className="mini-btn" aria-pressed={activeSide?.pairId === pair.id && activeSide.side === "target"}
                    onClick={() => setActiveSide({ pairId: pair.id, side: "target" })}>
                    参考: {fmtVec(pair.target)}
                  </button>
                  <button className="mini-btn" aria-pressed={activeSide?.pairId === pair.id && activeSide.side === "source"}
                    onClick={() => setActiveSide({ pairId: pair.id, side: "source" })}>
                    待对齐: {fmtVec(pair.source)}
                  </button>
                  <span className="align-residual">{residual !== null ? `残差 ${residual.toFixed(4)}` : "待成对"}</span>
                  <button className="icon-btn" aria-label="删除点对" onClick={() => setPairs((prev) => prev.filter((p) => p.id !== pair.id))}>
                    <Trash2 size={13} />
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      </section>
    </div>
  );
}

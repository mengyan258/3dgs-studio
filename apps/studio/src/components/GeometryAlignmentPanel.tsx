import React from "react";
import { AlertTriangle, Check, Compass, RotateCcw, Undo2, X } from "lucide-react";
import type {
  AlignmentBasis,
  AlignmentConfidence,
  GeometryAlignmentState,
  GroundPlaneCandidate,
  PlaneClassification,
} from "../types";

export interface AlignmentDraft {
  basis: AlignmentBasis;
  manualEulerDeg: [number, number, number];
  pivot: [number, number, number];
  gravityUp: [number, number, number] | null;
  planeNormal: [number, number, number] | null;
  planeFlip: boolean;
  selectedGroundId: string | null;
  showOriginal: boolean;
  showGizmo: boolean;
}

interface Props {
  state: GeometryAlignmentState | null;
  loading: boolean;
  saving: boolean;
  error: string | null;
  draft: AlignmentDraft;
  dirty: boolean;
  savedBanner: string | null;
  pickingPlane: boolean;
  pickedCount: number;
  pickError: string | null;
  onTogglePickPlane: () => void;
  onFlipPlaneNormal: () => void;
  onClearPickedPoints: () => void;
  onSelectGroundCandidate: (cand: GroundPlaneCandidate) => void;
  onChangeDraft: (patch: Partial<AlignmentDraft>) => void;
  onResetManual: () => void;
  onRestoreOriginal: () => void;
  onCancel: () => void;
  onSave: () => void;
  onClose: () => void;
}

const CONF_LABEL: Record<AlignmentConfidence, string> = {
  high: "高",
  medium: "中",
  low: "低",
  unavailable: "不可用",
};

const CONF_COLOR: Record<AlignmentConfidence, string> = {
  high: "#34d399",
  medium: "#fbbf24",
  low: "#f87171",
  unavailable: "#94a3b8",
};

const PLANE_CLASS_LABEL: Record<PlaneClassification, string> = {
  ground_candidate: "疑似地面",
  wall_suspected: "疑似墙面",
  ceiling_suspected: "疑似天花板",
  slope_suspected: "疑似坡面",
  low_support: "低支持",
};

const PLANE_CLASS_COLOR: Record<PlaneClassification, string> = {
  ground_candidate: "#34d399",
  wall_suspected: "#f87171",
  ceiling_suspected: "#fbbf24",
  slope_suspected: "#fb923c",
  low_support: "#94a3b8",
};

const AXIS_LABELS = ["X（俯仰）", "Y（航向）", "Z（横滚）"] as const;

export const GeometryAlignmentPanel: React.FC<Props> = ({
  state,
  loading,
  saving,
  error,
  draft,
  dirty,
  savedBanner,
  pickingPlane,
  pickedCount,
  pickError,
  onTogglePickPlane,
  onFlipPlaneNormal,
  onClearPickedPoints,
  onSelectGroundCandidate,
  onChangeDraft,
  onResetManual,
  onRestoreOriginal,
  onCancel,
  onSave,
  onClose,
}) => {
  const handleEulerChange = (axis: 0 | 1 | 2, val: number) => {
    if (!Number.isFinite(val)) return;
    const clamped = Math.max(-180, Math.min(180, Math.round(val * 10) / 10));
    const next: [number, number, number] = [...draft.manualEulerDeg];
    next[axis] = clamped;
    onChangeDraft({ manualEulerDeg: next, showOriginal: false });
  };

  const activeCand =
    draft.basis === "camera_up"
      ? state?.cameraUpCandidate
      : draft.basis === "trajectory_plane"
      ? state?.trajectoryPlaneCandidate
      : draft.basis === "explicit_gravity"
      ? state?.gravityCandidate
      : null;

  return (
    <div
      className="geo-align-panel"
      onPointerDown={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
      style={{
        position: "absolute",
        top: 46,
        right: 10,
        width: 312,
        maxHeight: "calc(100% - 62px)",
        overflowY: "auto",
        zIndex: 25,
        background: "rgba(15, 23, 42, 0.94)",
        backdropFilter: "blur(10px)",
        border: "1px solid rgba(148, 163, 184, 0.25)",
        borderRadius: 10,
        padding: 12,
        color: "#e2e8f0",
        fontSize: 12,
        display: "flex",
        flexDirection: "column",
        gap: 10,
        boxShadow: "0 10px 28px rgba(0, 0, 0, 0.45)",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, fontSize: 13 }}>
          <Compass size={14} color="#38bdf8" />
          <span>坐标校正</span>
          {state?.activeRecord && (
            <span
              style={{
                fontSize: 10,
                padding: "1px 6px",
                borderRadius: 99,
                background: state.activeRecord.isIdentity
                  ? "rgba(148,163,184,0.2)"
                  : "rgba(56,189,248,0.2)",
                color: state.activeRecord.isIdentity ? "#cbd5e1" : "#7dd3fc",
              }}
            >
              r{state.activeRecord.revision}
              {state.activeRecord.isIdentity ? " · 原始" : ""}
            </span>
          )}
        </div>
        <button className="mini-btn" onClick={onClose} title="收起面板" style={{ padding: "2px 5px" }}>
          <X size={13} />
        </button>
      </div>

      {loading && (
        <div style={{ color: "#94a3b8", padding: "12px 0", textAlign: "center" }}>
          正在分析稀疏重建坐标系...
        </div>
      )}

      {!loading && state && !state.supported && (
        <div style={{ color: "#fbbf24", fontSize: 11, lineHeight: 1.5 }}>
          {state.unsupportedReason || "当前几何版本暂不支持坐标校正"}
        </div>
      )}

      {!loading && state && state.supported && (
        <>
          {(state.sourceHashMismatch || state.corruptedError) && (
            <div
              style={{
                background: "rgba(239,68,68,0.16)",
                border: "1px solid rgba(239,68,68,0.45)",
                borderRadius: 6,
                padding: "6px 8px",
                fontSize: 11,
                color: "#fecaca",
                display: "flex",
                gap: 6,
              }}
            >
              <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 1 }} />
              <span>
                {state.corruptedError ||
                  "源稀疏文件哈希与已保存的校正记录不一致，请重新确认并应用后再启动新训练。"}
              </span>
            </div>
          )}

          {/* Basis selector */}
          <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
            <div style={{ color: "#94a3b8", fontSize: 11, display: "flex", justifyContent: "space-between" }}>
              <span>自动调平依据（目标 -Y 朝上，经视口翻转后 +Y 朝上）</span>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 4 }}>
              {(
                [
                  { id: "identity", label: "原始" },
                  { id: "camera_up", label: "相机" },
                  { id: "trajectory_plane", label: "轨迹面" },
                  { id: "manual_plane", label: "三点面" },
                ] as { id: AlignmentBasis; label: string }[]
              ).map((opt) => {
                const disabled =
                  (opt.id === "camera_up" && !state.cameraUpCandidate.available) ||
                  (opt.id === "trajectory_plane" && !state.trajectoryPlaneCandidate.available) ||
                  (opt.id === "manual_plane" && !draft.planeNormal && !pickingPlane);
                const selected = draft.basis === opt.id;
                return (
                  <button
                    key={opt.id}
                    className={`mini-btn ${selected ? "active-pill" : ""}`}
                    disabled={disabled || saving}
                    onClick={() => {
                      if (opt.id === "manual_plane" && !draft.planeNormal) {
                        onTogglePickPlane();
                      } else {
                        onChangeDraft({ basis: opt.id, showOriginal: false });
                      }
                    }}
                    style={{ justifyContent: "center", fontSize: 10.5, padding: "3px 2px" }}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            {state.gravityCandidate && (
              state.gravityCandidate.available ? (
                <button
                  className={`mini-btn ${draft.basis === "explicit_gravity" ? "active-pill" : ""}`}
                  aria-pressed={draft.basis === "explicit_gravity"}
                  disabled={saving}
                  title={state.gravityCandidate.note}
                  onClick={() => {
                    if (pickingPlane) onTogglePickPlane();
                    onChangeDraft({
                      basis: "explicit_gravity",
                      gravityUp: state.gravityCandidate!.estimatedUp,
                      manualEulerDeg: [0, 0, 0],
                      showOriginal: false,
                      selectedGroundId: null,
                    });
                  }}
                >
                  <Compass size={12} /> 按手机重力摆正
                </button>
              ) : <small style={{ color: "#94a3b8" }}>{state.gravityCandidate.note}</small>
            )}

            {/* 3-point ground plane picking (GA-P1-02) */}
            <div
              style={{
                background: pickingPlane ? "rgba(14,116,144,0.22)" : "rgba(30,41,59,0.5)",
                border: pickingPlane ? "1px solid rgba(56,189,248,0.6)" : "1px solid rgba(148,163,184,0.16)",
                borderRadius: 6,
                padding: "6px 7px",
                display: "flex",
                flexDirection: "column",
                gap: 5,
                fontSize: 10.5,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                <span style={{ color: pickingPlane ? "#7dd3fc" : "#cbd5e1" }}>
                  三点选面（已选 {pickedCount}/3）
                </span>
                <div style={{ display: "flex", gap: 4 }}>
                  <button
                    className={`mini-btn ${pickingPlane ? "active-pill" : ""}`}
                    onClick={onTogglePickPlane}
                    disabled={saving}
                    style={{ fontSize: 10, padding: "1px 6px" }}
                  >
                    {pickingPlane ? "结束选点" : "开始选点"}
                  </button>
                  {draft.planeNormal && (
                    <button
                      className="mini-btn"
                      onClick={onFlipPlaneNormal}
                      disabled={saving}
                      style={{ fontSize: 10, padding: "1px 6px" }}
                      title="翻转平面法线方向"
                    >
                      翻转法线
                    </button>
                  )}
                  {(pickedCount > 0 || draft.planeNormal) && (
                    <button
                      className="mini-btn"
                      onClick={onClearPickedPoints}
                      disabled={saving}
                      style={{ fontSize: 10, padding: "1px 6px" }}
                    >
                      重选
                    </button>
                  )}
                </div>
              </div>
              {pickingPlane && (
                <div style={{ color: "#bae6fd", fontSize: 10 }}>
                  请在 3D 稀疏点云中依次点击 3 个位于同一水平面且不共线的点。
                </div>
              )}
              {pickError && (
                <div style={{ color: "#fca5a5", fontSize: 10 }}>⚠ {pickError}</div>
              )}
            </div>

            {activeCand && (
              <div
                style={{
                  background: "rgba(30,41,59,0.7)",
                  borderRadius: 6,
                  padding: "6px 8px",
                  fontSize: 11,
                  lineHeight: 1.45,
                  color: "#cbd5e1",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
                  <span>置信度</span>
                  <strong style={{ color: CONF_COLOR[activeCand.confidence] }}>
                    {CONF_LABEL[activeCand.confidence]} · 支持率{" "}
                    {(activeCand.supportRatio * 100).toFixed(0)}% ({activeCand.supportedCameras}/
                    {activeCand.totalCameras})
                  </strong>
                </div>
                <div style={{ color: "#94a3b8" }}>{activeCand.note}</div>
                {activeCand.warnings.map((w, i) => (
                  <div key={i} style={{ color: "#fbbf24", marginTop: 3 }}>
                    • {w}
                  </div>
                ))}
              </div>
            )}

            {state.divergenceDeg !== null && (
              <div style={{ fontSize: 10.5, color: state.divergenceDeg > 25 ? "#fbbf24" : "#94a3b8" }}>
                相机朝向与轨迹平面夹角差异：{state.divergenceDeg.toFixed(1)}°
              </div>
            )}

            {state.globalWarnings.map((w, i) => (
              <div key={i} style={{ fontSize: 10.5, color: "#fbbf24", lineHeight: 1.4 }}>
                ⚠ {w}
              </div>
            ))}

            {/* RANSAC candidate ground planes (GA-P2-01) */}
            {state.groundPlaneReport && (
              <div
                style={{
                  background: "rgba(15,23,42,0.55)",
                  border: "1px solid rgba(148,163,184,0.16)",
                  borderRadius: 6,
                  padding: "6px 7px",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                  fontSize: 10.5,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", color: "#94a3b8" }}>
                  <span>候选地面（RANSAC 多平面）</span>
                  <span>{state.groundPlaneReport.candidates.length} 个</span>
                </div>
                {state.groundPlaneReport.warnings.map((w, i) => (
                  <div key={i} style={{ color: "#fbbf24", fontSize: 10, lineHeight: 1.35 }}>
                    • {w}
                  </div>
                ))}
                {state.groundPlaneReport.candidates.slice(0, 4).map((cand) => {
                  const selected = draft.selectedGroundId === cand.id && draft.basis === "manual_plane";
                  return (
                    <button
                      key={cand.id}
                      disabled={saving}
                      onClick={() => onSelectGroundCandidate(cand)}
                      style={{
                        textAlign: "left",
                        background: selected ? "rgba(56,189,248,0.16)" : "rgba(30,41,59,0.55)",
                        border: `1px solid ${selected ? "rgba(56,189,248,0.65)" : "rgba(148,163,184,0.16)"}`,
                        borderRadius: 5,
                        padding: "4px 6px",
                        color: "#e2e8f0",
                        cursor: "pointer",
                        fontSize: 10,
                        display: "flex",
                        flexDirection: "column",
                        gap: 2,
                      }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", gap: 4 }}>
                        <span style={{ color: PLANE_CLASS_COLOR[cand.classification], fontWeight: 600 }}>
                          {PLANE_CLASS_LABEL[cand.classification]}
                        </span>
                        <span style={{ color: "#94a3b8" }}>
                          内点 {(cand.inlierRatio * 100).toFixed(0)}% · 上方相机{" "}
                          {(cand.camerasAboveRatio * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div style={{ color: "#94a3b8", lineHeight: 1.3 }}>{cand.note}</div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Manual fine-tuning XYZ */}
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ color: "#94a3b8", fontSize: 11 }}>手动微调（视口固定轴）</span>
              <div style={{ display: "flex", gap: 4 }}>
                <button
                  className={`mini-btn ${draft.showGizmo ? "active-pill" : ""}`}
                  onClick={() => onChangeDraft({ showGizmo: !draft.showGizmo, showOriginal: false })}
                  style={{ fontSize: 10, padding: "1px 6px" }}
                  title="显示/隐藏三维旋转操纵器"
                >
                  Gizmo
                </button>
                <button
                  className="mini-btn"
                  onClick={onResetManual}
                  disabled={saving}
                  style={{ fontSize: 10, padding: "1px 6px" }}
                  title="归零手动角度"
                >
                  清零
                </button>
              </div>
            </div>

            {([0, 1, 2] as const).map((axis) => (
              <div key={axis} style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontSize: 11, color: axis === 0 ? "#fca5a5" : axis === 1 ? "#86efac" : "#93c5fd" }}>
                    {AXIS_LABELS[axis]}
                  </span>
                  <div style={{ display: "flex", alignItems: "center", gap: 3 }}>
                    <input
                      type="number"
                      min={-180}
                      max={180}
                      step={0.1}
                      value={draft.manualEulerDeg[axis]}
                      disabled={saving}
                      onChange={(e) => handleEulerChange(axis, parseFloat(e.target.value))}
                      style={{
                        width: 60,
                        background: "#0f172a",
                        border: "1px solid #334155",
                        color: "#f8fafc",
                        borderRadius: 4,
                        padding: "1px 4px",
                        fontSize: 11,
                        textAlign: "right",
                      }}
                    />
                    <span style={{ fontSize: 10, color: "#94a3b8" }}>°</span>
                  </div>
                </div>
                <input
                  type="range"
                  min={-180}
                  max={180}
                  step={0.1}
                  value={draft.manualEulerDeg[axis]}
                  disabled={saving}
                  onChange={(e) => handleEulerChange(axis, parseFloat(e.target.value))}
                  style={{ width: "100%", margin: 0 }}
                />
              </div>
            ))}
          </div>

          {/* Compare toggle + scope note */}
          <div style={{ display: "flex", gap: 6, alignItems: "center", justifyContent: "space-between" }}>
            <button
              className={`mini-btn ${draft.showOriginal ? "active-pill" : ""}`}
              onClick={() => onChangeDraft({ showOriginal: !draft.showOriginal })}
              style={{ flex: 1, justifyContent: "center", fontSize: 11 }}
            >
              {draft.showOriginal ? "正在查看原始朝向" : "对照原始朝向"}
            </button>
            <button
              className="mini-btn"
              onClick={onRestoreOriginal}
              disabled={saving}
              title="将预览设为单位变换（应用后对新训练生效）"
              style={{ fontSize: 11 }}
            >
              <RotateCcw size={12} /> 恢复原始
            </button>
          </div>

          <div
            style={{
              fontSize: 10.5,
              color: "#94a3b8",
              background: "rgba(15,23,42,0.7)",
              borderRadius: 6,
              padding: "6px 8px",
              lineHeight: 1.45,
            }}
          >
            应用后仅保存校正修订（格式：{state.sparseFormat?.toUpperCase() || "-"}），不改写原始稀疏文件；
            仅影响后续<strong>新建普通训练</strong>，已有模型与续训仍沿用各自冻结输入。未提交的预览不会进入训练。
          </div>

          {error && (
            <div style={{ fontSize: 11, color: "#fca5a5", lineHeight: 1.4 }}>
              {error}
            </div>
          )}

          {savedBanner && (
            <div style={{ fontSize: 11, color: "#34d399", display: "flex", alignItems: "center", gap: 4 }}>
              <Check size={13} /> {savedBanner}
            </div>
          )}

          <div style={{ display: "flex", gap: 6 }}>
            <button
              className="mini-btn"
              onClick={onCancel}
              disabled={saving || !dirty}
              style={{ flex: 1, justifyContent: "center" }}
              title="放弃未保存预览，回到最近保存修订"
            >
              <Undo2 size={12} /> 取消
            </button>
            <button
              className="mini-btn"
              onClick={onSave}
              disabled={saving || (!dirty && !state.sourceHashMismatch && !state.corruptedError)}
              style={{
                flex: 1.4,
                justifyContent: "center",
                background:
                  !saving && (dirty || state.sourceHashMismatch || state.corruptedError)
                    ? "#0284c7"
                    : undefined,
                borderColor:
                  !saving && (dirty || state.sourceHashMismatch || state.corruptedError)
                    ? "#38bdf8"
                    : undefined,
                color:
                  !saving && (dirty || state.sourceHashMismatch || state.corruptedError)
                    ? "#f8fafc"
                    : undefined,
              }}
            >
              <Check size={13} /> {saving ? "保存中..." : "应用校正"}
            </button>
          </div>
        </>
      )}
    </div>
  );
};

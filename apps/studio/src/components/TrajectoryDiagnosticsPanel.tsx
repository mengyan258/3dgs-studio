import React, { useMemo, useState } from "react";
import { Activity, AlertTriangle, CheckCircle2, Eye, X } from "lucide-react";
import type { GeometryDiagnosticsReport, TrajectorySegmentDiagnostic } from "../types";

interface Props {
  report: GeometryDiagnosticsReport | null;
  loading: boolean;
  error: string | null;
  selectedSegmentId: string | null;
  staticPort?: number | null;
  onSelectSegment: (seg: TrajectorySegmentDiagnostic) => void;
  onClose: () => void;
}

const ORDER_LABEL: Record<string, string> = {
  frame_index: "原始帧序",
  timestamp: "时间戳序",
  filename_reference: "文件名参考",
};

export const TrajectoryDiagnosticsPanel: React.FC<Props> = ({
  report,
  loading,
  error,
  selectedSegmentId,
  staticPort,
  onSelectSegment,
  onClose,
}) => {
  const [onlySuspicious, setOnlySuspicious] = useState(true);

  const visibleSegments = useMemo(() => {
    if (!report) return [];
    const list = onlySuspicious
      ? report.segments.filter((s) => s.isSuspicious || s.isGapped)
      : report.segments;
    return list;
  }, [report, onlySuspicious]);

  const selectedSeg = useMemo(
    () => report?.segments.find((s) => s.segmentId === selectedSegmentId) ?? null,
    [report, selectedSegmentId]
  );

  const imgUrl = (path: string) =>
    staticPort ? `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(path)}` : null;

  return (
    <div
      className="traj-diag-panel"
      onPointerDown={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
      style={{
        position: "absolute",
        top: 46,
        left: 10,
        width: 356,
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
        gap: 9,
        boxShadow: "0 10px 28px rgba(0, 0, 0, 0.45)",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, fontSize: 13 }}>
          <Activity size={14} color="#fbbf24" />
          <span>轨迹与点云诊断</span>
        </div>
        <button className="mini-btn" onClick={onClose} title="收起诊断面板" style={{ padding: "2px 5px" }}>
          <X size={13} />
        </button>
      </div>

      {loading && (
        <div style={{ color: "#94a3b8", padding: "12px 0", textAlign: "center" }}>
          正在分析批次轨迹、重投影残差与离群点...
        </div>
      )}

      {error && (
        <div style={{ color: "#fca5a5", fontSize: 11, lineHeight: 1.4 }}>{error}</div>
      )}

      {!loading && report && (
        <>
          {/* Summary counts (segments vs unique cameras separated) */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr 1fr",
              gap: 6,
              background: "rgba(30,41,59,0.7)",
              borderRadius: 6,
              padding: "7px 8px",
              fontSize: 11,
            }}
          >
            <div>
              <div style={{ color: "#94a3b8", fontSize: 10 }}>可疑段 / 总段</div>
              <strong style={{ color: report.suspiciousSegments > 0 ? "#fbbf24" : "#34d399" }}>
                {report.suspiciousSegments} / {report.totalSegments}
              </strong>
            </div>
            <div>
              <div style={{ color: "#94a3b8", fontSize: 10 }}>涉及去重相机</div>
              <strong style={{ color: report.suspiciousInvolvedCameras > 0 ? "#fca5a5" : "#e2e8f0" }}>
                {report.suspiciousInvolvedCameras} / {report.totalCameras}
              </strong>
            </div>
            <div>
              <div style={{ color: "#94a3b8", fontSize: 10 }}>旧版 6× 规则</div>
              <strong style={{ color: "#cbd5e1" }}>{report.legacySpikeSegments} 段</strong>
            </div>
          </div>

          {/* Batch breakdown */}
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            {report.batches.map((b) => (
              <div
                key={b.batchId}
                style={{
                  fontSize: 10.5,
                  color: "#cbd5e1",
                  background: "rgba(15,23,42,0.65)",
                  border: "1px solid rgba(148,163,184,0.16)",
                  borderRadius: 6,
                  padding: "4px 7px",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span style={{ fontWeight: 600 }}>{b.batchId}</span>
                  <span style={{ color: "#94a3b8" }}>
                    {ORDER_LABEL[b.orderingMode] || b.orderingMode} · {b.cameraCount} 帧 / {b.segmentCount} 段
                  </span>
                </div>
                {b.notes.map((n, i) => (
                  <div key={i} style={{ color: "#fbbf24", marginTop: 2 }}>
                    • {n}
                  </div>
                ))}
              </div>
            ))}
          </div>

          {report.warnings.map((w, i) => (
            <div key={i} style={{ fontSize: 10.5, color: "#fbbf24", display: "flex", gap: 4 }}>
              <AlertTriangle size={12} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>{w}</span>
            </div>
          ))}

          {/* Point cloud outlier info (read-only, never auto-deleted) */}
          <div
            style={{
              fontSize: 10.5,
              color: report.pointOutliers.outlierCount > 0 ? "#fde68a" : "#94a3b8",
              background: "rgba(15,23,42,0.65)",
              borderRadius: 6,
              padding: "5px 8px",
              lineHeight: 1.45,
            }}
          >
            <strong>点云离群提示：</strong>
            {report.pointOutliers.note}
          </div>

          <div style={{ fontSize: 10.5, color: "#94a3b8" }}>
            重投影残差：{report.reprojNote}。诊断告警不会自动删帧或重建。
          </div>

          {/* Filter toggle */}
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: 11, color: "#94a3b8" }}>
              轨迹明细（{visibleSegments.length} 段）
            </span>
            <button
              className={`mini-btn ${onlySuspicious ? "active-pill" : ""}`}
              onClick={() => setOnlySuspicious((v) => !v)}
              style={{ fontSize: 10, padding: "1px 7px" }}
            >
              {onlySuspicious ? "仅可疑/间隔段" : "显示全部段"}
            </button>
          </div>

          {/* Selected segment side-by-side original images */}
          {selectedSeg && (
            <div
              style={{
                background: "rgba(30,41,59,0.85)",
                border: "1px solid rgba(251,191,36,0.45)",
                borderRadius: 6,
                padding: 7,
                display: "flex",
                flexDirection: "column",
                gap: 5,
              }}
            >
              <div style={{ fontSize: 11, fontWeight: 600, color: "#fde68a" }}>
                已定位：{selectedSeg.fromOriginalName} → {selectedSeg.toOriginalName}
              </div>
              {staticPort && (
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                  <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                    <img
                      src={imgUrl(selectedSeg.fromImagePath) || undefined}
                      alt={selectedSeg.fromOriginalName}
                      style={{ width: "100%", height: 74, objectFit: "cover", borderRadius: 4, background: "#020617" }}
                    />
                    <span style={{ fontSize: 9.5, color: "#94a3b8" }}>
                      起点 · 观测 {selectedSeg.fromValidObservations} · 残差{" "}
                      {selectedSeg.fromMedianReprojPx !== null
                        ? `${selectedSeg.fromMedianReprojPx.toFixed(2)}px`
                        : "不可用"}
                    </span>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                    <img
                      src={imgUrl(selectedSeg.toImagePath) || undefined}
                      alt={selectedSeg.toOriginalName}
                      style={{ width: "100%", height: 74, objectFit: "cover", borderRadius: 4, background: "#020617" }}
                    />
                    <span style={{ fontSize: 9.5, color: "#94a3b8" }}>
                      终点 · 观测 {selectedSeg.toValidObservations} · 残差{" "}
                      {selectedSeg.toMedianReprojPx !== null
                        ? `${selectedSeg.toMedianReprojPx.toFixed(2)}px`
                        : "不可用"}
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Segment list */}
          <div style={{ display: "flex", flexDirection: "column", gap: 5, maxHeight: 240, overflowY: "auto" }}>
            {visibleSegments.length === 0 ? (
              <div style={{ fontSize: 11, color: "#34d399", display: "flex", alignItems: "center", gap: 5, padding: "8px 2px" }}>
                <CheckCircle2 size={13} /> 当前筛选下无异常或间隔段
              </div>
            ) : (
              visibleSegments.map((seg) => {
                const selected = seg.segmentId === selectedSegmentId;
                const badgeColor =
                  seg.severity === "multi"
                    ? "#f87171"
                    : seg.isSuspicious
                    ? "#fbbf24"
                    : "#60a5fa";
                return (
                  <button
                    key={seg.segmentId}
                    onClick={() => onSelectSegment(seg)}
                    style={{
                      textAlign: "left",
                      background: selected ? "rgba(251,191,36,0.16)" : "rgba(15,23,42,0.7)",
                      border: `1px solid ${
                        selected
                          ? "rgba(251,191,36,0.7)"
                          : seg.isSuspicious
                          ? "rgba(248,113,113,0.35)"
                          : "rgba(148,163,184,0.18)"
                      }`,
                      borderRadius: 6,
                      padding: "6px 7px",
                      color: "#e2e8f0",
                      cursor: "pointer",
                      fontSize: 10.5,
                      display: "flex",
                      flexDirection: "column",
                      gap: 2,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                      <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", fontWeight: 600 }}>
                        {seg.fromOriginalName} → {seg.toOriginalName}
                      </span>
                      <span style={{ color: badgeColor, fontSize: 9.5, flexShrink: 0, display: "flex", alignItems: "center", gap: 2 }}>
                        <Eye size={10} />
                        {seg.severity === "multi" ? "多项" : seg.isSuspicious ? "可疑" : "间隔"}
                      </span>
                    </div>
                    <div style={{ color: "#94a3b8", fontSize: 10 }}>
                      距离 {seg.distance.toFixed(3)}
                      {seg.stepRatioToMedian !== null ? ` · ${seg.stepRatioToMedian.toFixed(1)}×中位` : ""}
                      {seg.rotationAngleDeg !== null ? ` · 旋转 ${seg.rotationAngleDeg.toFixed(1)}°` : ""}
                    </div>
                    {seg.reasons.length > 0 && (
                      <div style={{ color: "#fde68a", fontSize: 10 }}>
                        {seg.reasons.join("；")}
                      </div>
                    )}
                  </button>
                );
              })
            )}
          </div>
        </>
      )}
    </div>
  );
};

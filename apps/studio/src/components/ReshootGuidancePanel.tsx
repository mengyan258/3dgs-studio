import { useState } from "react";
import { invoke } from "@tauri-apps/api/core";

interface ReshootReferenceFrame {
  batchId: string;
  originalFileName: string;
  datasetFileName: string;
  previewPath: string;
  role: string;
}

interface ReshootSuggestion {
  suggestionId: string;
  category: "disconnected_region" | "weak_link" | "local_gap";
  priority: number;
  title: string;
  reason: string;
  reshootDirection: string;
  verifyCondition: string;
  referenceFrames: ReshootReferenceFrame[];
}

interface ReshootGuidanceReport {
  runId: string;
  engine: string;
  covisibility: {
    registeredImages: number;
    componentCount: number;
    largestComponentSize: number;
    largestComponentRatio: number;
    weakEdgesCount: number;
    crossBatchEdgesCount: number;
  };
  disconnectedCount: number;
  weakLinkCount: number;
  localGapCount: number;
  suggestions: ReshootSuggestion[];
  warnings: string[];
  note: string;
}

interface RunMetricSnapshot {
  runId: string;
  engine: string;
  totalInputImages: number;
  registeredImages: number;
  registrationRate: number;
  pointCount: number;
  meanReprojError?: number | null;
  componentCount: number;
  largestComponentRatio: number;
  elapsedSecs?: number | null;
}

interface GeometryRunComparison {
  baseline: RunMetricSnapshot;
  candidate: RunMetricSnapshot;
  deltaRegistered: number;
  deltaRegistrationRate: number;
  deltaPoints: number;
  deltaMeanReprojError?: number | null;
  deltaComponents: number;
  verdict: string;
  summary: string;
  disclaimer: string;
}

interface ReshootGuidancePanelProps {
  projectDir: string;
  completedRunIds: string[];
  activeRunId: string | null;
}

const CATEGORY_LABEL: Record<ReshootSuggestion["category"], string> = {
  disconnected_region: "断开区域",
  weak_link: "薄弱连接",
  local_gap: "局部缺口",
};

export function ReshootGuidancePanel({
  projectDir,
  completedRunIds,
  activeRunId,
}: ReshootGuidancePanelProps) {
  const [open, setOpen] = useState(false);
  const [report, setReport] = useState<ReshootGuidanceReport | null>(null);
  const [comparison, setComparison] = useState<GeometryRunComparison | null>(null);
  const [baseId, setBaseId] = useState<string>("");
  const [candId, setCandId] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const loadPlan = async () => {
    const target = activeRunId ?? completedRunIds[0];
    if (!target) return;
    setLoading(true);
    setError(null);
    try {
      const res = await invoke<ReshootGuidanceReport>("get_geometry_reshoot_plan", {
        projectDir,
        runId: target,
      });
      setReport(res);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  };

  const runCompare = async () => {
    if (!baseId || !candId || baseId === candId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await invoke<GeometryRunComparison>("compare_geometry_runs_cmd", {
        projectDir,
        baselineRunId: baseId,
        candidateRunId: candId,
      });
      setComparison(res);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  };

  if (completedRunIds.length === 0) return null;

  return (
    <div style={{ marginTop: 10 }}>
      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
        <button
          className="btn-secondary"
          type="button"
          onClick={() => {
            const next = !open;
            setOpen(next);
            if (next && !report) void loadPlan();
          }}
        >
          {open ? "收起补拍建议与版本对比" : "补拍建议与版本对比"}
        </button>
        {open && (
          <button
            className="btn-secondary"
            type="button"
            disabled={loading}
            onClick={() => void loadPlan()}
          >
            {loading ? "分析中…" : "重新分析当前版本"}
          </button>
        )}
      </div>

      {open && (
        <div
          style={{
            marginTop: 8,
            padding: 12,
            borderRadius: 8,
            border: "1px solid var(--border-color, rgba(148,163,184,0.28))",
            fontSize: 12,
          }}
        >
          {error && <div style={{ color: "#f87171", marginBottom: 8 }}>{error}</div>}

          {report && (
            <div>
              <div style={{ fontWeight: 600, marginBottom: 4 }}>
                {report.runId} · 强共视连通分量 {report.covisibility.componentCount}（主分量{" "}
                {Math.round(report.covisibility.largestComponentRatio * 100)}%）· 跨批次边{" "}
                {report.covisibility.crossBatchEdgesCount} · 断开 {report.disconnectedCount} / 弱连接{" "}
                {report.weakLinkCount} / 局部缺口 {report.localGapCount}
              </div>
              <div className="muted" style={{ marginBottom: 8 }}>
                {report.note}
              </div>
              {report.warnings.map((w, i) => (
                <div key={i} className="muted" style={{ marginBottom: 4 }}>
                  • {w}
                </div>
              ))}
              {report.suggestions.length > 0 && (
                <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
                  {report.suggestions.map((s) => (
                    <li key={s.suggestionId} style={{ marginBottom: 6 }}>
                      <strong>
                        [{CATEGORY_LABEL[s.category]}] {s.title}
                      </strong>
                      <div className="muted">原因：{s.reason}</div>
                      <div>建议：{s.reshootDirection}</div>
                      {s.referenceFrames.length > 0 && (
                        <div className="muted">
                          参照帧：{s.referenceFrames.map((f) => `${f.batchId}/${f.originalFileName}`).join("、")}
                        </div>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {completedRunIds.length >= 2 && (
            <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid rgba(148,163,184,0.2)" }}>
              <div style={{ fontWeight: 600, marginBottom: 6 }}>几何版本对照（CAP-P3-12）</div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                <select value={baseId} onChange={(e) => setBaseId(e.target.value)}>
                  <option value="">选择基线版本…</option>
                  {completedRunIds.map((id) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
                </select>
                <span>vs</span>
                <select value={candId} onChange={(e) => setCandId(e.target.value)}>
                  <option value="">选择候选版本…</option>
                  {completedRunIds.map((id) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
                </select>
                <button
                  className="btn-secondary"
                  type="button"
                  disabled={!baseId || !candId || baseId === candId || loading}
                  onClick={() => void runCompare()}
                >
                  对比
                </button>
              </div>
              {comparison && (
                <div style={{ marginTop: 8 }}>
                  <div>
                    <strong>结论：{comparison.verdict}</strong> — {comparison.summary}
                  </div>
                  <div className="muted" style={{ marginTop: 4 }}>
                    {comparison.disclaimer}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

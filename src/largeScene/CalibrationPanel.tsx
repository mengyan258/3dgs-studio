import { AlertTriangle, CheckCircle2, Cpu, GitCompare } from "lucide-react";
import { LargeSceneTrialReport } from "../types";

function formatBytesStr(bytesStr: string | null | undefined): string {
  if (!bytesStr) return "未知 (N/A)";
  const val = Number(bytesStr);
  if (!Number.isFinite(val)) return `${bytesStr} B`;
  if (val >= 1024 * 1024 * 1024) return `${(val / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
  if (val >= 1024 * 1024) return `${(val / (1024 * 1024)).toFixed(1)} MiB`;
  if (val >= 1024) return `${(val / 1024).toFixed(1)} KiB`;
  return `${val} B`;
}

export function CalibrationPanel({ trialReport }: { trialReport: LargeSceneTrialReport | null }) {
  return (
    /* Tab 3: LS-P0-08 Trials, VRAM Calibration, Budget Table & Pending Confirmation Plan */
  <div className="ls-cal-container">
    {!trialReport ? (
      <div className="ls-empty-state">
        <Cpu size={28} className="ls-empty-icon" />
        <h3>尚未运行两块独立试训与显存校准</h3>
        <p>
          确认当前分析有效后，在左侧点击「运行两块独立试训与显存校准」。
          <br />
          试训将按互斥槽位依次执行普通基线（可选）、全局粗模和两块独立试训，采集 F3 全阶段峰值与耗时。
        </p>
      </div>
    ) : (
      <>
        {/* Hardware & Budget Source */}
        <div className="ls-cal-card">
          <div className="ls-section-title">
            <CheckCircle2 size={14} className="ok-icon" /> 设备与显存预算来源
          </div>
          <div className="ls-hw-grid">
            <div>
              适配器: <strong>{trialReport.hardware.adapterName || "未知"}</strong> (
              {trialReport.hardware.adapterBackend || "-"})
            </div>
            <div>
              驱动: <strong>{trialReport.hardware.driverInfo || "未报告"}</strong>
            </div>
            <div>
              预算来源: <strong>{trialReport.hardware.budgetSource}</strong>
            </div>
            <div>
              总显存:{" "}
              <strong>{formatBytesStr(trialReport.hardware.totalVramBytes)}</strong> · 预留余量:{" "}
              <strong>{formatBytesStr(trialReport.hardware.reservedMarginBytes)}</strong> · 可用预算:{" "}
              <strong>{formatBytesStr(trialReport.hardware.usableVramBudgetBytes)}</strong>
            </div>
          </div>
          <div className="ls-report-path">
            可重放试训报告: <code>{trialReport.reportPath}</code> · 校准指纹:{" "}
            <code>{trialReport.calibrationFingerprint.slice(0, 12)}</code>
          </div>
        </div>

        {/* Sampling Gaps */}
        {trialReport.samplingGaps.length > 0 && (
          <div className="ls-gap-box">
            <div className="ls-warn-title">
              <AlertTriangle size={14} /> 采样缺口与置信度说明（禁止隐瞒未覆盖区间）
            </div>
            <ul>
              {trialReport.samplingGaps.map((g, i) => (
                <li key={i}>{g}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Budget Table */}
        <div className="ls-cal-card">
          <div className="ls-section-title">分块显存与磁盘预算表</div>
          <table className="ls-table">
            <thead>
              <tr>
                <th>块</th>
                <th>目标上限 (点/分辨率/SH)</th>
                <th>已测上界 (覆盖率)</th>
                <th>实测 CubeCL 峰值</th>
                <th>估算显存峰值</th>
                <th>预计磁盘</th>
                <th>预算判定 / 置信度</th>
                <th>说明</th>
              </tr>
            </thead>
            <tbody>
              {trialReport.budgetTable.map((row) => (
                <tr key={row.blockId}>
                  <td>块 {row.blockId}</td>
                  <td>
                    {row.targetMaxSplats.toLocaleString()} / {row.targetMaxResolution} / SH
                    {row.targetShDegree}
                  </td>
                  <td>
                    {row.testedUpperSplats.toLocaleString()} (
                    {(row.coverageRatioOfTarget * 100).toFixed(1)}%)
                  </td>
                  <td>{formatBytesStr(row.measuredCubeclPeakBytes)}</td>
                  <td>{formatBytesStr(row.estimatedPeakVramBytes)}</td>
                  <td>{formatBytesStr(row.estimatedDiskBytes)}</td>
                  <td>
                    <span
                      className={
                        row.fitsBudget === false
                          ? "ls-tag-warn"
                          : row.confidence === "calibrated-high"
                            ? "tag-ok"
                            : "tag-dim"
                      }
                    >
                      {row.fitsBudget === null
                        ? "待定"
                        : row.fitsBudget
                          ? "可容纳"
                          : "超预算风险"}{" "}
                      · {row.confidence}
                    </span>
                  </td>
                  <td>{row.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* F3 Per-Run Stage Telemetry */}
        <div className="ls-cal-card">
          <div className="ls-section-title">F3 逐运行全阶段耗时与峰值明细</div>
          <table className="ls-table">
            <thead>
              <tr>
                <th>运行</th>
                <th>视角 (训/内验/独验)</th>
                <th>冷启动</th>
                <th>普通步 P50/P95</th>
                <th>增密 (轮/耗时)</th>
                <th>评估 (PSNR/SSIM)</th>
                <th>GPU读回 / 写盘</th>
                <th>清理</th>
                <th>最长停顿</th>
                <th>点数峰值</th>
                <th>CubeCL 预留峰值</th>
                <th>主存 RSS 峰值</th>
              </tr>
            </thead>
            <tbody>
              {trialReport.runs.map((r) => (
                <tr key={r.sessionId}>
                  <td>{r.runLabel}</td>
                  <td>
                    {r.trainViews} / {r.loaderEvalViews} / {r.standaloneEvalViews}
                  </td>
                  <td>{r.coldStartMs} ms</td>
                  <td>
                    {r.normalStepP50Ms !== null ? r.normalStepP50Ms.toFixed(1) : "-"} /{" "}
                    {r.normalStepP95Ms !== null ? r.normalStepP95Ms.toFixed(1) : "-"} ms
                  </td>
                  <td>
                    {r.refineRounds} 轮 / {r.refineTotalMs} ms
                  </td>
                  <td>
                    {r.evalPsnr !== null
                      ? `${r.evalPsnr.toFixed(2)} dB / ${(r.evalSsim ?? 0).toFixed(3)} (${r.evalMs} ms)`
                      : `${r.evalMs} ms`}
                  </td>
                  <td>
                    {r.gpuReadbackMs} / {r.cpuEncodeWriteMs} ms
                  </td>
                  <td>{r.cleanupMs} ms</td>
                  <td>
                    {r.longestStallStage || "-"} (
                    {r.longestStallMs !== null ? `${r.longestStallMs.toFixed(0)} ms` : "-"})
                  </td>
                  <td>{r.peakSplatCount.toLocaleString()}</td>
                  <td>{formatBytesStr(r.cubeclPeakReservedBytes)}</td>
                  <td>{formatBytesStr(r.hostRssPeakBytes)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Candidate -> Calibrated Plan Diff */}
        <div className="ls-cal-card">
          <div className="ls-section-title">
            <GitCompare size={14} /> 待确认计划与候选计划差异
          </div>
          <div className="ls-diff-hashes">
            <span>
              候选哈希: <code>{trialReport.planDiff.candidatePlanHash.slice(0, 12)}</code>
            </span>
            <span>→</span>
            <span>
              待确认哈希: <code>{trialReport.planDiff.calibratedPlanHash.slice(0, 12)}</code>
            </span>
            <span>
              遮罩升级: {trialReport.planDiff.maskSourceBefore} →{" "}
              {trialReport.planDiff.maskSourceAfter}
            </span>
          </div>
          <table className="ls-table">
            <thead>
              <tr>
                <th>块</th>
                <th>候选视角数</th>
                <th>粗模精筛后保留数</th>
                <th>校准前估算显存</th>
                <th>校准后估算显存</th>
                <th>置信度</th>
              </tr>
            </thead>
            <tbody>
              {trialReport.planDiff.blockDiffs.map((d) => (
                <tr key={d.blockId}>
                  <td>块 {d.blockId}</td>
                  <td>{d.candidateTrainViews}</td>
                  <td>{d.calibratedRetainedViews}</td>
                  <td>{formatBytesStr(d.candidateEstimatedVramBytes)}</td>
                  <td>{formatBytesStr(d.calibratedEstimatedVramBytes)}</td>
                  <td>{d.calibratedConfidence}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="ls-p0-exit-note">
            P0 阶段边界说明：待确认计划与试训校准报告已就绪且正式版本表保持 0 新增；后续在 P1 队列确认启动时分配正式版本。
          </div>
        </div>
      </>
    )}
  </div>
  );
}

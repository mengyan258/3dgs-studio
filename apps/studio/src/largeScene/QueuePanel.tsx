import { AlertTriangle, ListChecks, Pause, Play, RotateCcw, Square } from "lucide-react";
import { LsParentRunSummary, LsQueueSnapshot, LsResumeBlockOverride } from "../types";

interface Props {
  queueSnapshot: LsQueueSnapshot | null;
  parentRuns: LsParentRunSummary[];
  queueBusy: boolean;
  onSelectParentRun: (runId: string) => void;
  onPauseQueue: () => void;
  onResumePausedQueue: () => void;
  onStopAndSaveQueue: () => void;
  onResumeUnfinishedQueue: (overrides?: LsResumeBlockOverride[]) => void;
}

export function QueuePanel({
  queueSnapshot, parentRuns, queueBusy, onSelectParentRun, onPauseQueue,
  onResumePausedQueue, onStopAndSaveQueue, onResumeUnfinishedQueue,
}: Props) {
  return (
    <div className="ls-cal-container">
    <div className="ls-cal-card">
      <div className="ls-queue-header-bar">
        <div className="ls-section-title">
          <ListChecks size={15} /> 大场景正式分块训练队列与恢复
          {parentRuns.length > 0 && (
            <select
              className="ls-run-select"
              value={queueSnapshot?.runId || ""}
              onChange={(e) => e.target.value && onSelectParentRun(e.target.value)}
            >
              {parentRuns.map((r) => (
                <option key={r.runId} value={r.runId}>
                  {r.versionName} ({r.runId}) · {r.status} · {r.completedBlocks}/{r.totalBlocks}块
                </option>
              ))}
            </select>
          )}
        </div>

        {queueSnapshot && (
          <div className="ls-queue-actions">
            {queueSnapshot.status === "running" && (
              <button
                className="ls-mini-btn"
                disabled={queueBusy}
                onClick={onPauseQueue}
              >
                <Pause size={12} /> 暂停
              </button>
            )}
            {queueSnapshot.status === "paused" && (
              <button
                className="ls-mini-btn"
                disabled={queueBusy}
                onClick={onResumePausedQueue}
              >
                <Play size={12} /> 继续当前块
              </button>
            )}
            {(queueSnapshot.status === "running" ||
              queueSnapshot.status === "paused" ||
              queueSnapshot.status === "preparing") && (
              <button
                className="ls-mini-btn danger"
                disabled={queueBusy}
                onClick={onStopAndSaveQueue}
              >
                <Square size={12} /> 保存并停止
              </button>
            )}
            {(queueSnapshot.status === "stopped" ||
              queueSnapshot.status === "interrupted" ||
              queueSnapshot.status === "incomplete" ||
              queueSnapshot.status === "failed") && (
              <button
                className="ls-mini-btn"
                disabled={queueBusy}
                onClick={() => onResumeUnfinishedQueue([])}
              >
                <RotateCcw size={12} /> 继续未完成队列
              </button>
            )}
          </div>
        )}
      </div>

      {!queueSnapshot ? (
        <div className="ls-list-empty">
          当前项目尚无大场景正式训练队列记录。完成上方分块分析或校准后，在左侧点击「确认计划并启动正式分块训练」。
        </div>
      ) : (
        <>
          <div className="ls-hw-grid">
            <div>
              版本 / 运行: <strong>{queueSnapshot.versionName}</strong> ({queueSnapshot.runId})
            </div>
            <div>
              队列状态: <strong>{queueSnapshot.status}</strong> · 序号:{" "}
              <code>#{queueSnapshot.eventSeq}</code>
            </div>
            <div>
              当前分块:{" "}
              <strong>
                {queueSnapshot.currentBlockId
                  ? `块 ${queueSnapshot.currentBlockId} (attempt #${queueSnapshot.currentAttempt})`
                  : "-"}
              </strong>
            </div>
            <div>
              进度:{" "}
              <strong>
                {queueSnapshot.completedBlocks}/{queueSnapshot.totalBlocks} 块 ·{" "}
                {queueSnapshot.overallPercent.toFixed(1)}%
              </strong>
            </div>
          </div>
          <div className="ls-queue-progress-track">
            <div
              className="ls-queue-progress-fill"
              style={{ width: `${Math.min(100, Math.max(0, queueSnapshot.overallPercent))}%` }}
            />
          </div>
          <div className="ls-report-path">
            冻结输入摘要: <code>{queueSnapshot.inputHash.slice(0, 12)}</code> · 计划摘要:{" "}
            <code>{queueSnapshot.planHash.slice(0, 12)}</code> · 单块目标步数:{" "}
            {queueSnapshot.targetIterations.toLocaleString()}
          </div>
          {queueSnapshot.errorMessage && (
            <div className="ls-gap-box">
              <AlertTriangle size={13} /> {queueSnapshot.errorMessage}
            </div>
          )}
        </>
      )}
    </div>

    {queueSnapshot && (
      <div className="ls-queue-blocks-grid">
        {queueSnapshot.blocks.map((b) => {
          const pct =
            b.status === "completed"
              ? 100
              : Math.min(100, (b.completedIter / Math.max(1, b.targetIterations)) * 100);
          return (
            <div key={b.blockId} className={`ls-block-queue-card ${b.status}`}>
              <div className="ls-block-queue-head">
                <strong>
                  块 {b.blockId} (顺位 #{b.orderIndex + 1} · attempt #{b.latestAttempt})
                </strong>
                <span
                  className={
                    b.status === "completed"
                      ? "tag-ok"
                      : b.status === "failed" || b.status === "interrupted"
                        ? "ls-tag-warn"
                        : "tag-dim"
                  }
                >
                  {b.status}
                </span>
              </div>

              <div className="ls-queue-progress-track">
                <div className="ls-queue-progress-fill" style={{ width: `${pct}%` }} />
              </div>

              <div className="ls-block-queue-meta">
                <div>
                  进度: {b.completedIter.toLocaleString()} /{" "}
                  {b.targetIterations.toLocaleString()} 步 · 可恢复点: 第{" "}
                  {b.recoverableIter.toLocaleString()} 步
                  {b.recoverableSplatCount
                    ? ` (${Number(b.recoverableSplatCount).toLocaleString()} 点)`
                    : ""}
                </div>
                <div>
                  参数上限: {b.effectiveMaxSplats.toLocaleString()} 点 /{" "}
                  {b.effectiveMaxResolution} px / SH{b.effectiveShDegree}
                </div>
                {b.discardedStepsIfResume > 0 && b.status !== "completed" && (
                  <div className="ls-side-flag">
                    <AlertTriangle size={12} /> 从已保存检查点恢复将丢弃{" "}
                    {b.discardedStepsIfResume.toLocaleString()} 步未落盘进度
                  </div>
                )}
                {b.finalPlyPath && (
                  <div className="ls-report-path">
                    产出: <code>{b.finalPlyPath}</code> · SHA-256:{" "}
                    <code>{b.finalPlySha256?.slice(0, 12) || "-"}</code>
                    {b.finalSplatCount
                      ? ` · ${Number(b.finalSplatCount).toLocaleString()} 点`
                      : ""}
                  </div>
                )}
                {b.quarantinedFiles.length > 0 && (
                  <div className="ls-side-reason">
                    已隔离游离/未登记文件: {b.quarantinedFiles.length} 个
                  </div>
                )}
              </div>

              {(b.errorMessage || b.degradationOptions.length > 0) && (
                <div className="ls-degrade-box">
                  {b.errorMessage && (
                    <div>
                      <strong>失败阶段 [{b.errorStage || "train"}]:</strong>{" "}
                      {b.errorMessage}
                    </div>
                  )}
                  {b.degradationOptions.length > 0 && (
                    <div className="ls-degrade-actions">
                      {b.degradationOptions.map((opt) => (
                        <button
                          key={`${b.blockId}_${opt.actionKind}`}
                          className="ls-degrade-btn"
                          disabled={
                            queueBusy ||
                            queueSnapshot.status === "running" ||
                            queueSnapshot.status === "paused"
                          }
                          onClick={() =>
                            onResumeUnfinishedQueue([
                              {
                                blockId: b.blockId,
                                actionKind: opt.actionKind,
                                maxSplats: opt.suggestedMaxSplats,
                                maxResolution: opt.suggestedMaxResolution,
                                previewEnabled: opt.previewEnabled,
                              },
                            ])
                          }
                        >
                          <strong>{opt.label}</strong>
                          <small>{opt.description}</small>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    )}
  </div>
  );
}

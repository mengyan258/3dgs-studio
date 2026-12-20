import { AlertTriangle, Cpu, Play, RefreshCw } from "lucide-react";
import { ProjectDetail } from "../types";
import type { useLargeSceneTraining } from "./useLargeSceneTraining";
import { AnalysisProgressStatus } from "./AnalysisProgressStatus";
import "./viewports.css";

interface Props {
  project: ProjectDetail;
  settings: ReturnType<typeof useLargeSceneTraining>;
  trainGeoRunId: string;
  trainUseMasks: boolean;
  trainMaskSetId: string;
  setTrainGeoRunId: (value: string) => void;
  setTrainUseMasks: (value: boolean) => void;
  setTrainMaskSetId: (value: string) => void;
  trainingBusy: boolean;
  engineUnavailable: boolean;
}

export function TrainingSettings({
  project, settings, trainGeoRunId, trainUseMasks, trainMaskSetId,
  setTrainGeoRunId, setTrainUseMasks, setTrainMaskSetId, trainingBusy, engineUnavailable,
}: Props) {
  const {
    confirmedLsTrial, handleLsAnalyze, handleLsRestoreTrial, handleLsResumeUnfinishedQueue, handleLsRunTrials,
    handleLsStartQueue, isLsAnalysisStale, lsAnalysis, lsAnalysisProgress, lsAnalyzing,
    lsBaselineIters, lsBlockRefineEvery, lsBlockTrialIters, lsCoarseIters,
    lsError, lsEvalSplitEvery, lsForcedAxis, lsForcedCoord,
    lsMaxResolution, lsMaxSplats, lsOverlapRatio, lsQueueBusy,
    lsQueueIterations, lsQueueSnapshot, lsRunBaseline, lsRunningTrial,
    lsShDegree, lsTargetBlocks, lsUseForcedSplit, lsUserVramMb,
    setLsBaselineIters, setLsBlockRefineEvery, setLsBlockTrialIters, setLsCoarseIters,
    setLsEvalSplitEvery, setLsForcedAxis, setLsForcedCoord, setLsMaxResolution,
    setLsMaxSplats, setLsOverlapRatio, setLsQueueIterations, setLsRunBaseline,
    setLsShDegree, setLsTargetBlocks, setLsUseForcedSplit, setLsUserVramMb,
  } = settings;
  return (
    <>
      <p className="hub-desc">
        只读分析相机观测、分块边界与双侧监督遮罩；试训校准仅使用隔离目录，不会分配正式模型版本。
      </p>

      <div className="field">
        <label>几何输入版本 (COLMAP / VGGT)</label>
        <select
          value={trainGeoRunId}
          disabled={lsAnalyzing || lsRunningTrial}
          onChange={(e) => setTrainGeoRunId(e.target.value)}
        >
          <option value="">-- 使用当前激活几何 ({project.activeGeometryRunId || "无"}) --</option>
          {project.reconRuns
            .filter((r) => r.status === "completed")
            .map((r) => (
              <option key={r.id} value={r.id}>
                {r.id} ({r.engine.toUpperCase()} · {r.registeredImages} 帧 · {r.pointCount.toLocaleString()} 点)
              </option>
            ))}
        </select>
      </div>

      <label className="checkbox-row">
        <input
          type="checkbox"
          checked={trainUseMasks}
          disabled={lsAnalyzing || lsRunningTrial}
          onChange={(e) => setTrainUseMasks(e.target.checked)}
        />
        启用用户 Mask（叠加到分块监督权重）
      </label>

      {trainUseMasks && (
        <div className="field">
          <label>Mask 集合版本</label>
          <select
            value={trainMaskSetId}
            disabled={lsAnalyzing || lsRunningTrial}
            onChange={(e) => setTrainMaskSetId(e.target.value)}
          >
            <option value="">-- 选择 Mask 集合 --</option>
            {project.maskSets.map((ms) => (
              <option key={ms.id} value={ms.id}>
                {ms.name} ({ms.coveredCount}/{ms.totalCount} 帧
                {ms.invertPolarity ? ", 反相" : ""})
              </option>
            ))}
          </select>
        </div>
      )}

      <div className="two-col">
        <div className="field">
          <label>目标分块数</label>
          <input
            type="number"
            min={2}
            max={16}
            value={lsTargetBlocks}
            disabled={lsAnalyzing || lsRunningTrial}
            onChange={(e) => setLsTargetBlocks(Math.max(2, Number(e.target.value)))}
          />
        </div>
        <div className="field">
          <label>重叠带比例 (0.05~0.20)</label>
          <input
            type="number"
            min={0.05}
            max={0.2}
            step={0.01}
            value={lsOverlapRatio}
            disabled={lsAnalyzing || lsRunningTrial}
            onChange={(e) =>
              setLsOverlapRatio(Math.max(0.05, Math.min(0.2, Number(e.target.value))))
            }
          />
        </div>
      </div>

      <div className="two-col">
        <div className="field">
          <label>每块点数上限</label>
          <input
            type="number"
            min={10000}
            step={50000}
            value={lsMaxSplats}
            disabled={lsAnalyzing || lsRunningTrial}
            onChange={(e) => setLsMaxSplats(Math.max(10000, Number(e.target.value)))}
          />
        </div>
        <div className="field">
          <label>长边分辨率</label>
          <input
            type="number"
            min={128}
            value={lsMaxResolution}
            disabled={lsAnalyzing || lsRunningTrial}
            onChange={(e) => setLsMaxResolution(Math.max(128, Number(e.target.value)))}
          />
        </div>
      </div>

      <div className="two-col">
        <div className="field">
          <label>SH 阶数</label>
          <input
            type="number"
            min={0}
            max={3}
            value={lsShDegree}
            disabled={lsAnalyzing || lsRunningTrial}
            onChange={(e) => setLsShDegree(Math.max(0, Math.min(3, Number(e.target.value))))}
          />
        </div>
        <div className="field">
          <label>全局验证抽帧间隔</label>
          <input
            type="number"
            min={0}
            value={lsEvalSplitEvery}
            disabled={lsAnalyzing || lsRunningTrial}
            onChange={(e) => setLsEvalSplitEvery(Math.max(0, Number(e.target.value)))}
          />
        </div>
      </div>

      <label className="checkbox-row">
        <input
          type="checkbox"
          checked={lsUseForcedSplit}
          disabled={lsAnalyzing || lsRunningTrial}
          onChange={(e) => setLsUseForcedSplit(e.target.checked)}
        />
        手动指定首次切面（取消则按负载自动二分）
      </label>
      {lsUseForcedSplit && (
        <div className="two-col">
          <div className="field">
            <label>切分轴 (0=X,1=Y,2=Z)</label>
            <input
              type="number"
              min={0}
              max={2}
              value={lsForcedAxis}
              onChange={(e) => setLsForcedAxis(Math.max(0, Math.min(2, Number(e.target.value))))}
            />
          </div>
          <div className="field">
            <label>切面坐标</label>
            <input
              type="number"
              step={0.1}
              value={lsForcedCoord}
              onChange={(e) => setLsForcedCoord(Number(e.target.value))}
            />
          </div>
        </div>
      )}

      {lsError && (
        <div className="warning-box">
          <AlertTriangle size={14} />
          <div style={{ flex: 1 }}>{lsError}</div>
        </div>
      )}

      <button
        className="primary-btn full-width"
        disabled={lsAnalyzing || lsRunningTrial || !project.summary.hasGeometry}
        onClick={handleLsAnalyze}
      >
        <RefreshCw size={14} className={lsAnalyzing ? "spin-icon" : ""} />{" "}
        {lsAnalyzing
          ? "正在分析分块..."
          : isLsAnalysisStale
            ? "重新分析分块计划（参数已变更）"
            : "分析分块计划（只读）"}
      </button>
      {lsAnalysisProgress && <AnalysisProgressStatus progress={lsAnalysisProgress} />}

      {/* LS-P0-08 Trial & Calibration Section */}
      <div className="ls-trial-panel">
        <div className="ls-trial-title">LS-P0-08 独立试训与显存校准</div>
        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={lsRunBaseline}
            disabled={lsRunningTrial}
            onChange={(e) => setLsRunBaseline(e.target.checked)}
          />
          同步执行普通整场对照基线 (F3)
        </label>
        <div className="two-col">
          <div className="field">
            <label>基线 / 粗模步数</label>
            <div style={{ display: "flex", gap: 4 }}>
              <input
                type="number"
                min={20}
                value={lsBaselineIters}
                disabled={lsRunningTrial || !lsRunBaseline}
                onChange={(e) => setLsBaselineIters(Math.max(20, Number(e.target.value)))}
                title="普通基线步数"
              />
              <input
                type="number"
                min={20}
                value={lsCoarseIters}
                disabled={lsRunningTrial}
                onChange={(e) => setLsCoarseIters(Math.max(20, Number(e.target.value)))}
                title="全局粗模步数"
              />
            </div>
          </div>
          <div className="field">
            <label>单块试训步数 / 增密间隔</label>
            <div style={{ display: "flex", gap: 4 }}>
              <input
                type="number"
                min={40}
                value={lsBlockTrialIters}
                disabled={lsRunningTrial}
                onChange={(e) => setLsBlockTrialIters(Math.max(40, Number(e.target.value)))}
                title="单块试训步数"
              />
              <input
                type="number"
                min={10}
                value={lsBlockRefineEvery}
                disabled={lsRunningTrial}
                onChange={(e) => setLsBlockRefineEvery(Math.max(10, Number(e.target.value)))}
                title="增密间隔 (--refine-every)"
              />
            </div>
          </div>
        </div>
        <div className="field">
          <label>参考显存预算 (MB，无法探测 nvidia-smi 时兜底)</label>
          <input
            type="number"
            min={0}
            value={lsUserVramMb}
            disabled={lsRunningTrial}
            placeholder="例如 8192"
            onChange={(e) => setLsUserVramMb(e.target.value)}
          />
        </div>
        <button
          className="primary-btn full-width"
          disabled={
            lsRunningTrial ||
            lsAnalyzing ||
            trainingBusy ||
            !lsAnalysis ||
            isLsAnalysisStale ||
            engineUnavailable
          }
          onClick={handleLsRunTrials}
        >
          <Cpu size={14} />{" "}
          {lsRunningTrial ? "正在顺序执行两块试训..." : "运行两块独立试训与显存校准"}
        </button>
        <button
          className="mini-btn full-width"
          disabled={lsAnalyzing || lsRunningTrial || !project.summary.hasGeometry}
          onClick={() => void handleLsRestoreTrial()}
        >
          载入已完成的试训
        </button>
      </div>

      <div className="field-card">
        <div className="field-row">
          <span className="field-card-title">正式分块训练队列 (LS-P1)</span>
        </div>
        <div className="field">
          <label>每块目标训练步数</label>
          <input
            type="number"
            min={100}
            step={500}
            value={lsQueueIterations}
            disabled={lsQueueBusy || lsQueueSnapshot?.status === "running"}
            onChange={(e) =>
              setLsQueueIterations(Math.max(100, Number(e.target.value)))
            }
          />
        </div>
        {!confirmedLsTrial && (
          <p className="muted">先完成当前分块计划的试训校准。</p>
        )}
        <button
          className="primary-btn full-width"
          disabled={
            lsQueueBusy ||
            lsRunningTrial ||
            lsAnalyzing ||
            trainingBusy ||
            !lsAnalysis ||
            isLsAnalysisStale ||
            !confirmedLsTrial?.calibratedAnalysis.autoConfirmAllowed ||
            lsQueueSnapshot?.status === "running" ||
            lsQueueSnapshot?.status === "paused" ||
            engineUnavailable
          }
          onClick={handleLsStartQueue}
        >
          <Play size={14} />{" "}
          {lsQueueBusy ? "正在初始化并启动队列..." : "确认计划并启动正式分块训练"}
        </button>
        {lsQueueSnapshot &&
          ["stopped", "interrupted", "failed", "incomplete"].includes(
            lsQueueSnapshot.status
          ) && (
            <button
              className="mini-btn full-width"
              disabled={lsQueueBusy || trainingBusy || engineUnavailable}
              onClick={() => handleLsResumeUnfinishedQueue([])}
            >
              继续未完成队列 ({lsQueueSnapshot.versionName} ·{" "}
              {lsQueueSnapshot.completedBlocks}/{lsQueueSnapshot.totalBlocks} 块)
            </button>
          )}
      </div>
    </>
  );
}

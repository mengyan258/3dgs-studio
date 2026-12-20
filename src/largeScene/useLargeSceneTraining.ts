import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Channel, invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
  LargeSceneAnalysisRequest,
  LargeSceneAnalysisResult,
  LargeSceneTrialReport,
  LargeSceneTrialRequest,
  LsParentRunSummary,
  LsQueueSnapshot,
  LsResumeBlockOverride,
  LsStartQueueRequest,
  ProjectDetail,
} from "../types";
import type { AnalysisProgress } from "./AnalysisProgressStatus";

interface Options {
  project: ProjectDetail;
  trainGeoRunId: string;
  trainUseMasks: boolean;
  trainMaskSetId: string;
  vramMb: number | null | undefined;
  onSystemLog: (msg: string) => void;
}

export function useLargeSceneTraining({
  project, trainGeoRunId, trainUseMasks, trainMaskSetId, vramMb, onSystemLog,
}: Options) {
  // LS-P0-07 / LS-P0-08 state (isolated from formal model versions)
  const [lsTargetBlocks, setLsTargetBlocks] = useState(2);
  const [lsOverlapRatio, setLsOverlapRatio] = useState(0.1);
  const [lsMaxSplats, setLsMaxSplats] = useState(1_200_000);
  const [lsMaxResolution, setLsMaxResolution] = useState(1280);
  const [lsShDegree, setLsShDegree] = useState(2);
  const [lsEvalSplitEvery, setLsEvalSplitEvery] = useState(8);
  const [lsSeed] = useState(42);
  const [lsUseForcedSplit, setLsUseForcedSplit] = useState(false);
  const [lsForcedAxis, setLsForcedAxis] = useState(0);
  const [lsForcedCoord, setLsForcedCoord] = useState(0);
  const [lsRunBaseline, setLsRunBaseline] = useState(true);
  const [lsBaselineIters, setLsBaselineIters] = useState(500);
  const [lsCoarseIters, setLsCoarseIters] = useState(300);
  const [lsBlockTrialIters, setLsBlockTrialIters] = useState(500);
  const [lsBlockRefineEvery, setLsBlockRefineEvery] = useState(150);
  const [lsUserVramMb, setLsUserVramMb] = useState<string>(
    vramMb ? String(Math.round(vramMb)) : ""
  );
  const [lsAnalysis, setLsAnalysis] = useState<LargeSceneAnalysisResult | null>(null);
  const [lsAnalyzedSignature, setLsAnalyzedSignature] = useState<string>("");
  const [lsTrialReport, setLsTrialReport] = useState<LargeSceneTrialReport | null>(null);
  const [lsAnalysisProgress, setLsAnalysisProgress] = useState<AnalysisProgress | null>(null);
  const lsAnalyzing = lsAnalysisProgress !== null;
  const [lsRunningTrial, setLsRunningTrial] = useState(false);
  const [lsQueueIterations, setLsQueueIterations] = useState(5000);
  const [lsQueueSnapshot, setLsQueueSnapshot] = useState<LsQueueSnapshot | null>(null);
  const [lsParentRuns, setLsParentRuns] = useState<LsParentRunSummary[]>([]);
  const [lsQueueBusy, setLsQueueBusy] = useState(false);
  const lsQueueSeqRef = useRef(new Map<string, bigint>());
  const selectedRunRef = useRef("");
  const [lsError, setLsError] = useState<string | null>(null);
  const lsReqSeqRef = useRef(0);

  const effectiveLsGeoId = trainGeoRunId || project.activeGeometryRunId || "";
  const effectiveLsMaskId = trainUseMasks ? (trainMaskSetId || project.activeMaskSetId || "") : "";
  const lsGeoSig = useMemo(() => {
    const r = project.reconRuns.find((run) => run.id === effectiveLsGeoId);
    return r ? `${r.id}:${r.pointCount}:${r.registeredImages}:${r.inputHash ?? ""}` : effectiveLsGeoId;
  }, [project.reconRuns, effectiveLsGeoId]);
  const lsMaskSig = useMemo(() => {
    if (!trainUseMasks) return "none";
    const m = project.maskSets.find((ms) => ms.id === effectiveLsMaskId);
    return m ? `${m.id}:${m.manifestHash}:${m.invertPolarity}` : effectiveLsMaskId;
  }, [project.maskSets, trainUseMasks, effectiveLsMaskId]);
  const lsCurrentSignature = useMemo(
    () =>
      JSON.stringify({
        projectDir: project.summary.projectDir,
        lsGeoSig,
        lsMaskSig,
        lsTargetBlocks,
        lsOverlapRatio,
        lsMaxSplats,
        lsMaxResolution,
        lsShDegree,
        lsEvalSplitEvery,
        lsSeed,
        lsUseForcedSplit,
        lsForcedAxis,
        lsForcedCoord,
      }),
    [
      project.summary.projectDir,
      lsGeoSig,
      lsMaskSig,
      lsTargetBlocks,
      lsOverlapRatio,
      lsMaxSplats,
      lsMaxResolution,
      lsShDegree,
      lsEvalSplitEvery,
      lsSeed,
      lsUseForcedSplit,
      lsForcedAxis,
      lsForcedCoord,
    ]
  );
  const isLsAnalysisStale = Boolean(lsAnalysis && lsAnalyzedSignature !== lsCurrentSignature);
  const confirmedLsTrial =
    lsTrialReport && lsAnalysis && !isLsAnalysisStale &&
      lsTrialReport.inputHash === lsAnalysis.inputHash &&
      [lsTrialReport.planDiff.candidatePlanHash, lsTrialReport.planDiff.calibratedPlanHash].includes(lsAnalysis.planHash)
      ? lsTrialReport
      : null;

  useEffect(() => {
    lsReqSeqRef.current += 1;
    setLsAnalysis(null);
    setLsAnalyzedSignature("");
    setLsTrialReport(null);
    setLsQueueSnapshot(null);
    setLsParentRuns([]);
    lsQueueSeqRef.current.clear();
    selectedRunRef.current = "";
    setLsAnalysisProgress(null);
    setLsRunningTrial(false);
    setLsError(null);
  }, [project.summary.projectDir]);

  const refreshLsParentRuns = useCallback(async () => {
    try {
      const runs = await invoke<LsParentRunSummary[]>("ls_list_parent_runs_cmd", {
        projectDir: project.summary.projectDir,
      });
      setLsParentRuns(runs);
      if (runs.length > 0) {
        const target =
          runs.find((r) =>
            ["running", "paused", "preparing", "interrupted", "stopped", "failed", "incomplete"].includes(
              r.status
            )
          ) || runs[0];
        const snap = await invoke<LsQueueSnapshot>("ls_get_queue_snapshot_cmd", {
          projectDir: project.summary.projectDir,
          runId: target.runId,
        });
        lsQueueSeqRef.current.set(snap.runId, BigInt(snap.eventSeq || "0"));
        selectedRunRef.current = snap.runId;
        setLsQueueSnapshot(snap);
      }
    } catch {
      // Ignore pre-migration or transient DB lookup errors on fresh projects
    }
  }, [project.summary.projectDir]);

  useEffect(() => {
    void refreshLsParentRuns();
  }, [refreshLsParentRuns]);

  useEffect(() => {
    let cancelled = false;
    let unlistenFn: (() => void) | null = null;
    listen<LsQueueSnapshot>("ls-queue-state", (event) => {
      if (cancelled) return;
      const snap = event.payload;
      if (snap.projectDir !== project.summary.projectDir) return;
      const seq = BigInt(snap.eventSeq || "0");
      const previous = lsQueueSeqRef.current.get(snap.runId) ?? 0n;
      if (seq <= previous) return;
      const gap = previous > 0n && seq - previous > 1n;
      lsQueueSeqRef.current.set(snap.runId, seq);
      if (selectedRunRef.current && selectedRunRef.current !== snap.runId) return;
      selectedRunRef.current = snap.runId;
      setLsQueueSnapshot(snap);
      if (gap) {
        void invoke<LsQueueSnapshot>("ls_get_queue_snapshot_cmd", {
          projectDir: project.summary.projectDir,
          runId: snap.runId,
        })
          .then((fresh) => {
            const refreshed = BigInt(fresh.eventSeq || "0");
            if (!cancelled && selectedRunRef.current === fresh.runId &&
              refreshed >= (lsQueueSeqRef.current.get(fresh.runId) ?? 0n)) {
              lsQueueSeqRef.current.set(fresh.runId, refreshed);
              setLsQueueSnapshot(fresh);
            }
          })
          .catch(() => {});
      }
      if (["completed", "incomplete", "stopped", "failed"].includes(snap.status)) {
        void refreshLsParentRuns();
      }
    }).then((fn) => {
      if (cancelled) {
        fn();
      } else {
        unlistenFn = fn;
      }
    });
    return () => {
      cancelled = true;
      unlistenFn?.();
    };
  }, [project.summary.projectDir, refreshLsParentRuns]);

  const buildLsAnalysisRequest = (requestId: string): LargeSceneAnalysisRequest => ({
    requestId,
    projectDir: project.summary.projectDir,
    geometryRunId: trainGeoRunId || null,
    maskSetId: trainUseMasks && trainMaskSetId ? trainMaskSetId : null,
    useMasks: trainUseMasks,
    targetBlocks: lsTargetBlocks,
    overlapRatio: lsOverlapRatio,
    maxSplatsPerBlock: lsMaxSplats,
    maxResolution: lsMaxResolution,
    shDegree: lsShDegree,
    evalSplitEvery: lsEvalSplitEvery,
    seed: lsSeed,
    forcedSplit: lsUseForcedSplit
      ? { axis: lsForcedAxis, coord: lsForcedCoord, overlapDistance: null }
      : null,
    coarsePlyPath: null,
    generatePreviewMasks: true,
  });

  const handleLsAnalyze = async () => {
    const seq = ++lsReqSeqRef.current;
    const reqId = `ls_req_${seq}`;
    const sigSnapshot = lsCurrentSignature;
    const onProgress = new Channel<AnalysisProgress>((progress) => {
      if (seq === lsReqSeqRef.current) setLsAnalysisProgress(progress);
    });
    setLsAnalysisProgress({ stage: "readingGeometry" });
    setLsError(null);
    try {
      const res = await invoke<LargeSceneAnalysisResult>("ls_analyze_scene_cmd", {
        req: buildLsAnalysisRequest(reqId),
        onProgress,
      });
      if (seq !== lsReqSeqRef.current || res.requestId !== reqId) {
        return; // Discard stale out-of-order response
      }
      setLsAnalysis(res);
      setLsAnalyzedSignature(sigSnapshot);
      onSystemLog(
        `[LS-P0-07] 只读分块分析完成 (${res.blocks.length} 块, 跨界图 ${res.crossBoundaryImages.length} 张, plan=${res.planHash.slice(0, 8)})`
      );
    } catch (err) {
      if (seq === lsReqSeqRef.current) {
        const msg = String(err);
        setLsError(msg);
        onSystemLog(`[LS Analysis Error] ${msg}`);
      }
    } finally {
      onProgress.onmessage = () => {};
      if (seq === lsReqSeqRef.current) {
        setLsAnalysisProgress(null);
      }
    }
  };

  const handleLsCancelPreview = async () => {
    ++lsReqSeqRef.current;
    setLsAnalysis(null);
    setLsAnalyzedSignature("");
    setLsAnalysisProgress(null);
    setLsTrialReport(null);
    setLsError(null);
    try {
      await invoke("ls_clear_preview_cache_cmd", {
        projectDir: project.summary.projectDir,
      });
      onSystemLog("[LS-P0-07] 已取消并清空只读分块预览缓存（未分配任何正式模型版本）");
    } catch (err) {
      onSystemLog(`[LS Preview Clear Warning] ${String(err)}`);
    }
  };

  const handleLsRunTrials = async () => {
    if (!lsAnalysis || isLsAnalysisStale) return;
    setLsRunningTrial(true);
    setLsError(null);
    const seq = ++lsReqSeqRef.current;
    const reqId = `ls_trial_${seq}`;
    const signature = lsCurrentSignature;
    const parsedUserVram = Number(lsUserVramMb);
    const trialReq: LargeSceneTrialRequest = {
      analysisRequest: buildLsAnalysisRequest(reqId),
      runBaseline: lsRunBaseline,
      baselineIterations: lsBaselineIters,
      coarseIterations: lsCoarseIters,
      coarseMaxResolution: 768,
      coarseMaxSplats: 200_000,
      coarseShDegree: 1,
      coarseMaxSeedPoints: 200_000,
      blockTrialIterations: lsBlockTrialIters,
      blockRefineEvery: lsBlockRefineEvery,
      blockTrialMaxResolution: lsMaxResolution,
      blockTrialMaxSplats: lsMaxSplats,
      blockTrialShDegree: lsShDegree,
      userVramBudgetMb:
        Number.isFinite(parsedUserVram) && parsedUserVram > 0 ? Math.round(parsedUserVram) : null,
      sampleMemoryEvery: 50,
    };
    try {
      onSystemLog("[LS-P0-08] 开始在隔离目录顺序执行两块试训与显存校准...");
      const report = await invoke<LargeSceneTrialReport>("ls_run_trials_and_calibration_cmd", {
        req: trialReq,
      });
      if (seq !== lsReqSeqRef.current) return;
      applyLsTrialReport(report, signature);
      onSystemLog(
        `[LS-P0-08] 试训与校准完成 (${report.runs.length} 轮运行, 待确认计划=${report.planDiff.calibratedPlanHash.slice(0, 8)}, 报告=${report.reportPath})`
      );
    } catch (err) {
      if (seq !== lsReqSeqRef.current) return;
      const msg = String(err);
      setLsError(msg);
      onSystemLog(`[LS Trial Error] ${msg}`);
    } finally {
      if (seq === lsReqSeqRef.current) setLsRunningTrial(false);
    }
  };

  const applyLsTrialReport = (report: LargeSceneTrialReport, signature: string) => {
    setLsTrialReport(report);
    setLsAnalysis(report.calibratedAnalysis);
    setLsAnalyzedSignature(signature);
  };

  const handleLsRestoreTrial = async () => {
    const seq = ++lsReqSeqRef.current;
    const signature = lsCurrentSignature;
    setLsError(null);
    setLsAnalysisProgress({ stage: "restoringTrial" });
    try {
      const report = await invoke<LargeSceneTrialReport>("ls_restore_trial_cmd", {
        req: buildLsAnalysisRequest(`ls_restore_${seq}`),
      });
      if (seq !== lsReqSeqRef.current) return;
      applyLsTrialReport(report, signature);
      onSystemLog(`[LS-P0-08] 已载入试训 ${report.trialId}，待确认计划 ${report.planDiff.calibratedPlanHash.slice(0, 8)}`);
    } catch (error) {
      if (seq === lsReqSeqRef.current) setLsError(String(error));
    } finally {
      if (seq === lsReqSeqRef.current) setLsAnalysisProgress(null);
    }
  };

  const handleLsSelectParentRun = async (runId: string) => {
    try {
      const snap = await invoke<LsQueueSnapshot>("ls_get_queue_snapshot_cmd", {
        projectDir: project.summary.projectDir,
        runId,
      });
      lsQueueSeqRef.current.set(snap.runId, BigInt(snap.eventSeq || "0"));
      selectedRunRef.current = snap.runId;
      setLsQueueSnapshot(snap);
    } catch (err) {
      setLsError(String(err));
    }
  };

  const handleLsStartQueue = async () => {
    if (!lsAnalysis || isLsAnalysisStale || !confirmedLsTrial?.calibratedAnalysis.autoConfirmAllowed) return;
    setLsQueueBusy(true);
    setLsError(null);
    const seq = ++lsReqSeqRef.current;
    const reqId = `ls_start_${seq}_${Date.now()}`;
    const startReq: LsStartQueueRequest = {
      clientRequestId: reqId,
      analysisRequest: buildLsAnalysisRequest(reqId),
      expectedInputHash: lsAnalysis.inputHash,
      expectedPlanHash: confirmedLsTrial.planDiff.calibratedPlanHash,
      targetIterationsPerBlock: Math.max(100, Math.round(lsQueueIterations)),
      calibrationTrialId: confirmedLsTrial.trialId,
      checkpointInterval: null,
    };
    try {
      const snap = await invoke<LsQueueSnapshot>("ls_start_queue_cmd", { req: startReq });
      lsQueueSeqRef.current.set(snap.runId, BigInt(snap.eventSeq || "0"));
      selectedRunRef.current = snap.runId;
      setLsQueueSnapshot(snap);
      await refreshLsParentRuns();
      onSystemLog(
        `[LS-P1] 已确认计划并启动正式分块训练 (${snap.versionName} / ${snap.runId}, ${snap.totalBlocks} 块)`
      );
    } catch (err) {
      const msg = String(err);
      setLsError(msg);
      onSystemLog(`[LS Queue Start Error] ${msg}`);
    } finally {
      setLsQueueBusy(false);
    }
  };

  const handleLsPauseQueue = async () => {
    if (!lsQueueSnapshot) return;
    setLsQueueBusy(true);
    setLsError(null);
    try {
      const snap = await invoke<LsQueueSnapshot>("ls_pause_queue_cmd", {
        projectDir: project.summary.projectDir,
        runId: lsQueueSnapshot.runId,
        expectedAttempt: lsQueueSnapshot.currentAttempt || null,
      });
      lsQueueSeqRef.current.set(snap.runId, BigInt(snap.eventSeq || "0"));
      setLsQueueSnapshot(snap);
    } catch (err) {
      setLsError(String(err));
    } finally {
      setLsQueueBusy(false);
    }
  };

  const handleLsResumePausedQueue = async () => {
    if (!lsQueueSnapshot) return;
    setLsQueueBusy(true);
    setLsError(null);
    try {
      const snap = await invoke<LsQueueSnapshot>("ls_resume_paused_queue_cmd", {
        projectDir: project.summary.projectDir,
        runId: lsQueueSnapshot.runId,
        expectedAttempt: lsQueueSnapshot.currentAttempt || null,
      });
      lsQueueSeqRef.current.set(snap.runId, BigInt(snap.eventSeq || "0"));
      setLsQueueSnapshot(snap);
    } catch (err) {
      setLsError(String(err));
    } finally {
      setLsQueueBusy(false);
    }
  };

  const handleLsStopAndSaveQueue = async () => {
    if (!lsQueueSnapshot) return;
    setLsQueueBusy(true);
    setLsError(null);
    try {
      const snap = await invoke<LsQueueSnapshot>("ls_stop_and_save_queue_cmd", {
        projectDir: project.summary.projectDir,
        runId: lsQueueSnapshot.runId,
        expectedAttempt: lsQueueSnapshot.currentAttempt || null,
      });
      lsQueueSeqRef.current.set(snap.runId, BigInt(snap.eventSeq || "0"));
      setLsQueueSnapshot(snap);
      onSystemLog(`[LS-P1] 已请求保存并安全停止队列 ${lsQueueSnapshot.runId}`);
    } catch (err) {
      setLsError(String(err));
    } finally {
      setLsQueueBusy(false);
    }
  };

  const handleLsResumeUnfinishedQueue = async (overrides: LsResumeBlockOverride[] = []) => {
    if (!lsQueueSnapshot) return;
    setLsQueueBusy(true);
    setLsError(null);
    try {
      const snap = await invoke<LsQueueSnapshot>("ls_resume_queue_cmd", {
        req: {
          projectDir: project.summary.projectDir,
          runId: lsQueueSnapshot.runId,
          overrides,
          expectedPlanHash: lsQueueSnapshot.planHash,
          expectedInputHash: lsQueueSnapshot.inputHash,
          checkpointInterval: null,
        },
      });
      lsQueueSeqRef.current.set(snap.runId, BigInt(snap.eventSeq || "0"));
      setLsQueueSnapshot(snap);
      onSystemLog(`[LS-P1] 已继续恢复未完成队列 ${lsQueueSnapshot.runId}`);
    } catch (err) {
      const msg = String(err);
      setLsError(msg);
      onSystemLog(`[LS Queue Resume Error] ${msg}`);
    } finally {
      setLsQueueBusy(false);
    }
  };

  return {
    confirmedLsTrial, handleLsAnalyze, handleLsCancelPreview, handleLsPauseQueue,
    handleLsRestoreTrial, handleLsResumePausedQueue, handleLsResumeUnfinishedQueue, handleLsRunTrials, handleLsSelectParentRun,
    handleLsStartQueue, handleLsStopAndSaveQueue, isLsAnalysisStale, lsAnalysis,
    lsAnalysisProgress, lsAnalyzing, lsBaselineIters, lsBlockRefineEvery, lsBlockTrialIters,
    lsCoarseIters, lsError, lsEvalSplitEvery, lsForcedAxis,
    lsForcedCoord, lsMaxResolution, lsMaxSplats, lsOverlapRatio,
    lsParentRuns, lsQueueBusy, lsQueueIterations, lsQueueSnapshot,
    lsRunBaseline, lsRunningTrial, lsShDegree, lsTargetBlocks,
    lsTrialReport, lsUseForcedSplit, lsUserVramMb, refreshLsParentRuns,
    setLsBaselineIters, setLsBlockRefineEvery, setLsBlockTrialIters, setLsCoarseIters,
    setLsEvalSplitEvery, setLsForcedAxis, setLsForcedCoord, setLsMaxResolution,
    setLsMaxSplats, setLsOverlapRatio, setLsQueueIterations, setLsRunBaseline,
    setLsShDegree, setLsTargetBlocks, setLsUseForcedSplit, setLsUserVramMb,
  };
}

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import {
  AlertTriangle,
  Brush,
  CheckCircle2,
  Eraser,
  FolderOpen,
  Layers,
  MousePointer,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  Sparkles,
  Square,
  Wand2,
} from "lucide-react";
import {
  AiEnvReport,
  InputManifestImage,
  MaskCoverageReport,
  MaskSet,
  MaskSetManifest,
  ProjectDetail,
  Sam2PreviewResult,
} from "../types";

interface MaskWorkspaceProps {
  project: ProjectDetail;
  staticPort: number | null;
  aiEnv: AiEnvReport | null;
  runningStage: string | null;
  onRefreshProject: () => void;
  onStopProcess: () => void;
  onSystemLog: (msg: string) => void;
}

interface PromptPoint {
  x: number;
  y: number;
  label: 1 | 0; // 1=positive, 0=negative
}

export const MaskWorkspace: React.FC<MaskWorkspaceProps> = ({
  project,
  staticPort,
  aiEnv,
  runningStage,
  onRefreshProject,
  onStopProcess,
  onSystemLog,
}) => {
  const completedRuns = useMemo(
    () => project.reconRuns.filter((r) => r.status === "completed"),
    [project.reconRuns]
  );

  const [selectedGeoRunId, setSelectedGeoRunId] = useState<string>(
    project.activeGeometryRunId || completedRuns[0]?.id || ""
  );
  const [geoImages, setGeoImages] = useState<InputManifestImage[]>([]);
  const [selectedMaskSetId, setSelectedMaskSetId] = useState<string>(
    project.activeMaskSetId || project.maskSets[0]?.id || ""
  );
  const [maskManifest, setMaskManifest] = useState<MaskSetManifest | null>(null);
  const [coverage, setCoverage] = useState<MaskCoverageReport | null>(null);

  // Import state
  const [importMaskDir, setImportMaskDir] = useState("");
  const [importName, setImportName] = useState("");
  const [importInvert, setImportInvert] = useState(false);

  // Preview & interactive canvas state
  const [selectedStem, setSelectedStem] = useState<string>("");
  const [showOverlay, setShowOverlay] = useState(true);
  const [previewInvert, setPreviewInvert] = useState(false);

  // Canvas tool mode: "sam2_pos" | "sam2_neg" | "brush_ignore" | "brush_keep"
  const [toolMode, setToolMode] = useState<
    "sam2_pos" | "sam2_neg" | "brush_ignore" | "brush_keep"
  >("sam2_pos");
  const [brushRadius, setBrushRadius] = useState(18);
  const [promptPointsByStem, setPromptPointsByStem] = useState<Record<string, PromptPoint[]>>({});
  const [sam2PreviewUrl, setSam2PreviewUrl] = useState<string | null>(null);
  const [sam2BatchId, setSam2BatchId] = useState<string>(project.batches[0]?.id || "");
  const [sam2ExcludeObj, setSam2ExcludeObj] = useState(true);
  const [sam2RangeStart, setSam2RangeStart] = useState<string>("");
  const [sam2RangeEnd, setSam2RangeEnd] = useState<string>("");
  const [hasUnsavedCanvasEdit, setHasUnsavedCanvasEdit] = useState(false);

  const baseImgRef = useRef<HTMLImageElement | null>(null);
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskBufferCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef(false);
  const prevActiveMaskSetIdRef = useRef<string | null>(project.activeMaskSetId);
  const redrawCompositeRef = useRef<() => void>(() => {});

  useEffect(() => {
    if (project.activeGeometryRunId && !selectedGeoRunId) {
      setSelectedGeoRunId(project.activeGeometryRunId);
    } else if (!selectedGeoRunId && completedRuns.length > 0) {
      setSelectedGeoRunId(completedRuns[0].id);
    }
  }, [project.activeGeometryRunId, completedRuns, selectedGeoRunId]);

  useEffect(() => {
    if (project.activeMaskSetId && project.activeMaskSetId !== prevActiveMaskSetIdRef.current) {
      setSelectedMaskSetId(project.activeMaskSetId);
    } else if (!selectedMaskSetId && project.maskSets.length > 0) {
      setSelectedMaskSetId(project.activeMaskSetId || project.maskSets[0].id);
    }
    prevActiveMaskSetIdRef.current = project.activeMaskSetId;
  }, [project.activeMaskSetId, project.maskSets, selectedMaskSetId]);

  // Load geometry run images
  useEffect(() => {
    if (!selectedGeoRunId) {
      setGeoImages([]);
      return;
    }
    invoke<InputManifestImage[]>("get_geometry_run_images_cmd", {
      projectDir: project.summary.projectDir,
      runId: selectedGeoRunId,
    })
      .then((imgs) => {
        setGeoImages(imgs);
        if (imgs.length > 0 && !imgs.some((i) => i.datasetStem === selectedStem)) {
          setSelectedStem(imgs[0].datasetStem);
        }
      })
      .catch((err) => onSystemLog(`[Mask] 读取几何图片列表失败: ${String(err)}`));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project.summary.projectDir, selectedGeoRunId]);

  // Load mask manifest & coverage
  const refreshMaskDetail = useCallback(() => {
    if (!selectedMaskSetId || !selectedGeoRunId) {
      setMaskManifest(null);
      setCoverage(null);
      return;
    }
    invoke<MaskSetManifest>("get_mask_set_manifest_cmd", {
      projectDir: project.summary.projectDir,
      maskSetId: selectedMaskSetId,
    })
      .then((m) => {
        setMaskManifest(m);
        setPreviewInvert(m.invertPolarity);
      })
      .catch(() => setMaskManifest(null));

    invoke<MaskCoverageReport>("check_mask_coverage_cmd", {
      projectDir: project.summary.projectDir,
      maskSetId: selectedMaskSetId,
      geometryRunId: selectedGeoRunId,
    })
      .then(setCoverage)
      .catch(() => setCoverage(null));
  }, [project.summary.projectDir, selectedMaskSetId, selectedGeoRunId]);

  useEffect(() => {
    refreshMaskDetail();
  }, [refreshMaskDetail, project.maskSets]);

  const currentGeoImg = useMemo(
    () => geoImages.find((i) => i.datasetStem === selectedStem) ?? null,
    [geoImages, selectedStem]
  );

  const currentMaskEntry = useMemo(
    () => maskManifest?.entries.find((e) => e.datasetStem === selectedStem) ?? null,
    [maskManifest, selectedStem]
  );

  const activeMaskSet = useMemo(
    () => project.maskSets.find((m) => m.id === selectedMaskSetId) ?? null,
    [project.maskSets, selectedMaskSetId]
  );

  const currentPrompts = promptPointsByStem[selectedStem] || [];

  // Render composite preview (base image + mask overlay + prompt markers)
  const redrawComposite = useCallback(() => {
    const disp = displayCanvasRef.current;
    const baseImg = baseImgRef.current;
    const maskBuf = maskBufferCanvasRef.current;
    if (!disp || !baseImg || !baseImg.complete || baseImg.naturalWidth === 0) return;

    const w = baseImg.naturalWidth;
    const h = baseImg.naturalHeight;
    if (disp.width !== w || disp.height !== h) {
      disp.width = w;
      disp.height = h;
    }
    const ctx = disp.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(baseImg, 0, 0, w, h);

    if (showOverlay && maskBuf && maskBuf.width === w && maskBuf.height === h) {
      const mctx = maskBuf.getContext("2d");
      if (mctx) {
        const imgData = mctx.getImageData(0, 0, w, h);
        const overlayData = ctx.createImageData(w, h);
        const src = imgData.data;
        const dst = overlayData.data;
        for (let i = 0; i < src.length; i += 4) {
          const val = previewInvert ? 255 - src[i] : src[i];
          // Brush: 0 (black) = ignored region -> highlight in translucent crimson
          if (val < 128) {
            dst[i] = 239;
            dst[i + 1] = 68;
            dst[i + 2] = 68;
            dst[i + 3] = 145;
          } else {
            dst[i + 3] = 0;
          }
        }
        const tempC = document.createElement("canvas");
        tempC.width = w;
        tempC.height = h;
        const tctx = tempC.getContext("2d");
        if (tctx) {
          tctx.putImageData(overlayData, 0, 0);
          ctx.drawImage(tempC, 0, 0);
        }
      }
    }

    // Draw SAM 2 prompt markers
    for (const pt of currentPrompts) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, Math.max(5, w * 0.008), 0, Math.PI * 2);
      ctx.fillStyle = pt.label === 1 ? "#22c55e" : "#ef4444";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    }
  }, [showOverlay, previewInvert, currentPrompts]);

  redrawCompositeRef.current = redrawComposite;

  // Load base image & mask buffer whenever selectedStem or mask entry changes
  useEffect(() => {
    setHasUnsavedCanvasEdit(false);
    setSam2PreviewUrl(null);
    if (!currentGeoImg || !staticPort) return;

    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      baseImgRef.current = img;
      const w = img.naturalWidth;
      const h = img.naturalHeight;
      if (!maskBufferCanvasRef.current) {
        maskBufferCanvasRef.current = document.createElement("canvas");
      }
      const mbuf = maskBufferCanvasRef.current;
      mbuf.width = w;
      mbuf.height = h;
      const mctx = mbuf.getContext("2d");
      if (mctx) {
        // Default white (keep all) if no mask loaded yet
        mctx.fillStyle = "#ffffff";
        mctx.fillRect(0, 0, w, h);

        const maskFilePath = currentMaskEntry?.maskPath;
        if (maskFilePath) {
          const mImg = new Image();
          mImg.crossOrigin = "anonymous";
          mImg.onload = () => {
            if (cancelled) return;
            mctx.imageSmoothingEnabled = false;
            mctx.drawImage(mImg, 0, 0, w, h);
            redrawCompositeRef.current();
          };
          mImg.src = `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(
            maskFilePath
          )}&t=${Date.now()}`;
        } else {
          redrawCompositeRef.current();
        }
      }
    };
    img.src = `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(
      currentGeoImg.sourcePath
    )}`;
    return () => {
      cancelled = true;
    };
  }, [currentGeoImg?.sourcePath, currentMaskEntry?.maskPath, staticPort]);

  useEffect(() => {
    if (!sam2PreviewUrl) return;
    let cancelled = false;
    const mImg = new Image();
    mImg.crossOrigin = "anonymous";
    mImg.onload = () => {
      if (cancelled) return;
      const mbuf = maskBufferCanvasRef.current;
      if (!mbuf) return;
      const mctx = mbuf.getContext("2d");
      if (mctx) {
        mctx.imageSmoothingEnabled = false;
        mctx.drawImage(mImg, 0, 0, mbuf.width, mbuf.height);
        if (previewInvert) {
          const imgData = mctx.getImageData(0, 0, mbuf.width, mbuf.height);
          const d = imgData.data;
          for (let i = 0; i < d.length; i += 4) {
            d[i] = 255 - d[i];
            d[i + 1] = 255 - d[i + 1];
            d[i + 2] = 255 - d[i + 2];
          }
          mctx.putImageData(imgData, 0, 0);
        }
        redrawCompositeRef.current();
      }
    };
    mImg.src = sam2PreviewUrl;
    return () => {
      cancelled = true;
    };
  }, [sam2PreviewUrl, previewInvert]);

  useEffect(() => {
    redrawComposite();
  }, [redrawComposite]);

  const getCanvasCoords = (e: React.MouseEvent<HTMLCanvasElement>): [number, number] | null => {
    const canvas = displayCanvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
    return [x, y];
  };

  const paintBrushAt = (x: number, y: number) => {
    const mbuf = maskBufferCanvasRef.current;
    if (!mbuf) return;
    const mctx = mbuf.getContext("2d");
    if (!mctx) return;
    const isIgnore = toolMode === "brush_ignore";
    const effectiveBlack = previewInvert ? !isIgnore : isIgnore;
    mctx.fillStyle = effectiveBlack ? "#000000" : "#ffffff";
    mctx.beginPath();
    mctx.arc(x, y, brushRadius, 0, Math.PI * 2);
    mctx.fill();
    setHasUnsavedCanvasEdit(true);
    redrawComposite();
  };

  const handleCanvasMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const coords = getCanvasCoords(e);
    if (!coords) return;
    const [x, y] = coords;
    if (toolMode === "sam2_pos" || toolMode === "sam2_neg") {
      const label: 1 | 0 = e.shiftKey ? 0 : toolMode === "sam2_pos" ? 1 : 0;
      setPromptPointsByStem((prev) => ({
        ...prev,
        [selectedStem]: [...(prev[selectedStem] || []), { x, y, label }],
      }));
    } else {
      drawingRef.current = true;
      paintBrushAt(x, y);
    }
  };

  const handleCanvasMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    if (toolMode !== "brush_ignore" && toolMode !== "brush_keep") return;
    const coords = getCanvasCoords(e);
    if (!coords) return;
    paintBrushAt(coords[0], coords[1]);
  };

  const handleCanvasMouseUp = () => {
    drawingRef.current = false;
  };

  const handlePickMaskFolder = async () => {
    const sel = await open({ directory: true, multiple: false });
    if (typeof sel === "string") setImportMaskDir(sel);
  };

  const handleImportMasks = async () => {
    if (!selectedGeoRunId || !importMaskDir.trim()) return;
    try {
      const ms = await invoke<MaskSet>("import_mask_folder_cmd", {
        projectDir: project.summary.projectDir,
        geometryRunId: selectedGeoRunId,
        maskDir: importMaskDir.trim(),
        name: importName.trim() || null,
        invertInput: importInvert,
      });
      setSelectedMaskSetId(ms.id);
      setImportMaskDir("");
      setImportName("");
      onRefreshProject();
      onSystemLog(`[Mask] 已导入 Mask 集合 ${ms.name} (${ms.coveredCount}/${ms.totalCount} 帧)`);
    } catch (err) {
      onSystemLog(`[Mask Import Error] ${String(err)}`);
    }
  };

  const handleFillWhite = async () => {
    if (!selectedMaskSetId || !selectedGeoRunId) return;
    try {
      const ms = await invoke<MaskSet>("fill_missing_masks_white_cmd", {
        projectDir: project.summary.projectDir,
        baseMaskSetId: selectedMaskSetId,
        geometryRunId: selectedGeoRunId,
      });
      setSelectedMaskSetId(ms.id);
      onRefreshProject();
      onSystemLog(`[Mask] 已补全缺失帧为全白并保存新版本 ${ms.name} (${ms.coveredCount}/${ms.totalCount})`);
    } catch (err) {
      onSystemLog(`[Mask Fill Error] ${String(err)}`);
    }
  };

  const handleTogglePolarity = async () => {
    if (!selectedMaskSetId || !activeMaskSet) return;
    try {
      const next = !activeMaskSet.invertPolarity;
      const newMs = await invoke<MaskSet>("toggle_mask_polarity_cmd", {
        projectDir: project.summary.projectDir,
        maskSetId: selectedMaskSetId,
        invert: next,
      });
      setSelectedMaskSetId(newMs.id);
      onRefreshProject();
      onSystemLog(
        `[Mask] 已生成反相新版本 ${newMs.name} (${newMs.id})，原版本 ${activeMaskSet.id} 已保留`
      );
    } catch (err) {
      onSystemLog(`[Mask Polarity Error] ${String(err)}`);
    }
  };

  const handleSaveCanvasEdit = async () => {
    const mbuf = maskBufferCanvasRef.current;
    if (!mbuf || !selectedGeoRunId || !selectedStem) return;
    const blob = await new Promise<Blob | null>((resolve) => mbuf.toBlob(resolve, "image/png"));
    if (!blob) return;
    const bytes = Array.from(new Uint8Array(await blob.arrayBuffer()));
    try {
      const ms = await invoke<MaskSet>("save_edited_mask_cmd", {
        projectDir: project.summary.projectDir,
        baseMaskSetId: selectedMaskSetId || null,
        geometryRunId: selectedGeoRunId,
        datasetStem: selectedStem,
        pngBytes: bytes,
        newName: null,
      });
      setSelectedMaskSetId(ms.id);
      setHasUnsavedCanvasEdit(false);
      onRefreshProject();
      onSystemLog(`[Mask] 已保存帧 ${selectedStem} 的手动修正至新版本 ${ms.name}`);
    } catch (err) {
      onSystemLog(`[Mask Save Error] ${String(err)}`);
    }
  };

  const handleSam2PredictFrame = async () => {
    if (!currentGeoImg || currentPrompts.length === 0 || !staticPort) return;
    try {
      const res = await invoke<Sam2PreviewResult>("sam2_predict_frame_cmd", {
        projectDir: project.summary.projectDir,
        imagePath: currentGeoImg.sourcePath,
        datasetStem: currentGeoImg.datasetStem,
        points: currentPrompts.map((p) => ({ x: p.x, y: p.y, label: p.label })),
        boxCoords: null,
        excludeObject: sam2ExcludeObj,
      });
      setSam2PreviewUrl(
        `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(
          res.maskPngPath
        )}&t=${Date.now()}`
      );
      setHasUnsavedCanvasEdit(true);
      onSystemLog(
        `[SAM 2] 单帧分割完成 (${currentGeoImg.datasetStem}, score=${res.score.toFixed(3)}, fg=${res.foregroundPixels}px)`
      );
    } catch (err) {
      onSystemLog(`[SAM 2 Error] ${String(err)}`);
    }
  };

  const selectedSam2Batch = useMemo(
    () => project.batches.find((b) => b.id === sam2BatchId) ?? null,
    [project.batches, sam2BatchId]
  );

  const handleSam2PropagateVideo = async () => {
    if (!selectedGeoRunId || !sam2BatchId) return;
    const promptEntries = Object.entries(promptPointsByStem).filter(([, pts]) => pts.length > 0);
    if (promptEntries.length === 0) {
      onSystemLog("[SAM 2] 请先在至少一帧图像上点击正/负提示点");
      return;
    }
    const stemToMedia = new Map(geoImages.map((g) => [g.datasetStem, g]));
    const promptFrames = promptEntries
      .map(([stem, pts]) => {
        const g = stemToMedia.get(stem);
        if (!g) return null;
        return {
          mediaId: g.mediaId,
          datasetStem: g.datasetStem,
          orderedIndex: null,
          objectId: 1,
          points: pts.map((p) => ({ x: p.x, y: p.y, label: p.label })),
          boxCoords: null,
        };
      })
      .filter(Boolean);

    try {
      await invoke("start_sam2_propagate", {
        req: {
          projectDir: project.summary.projectDir,
          geometryRunId: selectedGeoRunId,
          batchId: sam2BatchId,
          name: null,
          excludeObject: sam2ExcludeObj,
          promptFrames,
          rangeStart: sam2RangeStart.trim() ? Number(sam2RangeStart) : null,
          rangeEnd: sam2RangeEnd.trim() ? Number(sam2RangeEnd) : null,
        },
      });
    } catch (err) {
      onSystemLog(`[SAM 2 Propagate Error] ${String(err)}`);
    }
  };

  const handleSetActiveMaskSet = async (id: string | null) => {
    try {
      await invoke("set_active_mask_set_cmd", {
        projectDir: project.summary.projectDir,
        maskSetId: id,
      });
      onRefreshProject();
    } catch (err) {
      onSystemLog(`[Mask] 切换激活 Mask 失败: ${String(err)}`);
    }
  };

  const currentFrameIdx = useMemo(
    () => geoImages.findIndex((im) => im.datasetStem === selectedStem),
    [geoImages, selectedStem]
  );

  return (
    <div
      className="ws-page"
      style={{ display: "flex", flexDirection: "column", gap: 12, minWidth: 0, height: "100%", overflow: "hidden" }}
    >
      <div className="ws-page-header" style={{ flexShrink: 0, flexWrap: "wrap", gap: 8 }}>
        <h2>04 Mask 遮罩与 SAM 2 交互分割</h2>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <span style={{ fontSize: 12, color: "#94a3b8" }}>目标几何版本:</span>
          <select
            value={selectedGeoRunId}
            onChange={(e) => setSelectedGeoRunId(e.target.value)}
          >
            {completedRuns.map((r) => (
              <option key={r.id} value={r.id}>
                {r.id} ({r.engine.toUpperCase()} · {r.registeredImages} 张)
              </option>
            ))}
          </select>
          <button className="mini-btn" onClick={onRefreshProject}>
            <RefreshCw size={12} /> 刷新
          </button>
        </div>
      </div>

      {completedRuns.length === 0 ? (
        <div className="empty-hint">请先在「03 几何重建」完成至少一轮 COLMAP 或 VGGT 重建。</div>
      ) : (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "360px minmax(0, 1fr)",
            gap: 14,
            minHeight: 0,
            minWidth: 0,
            flex: 1,
            overflow: "hidden",
          }}
        >
          {/* Left column: Mask Sets, External Import, SAM 2 Controls */}
          <div style={{ display: "flex", flexDirection: "column", gap: 12, minHeight: 0, overflowY: "auto", paddingRight: 2 }}>
            <section className="config-card">
              <div className="field-row">
                <h3>Mask 集合版本 ({project.maskSets.length})</h3>
                {project.activeMaskSetId && (
                  <button className="mini-btn" onClick={() => handleSetActiveMaskSet(null)}>
                    取消启用 Mask
                  </button>
                )}
              </div>
              {project.maskSets.length === 0 ? (
                <div className="empty-hint">暂无 Mask 集合，可在下方导入或使用 SAM 2 生成</div>
              ) : (
                <div className="version-list">
                  {project.maskSets.map((ms) => {
                    const isActive = project.activeMaskSetId === ms.id;
                    const isSel = selectedMaskSetId === ms.id;
                    return (
                      <div
                        key={ms.id}
                        className="version-row"
                        style={{
                          cursor: "pointer",
                          borderColor: isSel ? "#38bdf8" : undefined,
                          background: isSel ? "rgba(56, 189, 248, 0.08)" : undefined,
                        }}
                        onClick={() => setSelectedMaskSetId(ms.id)}
                      >
                        <div>
                          <strong>{ms.name}</strong>{" "}
                          <span className={ms.coveredCount === ms.totalCount ? "tag-ok" : "tag-err"}>
                            {ms.coveredCount}/{ms.totalCount}
                          </span>
                          <div className="version-sub">
                            {ms.id} · {ms.sourceType}
                            {ms.invertPolarity ? " · 已反相" : ""}
                          </div>
                        </div>
                        <button
                          className={isActive ? "primary-btn" : "mini-btn"}
                          onClick={(e) => {
                            e.stopPropagation();
                            handleSetActiveMaskSet(isActive ? null : ms.id);
                          }}
                        >
                          {isActive ? "训练已启用" : "设为训练用"}
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}

              {coverage && !coverage.complete && (
                <div className="warning-box" style={{ marginTop: 8 }}>
                  <AlertTriangle size={14} />
                  <div style={{ flex: 1 }}>
                    当前 Mask 集合缺少 {coverage.totalImages - coverage.coveredImages} 帧（默认会阻止启动训练）。
                    <div style={{ marginTop: 6 }}>
                      <button className="mini-btn" onClick={handleFillWhite}>
                        <CheckCircle2 size={12} /> 补全缺失帧为全白 Mask 并保存新版本
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </section>

            {/* P4: External Mask Import */}
            <section className="config-card">
              <h3>导入外部逐帧 Mask (P4)</h3>
              <p className="hub-desc">
                按数据集映射匹配（自动处理跨批次同名图片）；黑色 (0) 忽略训练，白色 (255) 保留学习。
              </p>
              <div className="field">
                <label>Mask 文件夹路径</label>
                <div className="input-with-btn">
                  <input
                    value={importMaskDir}
                    onChange={(e) => setImportMaskDir(e.target.value)}
                    placeholder="选择包含 PNG/JPG Mask 的目录..."
                  />
                  <button onClick={handlePickMaskFolder}>
                    <FolderOpen size={13} />
                  </button>
                </div>
              </div>
              <div className="field">
                <label>集合名称（选填）</label>
                <input
                  value={importName}
                  onChange={(e) => setImportName(e.target.value)}
                  placeholder="例如：去行人遮罩 v1"
                />
              </div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={importInvert}
                  onChange={(e) => setImportInvert(e.target.checked)}
                />
                导入时反转极性（原图白=忽略、黑=保留时勾选）
              </label>
              <button
                className="primary-btn full-width"
                disabled={!importMaskDir.trim() || !selectedGeoRunId}
                onClick={handleImportMasks}
              >
                <Layers size={14} /> 导入并绑定到当前几何版本
              </button>
            </section>

            {/* P5: SAM 2 Controls */}
            <section className="config-card">
              <div className="field-row">
                <h3>SAM 2 交互分割与传播 (P5)</h3>
                <span className={aiEnv?.sam2Ready ? "tag-ok" : "tag-dim"}>
                  {aiEnv?.sam2Ready ? "SAM 2 就绪" : "未探测/未就绪"}
                </span>
              </div>
              <div className="field">
                <label>目标素材批次</label>
                <select value={sam2BatchId} onChange={(e) => setSam2BatchId(e.target.value)}>
                  {project.batches.map((b) => (
                    <option key={b.id} value={b.id}>
                      {b.name} ({b.sourceType === "video" ? "连续视频" : "无序照片"})
                    </option>
                  ))}
                  <option value="__all__">全部批次（按批次内帧序）</option>
                </select>
              </div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={sam2ExcludeObj}
                  onChange={(e) => setSam2ExcludeObj(e.target.checked)}
                />
                排除所选对象（运动人物/车辆生成黑色忽略区域）
              </label>
              <div style={{ display: "flex", gap: 8 }}>
                <button
                  className="icon-btn"
                  style={{ flex: 1 }}
                  disabled={!!runningStage || currentPrompts.length === 0 || !aiEnv?.sam2Ready}
                  onClick={handleSam2PredictFrame}
                >
                  <Wand2 size={13} /> 单帧 SAM 2 预览 ({currentPrompts.length}点)
                </button>
                <button
                  className="mini-btn"
                  onClick={() =>
                    setPromptPointsByStem((prev) => ({ ...prev, [selectedStem]: [] }))
                  }
                >
                  <RotateCcw size={12} /> 清空点
                </button>
              </div>

              {selectedSam2Batch?.sourceType === "images" ? (
                <div style={{ fontSize: 11, color: "#fbbf24" }}>
                  无序照片批次首版支持逐图提示预览并「保存当前帧修正为新版本」，不视为连续视频传播。
                </div>
              ) : (
                <>
                  <div className="two-col">
                    <div className="field">
                      <label>起始帧序号（可选重算区间）</label>
                      <input
                        type="number"
                        value={sam2RangeStart}
                        onChange={(e) => setSam2RangeStart(e.target.value)}
                        placeholder="留空=全程"
                      />
                    </div>
                    <div className="field">
                      <label>结束帧序号（可选）</label>
                      <input
                        type="number"
                        value={sam2RangeEnd}
                        onChange={(e) => setSam2RangeEnd(e.target.value)}
                        placeholder="留空=全程"
                      />
                    </div>
                  </div>
                  {runningStage === "sam2" ? (
                    <button className="danger-btn full-width" onClick={onStopProcess}>
                      <Square size={14} /> 停止 SAM 2 传播
                    </button>
                  ) : (
                    <button
                      className="primary-btn full-width"
                      disabled={!!runningStage || !aiEnv?.sam2Ready}
                      onClick={handleSam2PropagateVideo}
                    >
                      <Play size={14} /> 按原视频帧序传播生成 Mask 集合
                    </button>
                  )}
                </>
              )}
            </section>
          </div>

          {/* Right column: Preview & Interactive Canvas Editor */}
          <div
            className="config-card"
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 10,
              minHeight: 0,
              minWidth: 0,
              overflow: "hidden",
            }}
          >
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", justifyContent: "space-between" }}>
              <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                <button
                  className={`mini-btn ${toolMode === "sam2_pos" ? "active-pill" : ""}`}
                  onClick={() => setToolMode("sam2_pos")}
                >
                  <MousePointer size={12} /> +前景对象点
                </button>
                <button
                  className={`mini-btn ${toolMode === "sam2_neg" ? "active-pill" : ""}`}
                  onClick={() => setToolMode("sam2_neg")}
                >
                  <Sparkles size={12} /> -背景排除点
                </button>
                <button
                  className={`mini-btn ${toolMode === "brush_ignore" ? "active-pill" : ""}`}
                  onClick={() => setToolMode("brush_ignore")}
                >
                  <Brush size={12} /> 画笔排除(黑)
                </button>
                <button
                  className={`mini-btn ${toolMode === "brush_keep" ? "active-pill" : ""}`}
                  onClick={() => setToolMode("brush_keep")}
                >
                  <Eraser size={12} /> 橡皮保留(白)
                </button>
                {(toolMode === "brush_ignore" || toolMode === "brush_keep") && (
                  <label style={{ fontSize: 11, display: "inline-flex", alignItems: "center", gap: 4 }}>
                    笔刷
                    <input
                      type="range"
                      min={4}
                      max={64}
                      value={brushRadius}
                      onChange={(e) => setBrushRadius(Number(e.target.value))}
                    />
                  </label>
                )}
              </div>

              <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                <label style={{ fontSize: 12, display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <input
                    type="checkbox"
                    checked={showOverlay}
                    onChange={(e) => setShowOverlay(e.target.checked)}
                  />
                  叠加红色遮罩
                </label>
                {activeMaskSet && (
                  <button
                    className="mini-btn"
                    onClick={handleTogglePolarity}
                    title="反相极性并生成新的 Mask 版本，保留旧版本及历史模型引用"
                  >
                    反相存为新版本 ({activeMaskSet.invertPolarity ? "当前已反相" : "当前标准"})
                  </button>
                )}
                <button
                  className={hasUnsavedCanvasEdit ? "primary-btn" : "mini-btn"}
                  disabled={!hasUnsavedCanvasEdit}
                  onClick={handleSaveCanvasEdit}
                >
                  <Save size={12} /> 保存当前帧修正为新版本
                </button>
              </div>
            </div>

            <div
              style={{
                flex: 1,
                minHeight: 0,
                minWidth: 0,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                background: "#090d14",
                borderRadius: 8,
                overflow: "hidden",
                position: "relative",
                padding: 8,
              }}
            >
              {currentGeoImg ? (
                <canvas
                  ref={displayCanvasRef}
                  onMouseDown={handleCanvasMouseDown}
                  onMouseMove={handleCanvasMouseMove}
                  onMouseUp={handleCanvasMouseUp}
                  onMouseLeave={handleCanvasMouseUp}
                  style={{
                    maxWidth: "100%",
                    maxHeight: "100%",
                    width: "auto",
                    height: "auto",
                    display: "block",
                    cursor:
                      toolMode === "sam2_pos" || toolMode === "sam2_neg" ? "crosshair" : "cell",
                  }}
                />
              ) : (
                <div className="empty-hint">请选择一个几何重建版本</div>
              )}
            </div>

            {/* Frame strip selector */}
            <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flexShrink: 0 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
                <button
                  className="mini-btn"
                  disabled={currentFrameIdx <= 0}
                  onClick={() => {
                    if (currentFrameIdx > 0) setSelectedStem(geoImages[currentFrameIdx - 1].datasetStem);
                  }}
                >
                  上一帧
                </button>
                <span style={{ fontSize: 11, color: "#94a3b8", minWidth: 56, textAlign: "center" }}>
                  {geoImages.length > 0 ? `${Math.max(1, currentFrameIdx + 1)} / ${geoImages.length}` : "0 / 0"}
                </span>
                <button
                  className="mini-btn"
                  disabled={currentFrameIdx < 0 || currentFrameIdx >= geoImages.length - 1}
                  onClick={() => {
                    if (currentFrameIdx >= 0 && currentFrameIdx < geoImages.length - 1) {
                      setSelectedStem(geoImages[currentFrameIdx + 1].datasetStem);
                    }
                  }}
                >
                  下一帧
                </button>
              </div>
              <div style={{ flex: 1, minWidth: 0, display: "flex", gap: 6, overflowX: "auto", paddingBottom: 4 }}>
                {geoImages.map((im, idx) => {
                  const entry = maskManifest?.entries.find((e) => e.datasetStem === im.datasetStem);
                  const hasM = Boolean(entry?.maskPath);
                  const isSel = im.datasetStem === selectedStem;
                  return (
                    <button
                      key={im.datasetStem}
                      className={`mini-btn ${isSel ? "active-pill" : ""}`}
                      style={{
                        flexShrink: 0,
                        borderColor: hasM ? "#22c55e" : "#475569",
                      }}
                      onClick={() => setSelectedStem(im.datasetStem)}
                      title={im.datasetFileName}
                    >
                      #{im.frameIndex ?? idx + 1}
                      {hasM ? " ✓" : ""}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

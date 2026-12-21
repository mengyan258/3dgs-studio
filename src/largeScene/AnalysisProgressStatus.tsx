type Count = { completed: number; total: number };
type BlockCount = Count & { block: number; blocks: number };

export type AnalysisProgress =
  | { stage: "readingGeometry" | "checkingProjection" | "splittingDataset" | "partitioning" | "preparingMaskReference" | "buildingPreview" | "restoringTrial" }
  | ({ stage: "preparingImages" } & Count)
  | ({ stage: "checkingBlockViews" | "writingBlockMasks" } & BlockCount);

function describe(progress: AnalysisProgress): string {
  switch (progress.stage) {
    case "readingGeometry": return "正在读取几何与相机观测";
    case "checkingProjection": return "正在检查相机投影";
    case "preparingImages": return progress.total > 0
      ? `核对图像与 Mask · 已处理 ${progress.completed} / ${progress.total} 张`
      : "正在读取图像与 Mask 清单";
    case "splittingDataset": return "正在划分训练图与验证图";
    case "partitioning": return "正在计算分块边界与共视选图";
    case "preparingMaskReference": return "正在读取遮罩预览参考";
    case "checkingBlockViews": return `第 ${progress.block} / ${progress.blocks} 块 · 已检查 ${progress.completed} / ${progress.total} 张候选图`;
    case "writingBlockMasks": return progress.total > 0
      ? `第 ${progress.block} / ${progress.blocks} 块 · 已保存 ${progress.completed} / ${progress.total} 张遮罩`
      : `第 ${progress.block} / ${progress.blocks} 块 · 正在汇总遮罩结果`;
    case "buildingPreview": return "正在生成分块预览";
    case "restoringTrial": return "正在核对已保存的试训与当前分块参数";
  }
}

export function AnalysisProgressStatus({ progress }: { progress: AnalysisProgress }) {
  const count = "total" in progress && progress.total > 0 ? progress : undefined;
  const label = describe(progress);
  return (
    <div className="ls-analysis-progress" role="status">
      <span>{label}</span>
      <progress max={count?.total} value={count?.completed} aria-label={label} />
    </div>
  );
}

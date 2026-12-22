import React from "react";
import { MetricPoint } from "../types";

interface LossChartProps {
  points: MetricPoint[];
}

export const LossChart: React.FC<LossChartProps> = ({ points }) => {
  const width = 340;
  const height = 130;
  const padL = 36;
  const padR = 12;
  const padT = 12;
  const padB = 22;

  const lossPoints = points.filter((p) => p.loss !== null && Number.isFinite(p.loss));
  const iterPoints = points.filter((p) => p.iterMs !== null && Number.isFinite(p.iterMs));

  const useLoss = lossPoints.length >= 2;
  const activePoints = useLoss ? lossPoints : iterPoints;

  if (activePoints.length < 2) {
    return (
      <div className="chart-empty">
        <span>训练开始后将在此绘制实时指标曲线</span>
      </div>
    );
  }

  const minStep = activePoints[0].step;
  const maxStep = Math.max(activePoints[activePoints.length - 1].step, minStep + 1);

  const values = activePoints.map((p) => (useLoss ? (p.loss as number) : (p.iterMs as number)));
  const minVal = Math.min(...values);
  const maxVal = Math.max(...values, minVal + 1e-5);

  const toX = (step: number) =>
    padL + ((step - minStep) / (maxStep - minStep)) * (width - padL - padR);
  const toY = (val: number) =>
    padT + (1 - (val - minVal) / (maxVal - minVal)) * (height - padT - padB);

  const pathData = activePoints
    .map(
      (p, idx) =>
        `${idx === 0 ? "M" : "L"} ${toX(p.step).toFixed(1)} ${toY(
          useLoss ? (p.loss as number) : (p.iterMs as number)
        ).toFixed(1)}`
    )
    .join(" ");

  const latestVal = values[values.length - 1];

  return (
    <div className="loss-chart-wrap">
      <div className="chart-header">
        <span>{useLoss ? "Loss 收敛曲线" : "单步耗时曲线 (ms)"}</span>
        <span className="chart-latest">
          最新: {useLoss ? latestVal.toFixed(5) : `${latestVal.toFixed(1)} ms`}
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="loss-svg">
        <line
          x1={padL}
          y1={padT}
          x2={padL}
          y2={height - padB}
          stroke="#334155"
          strokeWidth="1"
        />
        <line
          x1={padL}
          y1={height - padB}
          x2={width - padR}
          y2={height - padB}
          stroke="#334155"
          strokeWidth="1"
        />
        <text x={4} y={padT + 8} fill="#94a3b8" fontSize="9">
          {useLoss ? maxVal.toFixed(3) : maxVal.toFixed(0)}
        </text>
        <text x={4} y={height - padB} fill="#94a3b8" fontSize="9">
          {useLoss ? minVal.toFixed(3) : minVal.toFixed(0)}
        </text>
        <text x={padL} y={height - 6} fill="#94a3b8" fontSize="9">
          {minStep}
        </text>
        <text x={width - padR - 30} y={height - 6} fill="#94a3b8" fontSize="9">
          {maxStep}
        </text>
        <path
          d={pathData}
          fill="none"
          stroke="#38bdf8"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </div>
  );
};

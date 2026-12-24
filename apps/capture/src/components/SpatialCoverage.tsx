import type { LocalView } from "../types";

const colors = ["", "#ffffff", "#ffd15e", "#46efb7"];

function Trail({ view }: { view: LocalView }) {
  const here = view.position;
  if (!here || !view.forward) return null;
  const path = view.path.slice(-48);
  const span = Math.max(1, ...path.flatMap(([x, y]) => [Math.abs(x - here[0]), Math.abs(y - here[1])]));
  const scale = 32 / span;
  const [dx, dy] = view.forward;
  const angle = Math.atan2(dx, -dy) * 180 / Math.PI;
  const trace = path.map(([x, y]) => [(x - here[0]) * scale, (y - here[1]) * scale].join(","));
  return <svg viewBox="-50 -44 100 88" aria-label="相对机位轨迹，当前机位在中心">
    <circle r="30" fill="none" stroke="#ffffff25" strokeDasharray="2 3"/>
    <path d="M-46 0H46 M0 -42V42" stroke="#ffffff20"/>
    <polyline points={trace.join(" ")} fill="none" stroke="#76f0cf" strokeWidth="1.6" strokeLinejoin="round"/>
    {trace.map((pt, i) => <circle key={i} transform={`translate(${pt})`} r="1.7" fill="#98ffe5"/>)}
    {trace.length > 0 && <path d={`M${trace[trace.length - 1]} L0 0`} stroke="white" strokeDasharray="2 2"/>}
    {Math.hypot(dx, dy) > 0.12 && <g transform={`rotate(${angle})`}>
      <path d="M0 0 L-20 -25 Q0 -36 20 -25 Z" fill="#9bdcff40"/>
      <path d="M0 -9 L6 6 L0 3 L-6 6 Z" fill="#95daff" stroke="white" strokeWidth="1.2"/>
    </g>}
    <circle r="2" fill="#fff"/>
  </svg>;
}

export function SpatialCoverage({ view, aspect }: { view: LocalView; aspect?: number | null }) {
  const ratio = aspect && aspect > 0 ? aspect : 1;
  const w = Math.max(1, ratio) * 120;
  const h = Math.max(1, 1 / ratio) * 120;
  const label = view.state === "starting" ? "建立参照" : view.state === "baseline" ? "等待侧移"
    : view.state === "lost" ? "等待重新定位" : view.revisited ? "已匹配旧机位" : "相对轨迹";
  const edges = view.points.some(p => p[3]);
  return <>
    {view.points.length > 0 && <svg className="scan-features" viewBox={`0 0 ${w} ${h}`}
      preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <g transform={`translate(${(w - 119) / 2} ${(h - 119) / 2})`}>
        {view.points.map(([x, y, views, edge], i) =>
          <circle key={i} cx={x} cy={y} r={edge ? 0.91 : 0.65}
            fill={colors[views]} stroke={edge ? "#ff6556" : "#052418a0"} strokeWidth={edge ? 1.65 : 0.85}
            vectorEffect="non-scaling-stroke"/>)}
      </g>
    </svg>}
    <aside className="scan-local-map" aria-label="空间覆盖">
      <strong>{label}</strong>
      <Trail view={view}/>
      {view.state === "tracking" && <div className="scan-key">
        <span>待补</span><span>多角度</span>
        {edges && <small>可能有遮挡</small>}
      </div>}
    </aside>
  </>;
}

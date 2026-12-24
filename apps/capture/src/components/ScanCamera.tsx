import { useEffect, useState, type RefObject } from "react";
import { ArrowLeft, ChevronRight, Ellipsis, Pause, Play } from "lucide-react";
import type { CaptureRoutePlan, LiveGuidance, NextViewpointSuggestion, SceneKind } from "../types";
import { ScenePreview } from "./ScenePreview";
import { SpatialCoverage } from "./SpatialCoverage";
import { DepthOverlay } from "./DepthOverlay";

export const scenes = {
  object: { title: "物体", name: "环绕物体", note: "围着主体走一圈，再从高处和低处补拍", start: "让主体完整入镜，留一点背景", move: "围绕主体侧移，保持主体入镜" },
  indoor: { title: "空间", name: "室内空间", note: "从任意位置开始，绕过家具，换个角度拍到背面", start: "让近处家具和远处墙角同时入镜", move: "缓慢侧移，保留上一张画面里的细节" },
  large_scene: { title: "室外", name: "室外空间", note: "选定近景和远景，沿途换角度补拍遮挡处", start: "让近处地标和远处建筑同时入镜", move: "侧移到另一侧，保持同一地标入镜" },
  free: { title: "自由", name: "自由拍摄", note: "自己决定路线，自动保留清晰的新视角", start: "对准有纹理的区域，稳住手机", move: "缓慢移动，保留共同细节" },
  corridor: { title: "路线", name: "连续路线", note: "沿途斜向拍摄，转弯时保留同一处路标", start: "斜向取景，带上近处的路标", move: "向前错步移动，保留侧面参照" },
};

// The full route descriptions remain available on the project page.
const cues: Record<string, string> = {
  obj_mid_ring: "平视主体，保留周围一点背景",
  obj_high_link: "缓慢抬高手机，保留上一圈的边缘",
  obj_low_link: "降低手机，拍清底沿和支撑面",
  obj_detail: "慢慢靠近细节，保留周围轮廓",
  in_entry_ref: "让门框和远处家具同时入镜",
  in_perimeter: "沿墙移动，斜拍对面的墙角",
  in_doorway_link: "慢慢穿过门口，保留两侧参照",
  in_room_b: "进入下一房间，回拍门框和墙角",
  in_stairs_link: "在安全位置停稳，拍下扶手和平台",
  cor_outbound: "斜向前方取景，带上近处路标",
  cor_corner_link: "转弯前后，保持同一路标入镜",
  cor_return: "从另一侧返回，回拍沿途参照",
  cor_endpoint: "从终点折返，补拍侧面视角",
  ls_main_loop: "沿主路线走，保留共同的建筑轮廓",
  ls_facade: "沿外墙横移，交替从两侧斜拍",
  ls_corner_link: "让转角两侧的墙面同时入镜",
  ls_cross_zone: "回到交界处，从两侧拍同一地标",
};

export type ScanPhase = "ready" | "scanning" | "paused";

interface CameraProps {
  scene: SceneKind;
  finder: RefObject<HTMLDivElement>;
  simulator: boolean;
  ar: boolean;
  ready: boolean;
  busy: boolean;
  shutterBusy: boolean;
  storageBlocked: boolean;
  storageLow: boolean;
  notice: string | null;
  advice: LiveGuidance | null;
  count: number;
  pendingCount: number;
  plan: CaptureRoutePlan | null;
  step: NextViewpointSuggestion | null;
  canAdvance: boolean;
  phase: ScanPhase;
  locked: boolean;
  ghostEnabled: boolean;
  ghostSource: "last" | "link";
  hasPinnedLink: boolean;
  linkAnchorCount: number;
  onToggleGhost?: () => void;
  onToggleGhostSource?: () => void;
  onMarkLink?: () => void;
  onToggleLock?: () => void;
  onBack: () => void;
  onFinish: () => void;
  onAdvance: () => void;
  onResetReference: () => void;
  onToggleScan: () => void;
}

function instruction(p: CameraProps) {
  const scene = scenes[p.scene];
  if (p.storageBlocked) return "存储空间不足，请结束扫描";
  if (p.notice) return p.notice;
  if (!p.ready) return "正在连接相机…";
  if (p.phase === "paused") return "扫描已暂停";
  if (p.phase === "ready") return scene.start;
  if (p.advice?.kind === "moveForParallax") {
    const local = p.advice.localView;
    if (local?.state === "lost") return "定位暂时中断，回到上一处清晰参照";
    if (local?.suggestion) return local.suggestion;
    if (local) return "保持镜头朝向，侧移一小步后停稳";
    const { coverage, pitchDeg } = p.advice;
    const perimeter = p.step?.stepId === "in_perimeter" || p.step?.stepId === "ls_facade";
    if (perimeter && coverage?.length === 5 && pitchDeg != null && Math.abs(pitchDeg) <= 15
        && coverage[2].toString(2).replace(/0/g, "").length >= 6) {
      if (!(coverage[0] | coverage[1])) return "继续侧移，稍微抬起镜头拍到上沿";
      if (!(coverage[3] | coverage[4])) return "继续侧移，稍微压低镜头拍到墙脚";
    }
    return scene.move;
  }
  if (p.advice?.kind === "needFirstFrame") {
    if (p.advice.localView && !p.advice.autoTriggerShutter) return "稳住手机，拍下近景和远景";
    return p.advice.headline;
  }
  if (p.advice?.kind === "recoverOverlap") return "退回一点，找回上一视角";
  if (p.advice?.kind === "stabilize") return p.advice.headline;
  if (p.advice?.kind === "blocked" && !p.shutterBusy) return p.advice.headline;
  if (p.advice?.kind === "readyForCapture") return p.advice.autoTriggerShutter ? "正在保存新视角" : "保持当前视角，稍停片刻";
  if (!p.count && p.pendingCount > 0) return "首张正在校验";
  if (p.step?.stepId) return cues[p.step.stepId] ?? p.step.actionHint;
  return p.count ? scene.move : scene.start;
}

function ScanFeatures({ advice, ar }: { advice: LiveGuidance; ar: boolean }) {
  const points = advice.featurePoints ?? [];
  const rect = advice.featureRect;
  if (ar && !rect) return null;
  if (rect) {
    const [left, top, right, bottom] = rect;
    return <div className="scan-features" aria-hidden="true">
      {points.map(([x, y], i) => <i key={i} style={{
        left: `${(left + (right - left) * x) * 100}%`,
        top: `${(top + (bottom - top) * y) * 100}%`,
      }}/>)}
    </div>;
  }
  const aspect = advice.featureAspect;
  if (!aspect || !Number.isFinite(aspect)) return null;
  const width = Math.max(1, aspect);
  const height = Math.max(1, 1 / aspect);
  return <svg className="scan-features" viewBox={`0 0 ${width * 120} ${height * 120}`}
    preserveAspectRatio="xMidYMid slice" aria-hidden="true">
    {points.map(([x, y], i) => <circle key={i}
      cx={(x + (width - 1) / 2) * 120} cy={(y + (height - 1) / 2) * 120}
      r=".46" vectorEffect="non-scaling-stroke"/>)}
  </svg>;
}

const bands = ["仰拍", "斜上", "平视", "斜下", "俯拍"];

function DirectionPanel({ advice, compact }: { advice: LiveGuidance; compact: boolean }) {
  const { pitchDeg: pitch, rollDeg: roll, headingDeg: heading, coverage } = advice;
  if (pitch == null) return null;
  const band = pitch > 45 ? 0 : pitch > 15 ? 1 : pitch >= -15 ? 2 : pitch >= -45 ? 3 : 4;
  const sector = heading == null ? -1 : Math.round(heading / 15) % 24;
  return <aside className="scan-directions" aria-label="手机姿态与已保存朝向">
    <div className="scan-angle">
      {roll != null && <i style={{ transform: `rotate(${roll}deg)` }} data-level={Math.abs(roll) < 3}/>}
      {bands[band]} {Math.round(pitch)}°
    </div>
    {!compact && sector >= 0 && coverage?.length === 5 && <>
      <small>已拍朝向 · 每格 15°</small>
      {bands.map((label, row) => <div key={label} className="scan-band" data-active={row === band}>
        {label}
        <span>{Array.from({ length: 24 }, (_, i) => <i key={i}
          data-state={row === band && sector === i ? "current" : (coverage[row] & (1 << i)) ? "saved" : "empty"}/>)}</span>
      </div>)}
    </>}
  </aside>;
}

export function ScanCamera(p: CameraProps) {
  const [menu, setMenu] = useState(false);
  const [showFeatures, setShowFeatures] = useState<boolean | null>(null);
  const [aiming, setAiming] = useState(false);
  const features = showFeatures ?? (!p.ar && p.scene !== "free");
  useEffect(() => { if (!p.ar || p.phase !== "scanning") setAiming(false); }, [p.ar, p.phase]);
  const [seconds, setSeconds] = useState(0);
  const [savedPulse, setSavedPulse] = useState(false);
  const blocked = p.busy || p.shutterBusy;
  const scanning = p.phase === "scanning";
  const steps = p.plan?.steps.filter((s) => s.status !== "out_of_scope" && s.status !== "unreachable") ?? [];
  const current = steps.findIndex((s) => s.stepId === p.step?.stepId);
  const done = steps.filter((s) => s.status === "captured_pending_verify" || s.status === "verified_by_studio");
  const warning = Boolean(p.notice || p.storageBlocked || p.storageLow || p.advice?.kind === "recoverOverlap");
  const tracking = scanning && p.ready && !p.storageBlocked && !menu;
  const advice = p.advice;
  const space = !p.ar && (p.scene === "indoor" || p.scene === "large_scene");
  const spatial = space && features && tracking && !!advice?.localView;
  const locks = advice?.captureLocks;
  const lockedItems = locks && [
    locks.ae && "曝光", locks.awb && "白平衡", locks.focus && "对焦",
  ].filter(Boolean).join("、");
  const target = p.scene === "object" || (aiming && p.ar);
  const stepHint = p.step?.stepId && (p.step.stepId === "in_doorway_link"
    ? !p.canAdvance ? "先从房间内拍清门框和附近家具" : "穿门时保留两侧，进入后回拍门框"
    : cues[p.step.stepId] ?? p.step.actionHint);
  const time = `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;

  useEffect(() => {
    if (!scanning || !p.ready) return;
    const timer = window.setInterval(() => {
      if (!document.hidden) setSeconds((s) => s + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [scanning, p.ready]);

  useEffect(() => {
    if (p.count === 0) return;
    setSavedPulse(true);
    const timeout = window.setTimeout(() => setSavedPulse(false), 420);
    return () => window.clearTimeout(timeout);
  }, [p.count]);

  return <div className="scan-camera">
    <div className="cap-viewfinder" ref={p.finder}>
      {p.simulator && <ScenePreview scene={p.scene}/>}
    </div>
    <div className="scan-shade" aria-hidden="true"/>
    {space && <DepthOverlay sweep={spatial ? advice.localView?.sweep : undefined} aspect={advice?.featureAspect}/>}
    {space && tracking && features && advice?.localAvailable === false &&
      <aside className="scan-local-map">仅图像引导 · 无定位</aside>}
    {spatial && <SpatialCoverage view={advice.localView!} aspect={advice.featureAspect}/>}
    {tracking && features && advice && !spatial && <ScanFeatures advice={advice} ar={p.ar}/>}
    {tracking && advice && !aiming && <DirectionPanel advice={advice} compact={spatial || p.scene === "free" || (p.ar && p.scene === "object")}/>}
    {!menu && p.ready && p.phase !== "paused" && target && (
      <div className={`scan-target${savedPulse ? " aligned" : ""}`} aria-hidden="true">
        <i className="scan-center"/>
      </div>
    )}
    <header className="scan-top">
      <button className="scan-icon" aria-label="返回项目" disabled={blocked} onClick={p.onBack}>
        <ArrowLeft size={21}/>
      </button>
      <span className="scan-status" data-saved={savedPulse}>
        {scanning && <i/>}
        {p.phase === "ready" ? scenes[p.scene].name : `${time} · 已保存 ${p.count} 张`}
        {p.pendingCount > 0 && <small>校验中 {p.pendingCount}</small>}
        {p.simulator && " · 模拟"}
      </span>
      <button className="scan-icon" aria-label="更多扫描选项" aria-expanded={menu} onClick={() => setMenu((open) => !open)}>
        <Ellipsis size={23}/>
      </button>
    </header>
    <footer className="scan-bottom">
      {tracking && advice && stepHint && !aiming && !p.notice && <div className="scan-step">{stepHint}</div>}
      <div className="scan-cue" data-warning={warning} role="status">
        {aiming && p.ar ? "用中心圆圈瞄准门框或固定转角" : instruction(p)}
      </div>
      <div className="scan-actions">
        {aiming && p.ar ? <div className="scan-primary">
          <button className="scan-pill" onClick={() => setAiming(false)}>取消</button>
          <button className="scan-pill scan-main-action" disabled={!p.ready || blocked} onClick={() => {
            setAiming(false);
            p.onMarkLink?.();
          }}>标记此处</button>
        </div> : <>
        {steps.length > 0 && <button className="scan-route"
          aria-label={p.canAdvance ? "本段完成，进入下一段" : `采集路线，已标记 ${done.length} 段，共 ${steps.length} 段`}
          onClick={() => p.canAdvance && !blocked ? p.onAdvance() : setMenu(true)}>
          {steps.length > 8 ? <span>{done.length} / {steps.length}</span> : steps.map((s, index) => <i key={s.stepId} data-state={done.includes(s) ? "done" : index === current ? "current" : "pending"}/>)}
          {p.canAdvance && current >= 0 && <ChevronRight size={14}/>}
        </button>}
        <div className="scan-primary">
          {p.phase !== "ready" && <button className="scan-pill" disabled={blocked} onClick={p.onFinish}>完成</button>}
          <button className="scan-pill scan-main-action" disabled={!p.ready || p.busy || (!scanning && (p.storageBlocked || p.shutterBusy))}
            onClick={p.onToggleScan}>
            {scanning ? <Pause size={16}/> : <Play size={16}/>}
            {scanning ? "暂停" : p.phase === "paused" ? "继续" : "开始扫描"}
          </button>
        </div>
        </>}
      </div>
    </footer>
    {menu && <>
      <button className="scan-dismiss" aria-label="关闭扫描选项" onClick={() => setMenu(false)}/>
      <section className="scan-menu" aria-label="扫描选项">
        {p.step && <small>{p.step.label}</small>}
        {p.step?.stepId && <button disabled={!p.canAdvance || blocked} onClick={() => {
          setMenu(false);
          p.onAdvance();
        }}>本段完成，进入下一段 <ChevronRight size={16}/></button>}
        <button aria-pressed={features} onClick={() => setShowFeatures(!features)}>
          {space ? "空间覆盖与轨迹" : "图像特征点"} <span>{features ? "开" : "关"}</span>
        </button>
        {space && features && <small>白点为单视角，黄点为两个角度，绿点为至少三个角度，红圈提示可能的遮挡边缘。空白处仍需检查。轨迹仅供参考，暂停后重新定位。</small>}
        {p.count > 0 && <button disabled={blocked || p.pendingCount > 0} onClick={() => {
          setMenu(false);
          p.onResetReference();
        }}>重新建立参照</button>}
        {p.onToggleLock && p.locked && lockedItems && <small>
          已锁定{lockedItems}{locks?.fast && " · 快门目标 ≤ 1/125 秒"}
        </small>}
        {p.onToggleLock && <button disabled={!p.ready || blocked} onClick={p.onToggleLock}>{p.locked ? "恢复自动相机参数" : "锁定相机参数"}</button>}
        {p.onMarkLink && <button disabled={!p.ready || blocked || (!p.ar && !p.count) || (p.ar && !scanning)} onClick={() => {
          setMenu(false);
          if (p.ar) setAiming(true);
          else p.onMarkLink?.();
        }}>
          {p.ar ? `标记空间锚点${p.linkAnchorCount ? `（${p.linkAnchorCount}）` : ""}` : p.hasPinnedLink ? "更新连接点" : "标记连接点"}
        </button>}
        {p.onToggleGhost && <button disabled={!p.ready || !p.count} aria-pressed={p.ghostEnabled} onClick={p.onToggleGhost}>参考残影 <span>{p.ghostEnabled ? "开" : "关"}</span></button>}
        {p.onToggleGhostSource && <button onClick={p.onToggleGhostSource}>{p.ghostSource === "link" ? "显示上一个视角" : "显示连接点"}</button>}
      </section>
    </>}
  </div>;
}

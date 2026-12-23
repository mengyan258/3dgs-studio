import type { ReactNode, RefObject } from "react";
import {
  ArrowLeft, ArrowLeftRight, Camera, Check, ChevronRight, Focus, Hand, Lock, ScanLine,
  TriangleAlert, Unlock, Zap,
} from "lucide-react";
import type { CaptureRoutePlan, LiveGuidance, NextViewpointSuggestion, SceneKind } from "../types";
import { ScenePreview } from "./ScenePreview";

export const scenes = {
  object: { title: "物体", name: "环绕物体", note: "围着主体走一圈，再从高处和低处补拍", start: "让主体完整入镜，留一点背景", move: "围绕主体侧移，保持主体入镜" },
  indoor: { title: "空间", name: "室内空间", note: "从入口沿墙移动，穿门时保留两侧画面", start: "对准门框和房间里的固定物", move: "沿墙侧移，保留上一张的墙角" },
  large_scene: { title: "建筑", name: "建筑外景", note: "沿外墙横移，在转角处同时拍到两面墙", start: "让建筑轮廓和地面同时入镜", move: "沿立面横移，保留相邻窗框" },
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

interface CameraProps {
  scene: SceneKind;
  finder: RefObject<HTMLDivElement>;
  simulator: boolean;
  ar: boolean;
  ready: boolean;
  busy: boolean;
  storageBlocked: boolean;
  storageLow: boolean;
  notice: string | null;
  advice: LiveGuidance | null;
  count: number;
  plan: CaptureRoutePlan | null;
  step: NextViewpointSuggestion | null;
  canAdvance: boolean;
  auto: boolean;
  locked: boolean;
  thumbnail?: ReactNode;
  onToggleAuto?: () => void;
  onToggleLock?: () => void;
  onBack: () => void;
  onShoot: () => void;
  onFinish: () => void;
  onAdvance: () => void;
}

function instruction(p: CameraProps) {
  const scene = scenes[p.scene];
  if (p.storageBlocked) return "空间不足，请结束拍摄并备份";
  if (p.notice) return p.notice;
  if (!p.ready) return "正在连接相机…";
  if (p.busy) return "请稍候…";
  const a = p.advice;
  if (a?.kind === "blocked" || a?.kind === "stabilize") return a.headline;
  if (a?.kind === "recoverOverlap") return "退回一点，找回上张照片里的参照";
  if (a?.kind === "readyForCapture") return p.auto ? "稳住，即将自动拍摄" : "视角合适，按下快门";
  if (p.step?.stepId && !p.canAdvance) return cues[p.step.stepId] ?? p.step.actionHint;
  if (!p.count) return scene.start;
  if (a?.kind === "moveForParallax") return a.headline;
  return scene.move;
}

export function ScanCamera(p: CameraProps) {
  const { ready, busy, step, advice, count } = p;
  const steps = p.plan?.steps.filter(s => s.status !== "out_of_scope" && s.status !== "unreachable");
  const warning = p.notice || p.storageBlocked || advice?.kind === "blocked" || advice?.kind === "recoverOverlap";
  const Icon = warning ? TriangleAlert : advice?.kind === "stabilize" ? Hand :
    advice?.kind === "moveForParallax" ? ArrowLeftRight : Focus;
  return <div className="shoot">
    <header className="shoot-top">
      <div className="shoot-top-left">
        <button className="cap-icon-btn" aria-label="返回项目" disabled={busy} onClick={p.onBack}>
          <ArrowLeft size={20}/>
        </button>
        <div className="shot-count"><Camera size={17}/><b>{count}</b>
          {count > 0 && <Check key={count} size={16}/>}
        </div>
      </div>
      <strong>{scenes[p.scene].title}扫描{p.ar && " · AR"}</strong>
      {p.onToggleLock ? <button className="cap-icon-btn" disabled={!ready || busy}
        aria-label={p.locked ? "解锁曝光和白平衡" : "锁定曝光和白平衡"}
        aria-pressed={p.locked} onClick={p.onToggleLock}>
        {p.locked ? <Lock size={18}/> : <Unlock size={18}/>}
      </button> : <span/>}
    </header>
    <div className="cap-viewfinder" ref={p.finder}>
      {p.simulator && <><ScenePreview scene={p.scene}/><small>模拟取景</small></>}
    </div>
    <div className="shoot-hud">
      {!!steps?.length && <div className="shoot-steps" aria-label="拍摄路线">
        {steps.map(s => <i key={s.stepId} title={s.label} className={
          s.stepId === step?.stepId ? "current" :
          ["captured_pending_verify","verified_by_studio"].includes(s.status) ? "done" : ""
        }/>)}
      </div>}
      <div className="shoot-route">
        <span>{p.storageLow ? "可用空间偏低" : advice?.autoDegradedReason || step?.label || scenes[p.scene].name}</span>
        {step?.stepId && <button disabled={!p.canAdvance || busy || !ready} onClick={p.onAdvance}>
          本段拍完 <ChevronRight size={15}/>
        </button>}
      </div>
      <div className={warning ? "shoot-hint warn-text" : "shoot-hint"} role="status">
        <Icon size={20}/><span>{instruction(p)}</span>
      </div>
      <div className="shoot-controls">
        <button className="shoot-mode" disabled={!p.onToggleAuto || !ready || busy}
          aria-label={!p.onToggleAuto ? "仅支持手动拍照" : p.auto ? "切换手动模式" : "开启智能扫描"} aria-pressed={p.auto}
          onClick={p.onToggleAuto}>
          {p.auto ? <Zap size={20}/> : <Hand size={20}/>}
          {p.auto ? "自动" : "手动"}
        </button>
        <button className="shutter" aria-label="手动拍照"
          disabled={!ready || busy || p.storageBlocked} onClick={p.onShoot}>
          <span>{p.auto && <ScanLine size={29}/>}</span>
        </button>
        <button className="shoot-end" aria-label="完成" disabled={busy} onClick={p.onFinish}>
          {p.thumbnail || <Check size={22}/>}完成
        </button>
      </div>
    </div>
  </div>;
}

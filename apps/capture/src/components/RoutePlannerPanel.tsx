import { Box, Building2, Route, Armchair } from "lucide-react";
import { useEffect, useState } from "react";
import { CapturePlatformBridge } from "../platform/captureBridge";
import {
  CaptureRoutePlan,
  LeaveAreaChecklist,
  NextViewpointSuggestion,
  RouteItemStatus,
  SceneKind,
} from "../types";

interface RoutePlannerPanelProps {
  bridge: CapturePlatformBridge;
  projectId: string;
  onNotice: (msg: string) => void;
  onNextViewpoint?: (next: NextViewpointSuggestion | null) => void;
}

export const SCENE_OPTIONS = [
  { value: "object", label: "物体", icon: Box },
  { value: "indoor", label: "空间", icon: Armchair },
  { value: "large_scene", label: "建筑", icon: Building2 },
  { value: "corridor", label: "路线", icon: Route },
] as const;

const STATUS_LABELS: Record<RouteItemStatus, string> = {
  pending: "待拍",
  walked: "已走过",
  captured_pending_verify: "已拍待确认",
  verified_by_studio: "已重建确认",
  weak: "连接薄弱",
  out_of_scope: "范围外",
  unreachable: "不可到达",
};

export function RoutePlannerPanel({
  bridge,
  projectId,
  onNotice,
  onNextViewpoint,
}: RoutePlannerPanelProps) {
  const [plan, setPlan] = useState<CaptureRoutePlan | null>(null);
  const [next, setNext] = useState<NextViewpointSuggestion | null>(null);
  const [checklist, setChecklist] = useState<LeaveAreaChecklist | null>(null);
  const [showChecklist, setShowChecklist] = useState(false);

  const refresh = async (sceneKind?: SceneKind) => {
    if (!bridge.getRoutePlan || !bridge.getNextViewpoint || !bridge.getLeaveAreaChecklist) return;
    try {
      const p = await bridge.getRoutePlan(projectId, sceneKind);
      const n = await bridge.getNextViewpoint(projectId);
      const c = await bridge.getLeaveAreaChecklist(projectId);
      setPlan(p);
      setNext(n);
      setChecklist(c);
      onNextViewpoint?.(n);
    } catch (err) {
      onNotice(`加载路线计划失败：${String(err)}`);
    }
  };

  useEffect(() => {
    void refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  if (!bridge.getRoutePlan) {
    return null;
  }

  const handleSetStatus = async (stepId: string, status: RouteItemStatus, skipReason?: string) => {
    if (!bridge.updateRouteStep || !bridge.getNextViewpoint || !bridge.getLeaveAreaChecklist) return;
    try {
      const updated = await bridge.updateRouteStep(
        projectId,
        stepId,
        status,
        null,
        skipReason ?? null,
        null
      );
      const n = await bridge.getNextViewpoint(projectId);
      const c = await bridge.getLeaveAreaChecklist(projectId);
      setPlan(updated);
      setNext(n);
      setChecklist(c);
      onNextViewpoint?.(n);
    } catch (err) {
      onNotice(`更新路线状态失败：${String(err)}`);
    }
  };

  const handleTogglePause = async () => {
    if (!plan || !bridge.setRoutePaused || !bridge.getNextViewpoint) return;
    try {
      const updated = await bridge.setRoutePaused(projectId, !plan.paused);
      const n = await bridge.getNextViewpoint(projectId);
      setPlan(updated);
      setNext(n);
      onNextViewpoint?.(n);
    } catch (err) {
      onNotice(`切换暂停状态失败：${String(err)}`);
    }
  };

  return (
    <div className="cap-stack route-planner">
      <div className="cap-row">
        {plan && <button className="cap-secondary" onClick={() => void handleTogglePause()}>
          {plan.paused ? "恢复路线" : "暂停路线"}
        </button>}
        <button className="cap-secondary" onClick={() => setShowChecklist(v => !v)}>
          {showChecklist ? "收起清单" : "离场检查"}
        </button>
      </div>
      <label className="cap-row">拍摄场景
        <select value={plan?.sceneKind} disabled={!plan} onChange={e => {
          if (confirm("更换场景会重置这条路线的进度，保留已拍照片。继续吗？")) {
            void refresh(e.target.value as SceneKind);
          }
        }}>
          {SCENE_OPTIONS.map(opt => <option key={opt.value} value={opt.value}>{opt.label}</option>)}
        </select>
      </label>
      {next && <div className="cap-banner info">
        <strong>{next.label}</strong><div>{next.actionHint}</div>
      </div>}
      {plan?.steps.map((step, index) => (
        <details key={step.stepId}>
          <summary>{index + 1}. {step.label} · {STATUS_LABELS[step.status]}</summary>
          <p className="cap-muted">{step.actionHint}</p>
          <div className="cap-row">
            {(["pending","walked","captured_pending_verify","weak","out_of_scope","unreachable"] as const)
              .map(status => <button key={status} className="cap-secondary"
                disabled={step.status === status} onClick={() => void handleSetStatus(step.stepId, status,
                  status === "out_of_scope" || status === "unreachable" ? STATUS_LABELS[status] : undefined
                )}>{STATUS_LABELS[status]}</button>)}
          </div>
        </details>
      ))}
      {showChecklist && checklist && <div>
        <strong>已拍 {checklist.capturedPendingVerifyCount} 段待确认 · 已验证 {checklist.verifiedByStudioCount} 段</strong>
        <p className="cap-muted">{checklist.coverageDisclaimer}</p>
        <ul className="cap-review-list">
          {checklist.items.map(item => <li key={item.id}>
            <strong>{item.title}</strong><small>{item.detail}</small>
          </li>)}
        </ul>
        {!checklist.items.length && "没有待处理的提醒"}
      </div>}
    </div>
  );
}

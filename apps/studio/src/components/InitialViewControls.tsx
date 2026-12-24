import React from "react";
import { Camera, RotateCcw, Trash2 } from "lucide-react";
import type * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import { ModelInitialViewController } from "../utils/useModelInitialView";

export const InitialViewControls: React.FC<{
  controller: ModelInitialViewController;
  viewerRef: React.RefObject<GaussianSplats3D.Viewer | null>;
  disabled: boolean;
  onReturn?: () => void;
}> = ({ controller, viewerRef, disabled, onReturn }) => (
  <>
    <button
      className="icon-btn"
      disabled={disabled || !controller.ready || controller.busy}
      onClick={() => void controller.saveInitialView(viewerRef.current)}
      title="将当前位置和朝向保存为此模型的默认打开视角"
    >
      <Camera size={14} /> 设为初始视角
    </button>
    <button
      className="icon-btn"
      disabled={disabled || !controller.initialView || controller.busy}
      onClick={() => { controller.returnToInitialView(viewerRef.current); onReturn?.(); }}
    >
      <RotateCcw size={14} /> 回到初始视角
    </button>
    <button
      className="icon-btn"
      disabled={disabled || !controller.initialView || controller.busy}
      onClick={() => void controller.clearInitialView()}
      title="清除已保存的初始视角，下次加载恢复全景取景"
    >
      <Trash2 size={14} /> 清除初始视角
    </button>
    <span role="status" style={{ fontSize: 12 }}>
      {controller.busy ? "正在保存视角…" : controller.notice || (controller.initialView ? "已设置初始视角" : "")}
    </span>
  </>
);

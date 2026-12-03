import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import type * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import { ModelInitialView } from "../types";
import { captureModelInitialView, CoordMode, restoreModelInitialView } from "./splatViewerUtils";

interface ViewSettings {
  key: string;
  initialView: ModelInitialView | null;
  coordMode: CoordMode;
  flipX180: boolean;
}

export function useModelInitialView(
  projectDir: string,
  modelPath: string,
  onSystemLog: (message: string) => void
) {
  const key = JSON.stringify([projectDir, modelPath]);
  const [settings, setSettings] = useState<ViewSettings | null>(null);
  const [pendingKey, setPendingKey] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ key: string; message: string } | null>(null);
  const currentKeyRef = useRef(key);
  currentKeyRef.current = key;
  const current = settings?.key === key ? settings : null;
  const initialView = current?.initialView ?? null;
  const initialViewRef = useRef(initialView);
  initialViewRef.current = initialView;

  useEffect(() => {
    let cancelled = false;
    const finish = (view: ModelInitialView | null) => {
      if (cancelled) return;
      setSettings({
        key,
        initialView: view,
        coordMode: view?.coordMode ?? "y-down",
        flipX180: view?.flipX180 ?? false,
      });
    };
    if (!modelPath) {
      finish(null);
    } else {
      invoke<ModelInitialView | null>("get_model_initial_view_cmd", { projectDir, modelPath })
        .then(finish)
        .catch((err) => {
          if (cancelled) return;
          finish(null);
          setNotice({ key, message: "读取初始视角失败，暂用全景视角" });
          onSystemLog(`[View] 读取初始视角失败: ${String(err)}`);
        });
    }
    return () => { cancelled = true; };
  }, [key, projectDir, modelPath, onSystemLog]);

  const report = (message: string) => {
    if (currentKeyRef.current === key) setNotice({ key, message });
    onSystemLog(`[View] ${message}`);
  };

  const saveInitialView = async (viewer: GaussianSplats3D.Viewer | null) => {
    if (!current || !modelPath || pendingKey === key) return;
    const view = captureModelInitialView(viewer, current.coordMode, current.flipX180);
    if (!view) {
      report("请等待模型加载完成后再设置初始视角");
      return;
    }
    setPendingKey(key);
    try {
      await invoke("save_model_initial_view_cmd", { projectDir, modelPath, view });
      if (currentKeyRef.current === key) {
        setSettings((prev) => prev?.key === key ? { ...prev, initialView: view } : prev);
      }
      report("已保存初始视角，下次加载此模型时自动恢复");
    } catch (err) {
      report(`保存初始视角失败: ${String(err)}`);
    } finally {
      setPendingKey((prev) => prev === key ? null : prev);
    }
  };

  const clearInitialView = async () => {
    if (!initialView || pendingKey === key) return;
    setPendingKey(key);
    try {
      await invoke("save_model_initial_view_cmd", { projectDir, modelPath, view: null });
      if (currentKeyRef.current === key) {
        setSettings((prev) => prev?.key === key ? { ...prev, initialView: null } : prev);
      }
      report("已清除初始视角，下次加载此模型时显示全景");
    } catch (err) {
      report(`清除初始视角失败: ${String(err)}`);
    } finally {
      setPendingKey((prev) => prev === key ? null : prev);
    }
  };

  const returnToInitialView = (viewer: GaussianSplats3D.Viewer | null) => {
    if (!current || !initialView) return;
    if (current.coordMode !== initialView.coordMode || current.flipX180 !== initialView.flipX180) {
      // Rebuild the viewer with the saved scene orientation before restoring its camera.
      setSettings({ ...current, coordMode: initialView.coordMode, flipX180: initialView.flipX180 });
    } else {
      restoreModelInitialView(viewer, initialView);
    }
  };

  return {
    ready: !modelPath || current !== null,
    busy: pendingKey === key,
    initialView,
    initialViewRef,
    coordMode: current?.coordMode ?? "y-down",
    flipX180: current?.flipX180 ?? false,
    setCoordMode: (coordMode: CoordMode) => {
      setSettings((prev) => prev?.key === key ? { ...prev, coordMode } : prev);
    },
    setFlipX180: (update: (previous: boolean) => boolean) => {
      setSettings((prev) => prev?.key === key ? { ...prev, flipX180: update(prev.flipX180) } : prev);
    },
    notice: notice?.key === key ? notice.message : "",
    saveInitialView,
    clearInitialView,
    returnToInitialView,
  };
}

export type ModelInitialViewController = ReturnType<typeof useModelInitialView>;

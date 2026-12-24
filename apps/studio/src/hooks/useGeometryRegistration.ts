import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { GeometryRegistrationReport, RegistrationStatus } from "../types";

export const registrationLabels: Record<RegistrationStatus, string> = {
  registered: "主模型已注册",
  other_model: "仅在其他子模型",
  unregistered: "未注册",
  not_extracted: "未提取特征",
  not_in_run: "未参与此版本",
};

export function useGeometryRegistration(projectDir: string, runId: string) {
  const key = `${projectDir}\n${runId}`;
  const [result, setResult] = useState<{
    key: string; report: GeometryRegistrationReport | null; error: string | null;
  } | null>(null);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    let cancelled = false;
    setResult(null);
    if (runId) {
      invoke<GeometryRegistrationReport>("get_geometry_registration_report", { projectDir, runId })
        .then((report) => { if (!cancelled) setResult({ key, report, error: null }); })
        .catch((error) => { if (!cancelled) setResult({ key, report: null, error: String(error) }); });
    }
    return () => { cancelled = true; };
  }, [projectDir, runId, retry]);
  const current = result?.key === key ? result : null;
  return {
    report: current?.report ?? null,
    error: current?.error ?? null,
    loading: !!runId && !current,
    reload: () => setRetry((value) => value + 1),
  };
}

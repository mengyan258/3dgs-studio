import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { getVersion } from "@tauri-apps/api/app";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { openUrl } from "@tauri-apps/plugin-opener";
import { CircleArrowUp } from "lucide-react";

const RELEASES_URL = "https://github.com/mengyan258/3dgs-studio/releases";

type UpdateStatus =
  | { status: "noRelease" | "current" }
  | { status: "available"; version: string; releaseUrl: string; canInstall: boolean };

export function AppVersion({ busy }: { busy: boolean }) {
  const [version, setVersion] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  const [checking, setChecking] = useState(false);
  const [installing, setInstalling] = useState(false);
  const [result, setResult] = useState<UpdateStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const checkInFlight = useRef(false);
  const trigger = useRef<HTMLButtonElement>(null);

  const check = useCallback(async () => {
    if (checkInFlight.current) return;
    checkInFlight.current = true;
    setChecking(true);
    setError(null);
    try {
      setResult(await invoke<UpdateStatus>("check_app_update"));
    } catch (err) {
      setError(String(err));
    } finally {
      checkInFlight.current = false;
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    if (!isTauri()) return;
    void getVersion().then(setVersion).catch(() => {});
    const timer = window.setTimeout(() => void check(), 1000);
    return () => window.clearTimeout(timer);
  }, [check]);

  const close = useCallback(() => {
    if (installing) return;
    setOpen(false);
    trigger.current?.focus();
  }, [installing]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") close();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [close, open]);

  if (!isTauri()) return null;
  const available = result?.status === "available" ? result : null;

  const install = async () => {
    if (!available?.canInstall || busy || checking || installing) return;
    setError(null);
    setInstalling(true);
    try {
      await invoke("install_app_update", { version: available.version });
    } catch (err) {
      setError(String(err));
    } finally {
      setInstalling(false);
    }
  };

  const openRelease = () => {
    void openUrl(available?.releaseUrl ?? RELEASES_URL).catch((err: unknown) => setError(String(err)));
  };

  let status = "点击检查更新，查询 GitHub 上的最新正式版。";
  if (installing) status = "正在下载并安装更新，完成后应用会重启。";
  else if (checking) status = "正在检查 GitHub Releases…";
  else if (available) status = `发现新版本 v${available.version}`;
  else if (result?.status === "current") status = "当前没有可用更新。";
  else if (result?.status === "noRelease") status = "GitHub 上暂无公开的正式版。";

  return (
    <>
      {version && <span className="app-version-label" title="当前应用版本">v{version}</span>}
      <button
        ref={trigger}
        type="button"
        className={`icon-btn app-update-btn${available ? " has-update" : ""}`}
        aria-haspopup="dialog"
        onClick={() => {
          setOpen(true);
          if (!available) void check();
        }}
      >
        <CircleArrowUp size={15} aria-hidden="true" />
        <span>{available ? `发现新版 v${available.version}` : "检查更新"}</span>
      </button>
      {open && createPortal(
        <div className="modal-backdrop app-version-backdrop" onClick={close}>
          <section className="modal-card app-version-dialog" role="dialog" aria-modal="true"
            aria-labelledby="app-version-heading" onClick={(event) => event.stopPropagation()}>
            <header className="modal-header">
              <h3 id="app-version-heading">软件更新</h3>
              <button type="button" className="mini-btn" onClick={close} disabled={installing} autoFocus>关闭</button>
            </header>
            <p className="modal-desc">当前版本 {version ? `v${version}` : "无法读取"}</p>
            <div role="status">{status}</div>
            {available?.canInstall && busy && <p className="modal-desc">任务结束后可以安装更新。</p>}
            {error && <p className="modal-desc app-version-error" role="alert">{error}</p>}
            <div className="app-version-actions">
              <button type="button" className="icon-btn" disabled={checking || installing} onClick={() => void check()}>
                检查更新
              </button>
              <button type="button" className="icon-btn" disabled={installing} onClick={openRelease}>
                {available ? "前往 GitHub 下载" : "GitHub Releases"}
              </button>
              {available?.canInstall && (
                <button type="button" className="primary-btn" disabled={busy || checking || installing}
                  onClick={() => void install()}>
                  安装并重启
                </button>
              )}
            </div>
          </section>
        </div>,
        document.body,
      )}
    </>
  );
}

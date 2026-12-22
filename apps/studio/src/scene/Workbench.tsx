import { useCallback, useEffect, useRef, useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { open, save } from "@tauri-apps/plugin-dialog";
import { ModelLibrary } from "../library/ModelLibrary";
import { ProcessLogPayload, ProjectDetail, StudioProjectSummary } from "../types";
import { AppRoute } from "../utils/hashRouter";
import { formatBytes } from "../utils/splatViewerUtils";
import { SceneCanvas } from "./SceneCanvas";
import { PLY_FILTER, SCENE_FILTER, SceneEditor } from "./SceneEditor";
import { SceneExportDialog } from "./SceneExportDialog";
import {
  addSources, Camera, ModelAsset, newNode, newScene, OpenedScene, patchNode, PreviewModel,
  SceneDocument, SceneEntry, SceneSource,
} from "./types";

interface Session {
  document: SceneDocument;
  path: string | null;
  fingerprint: string | null;
  saved: string | null;
  past: SceneDocument[];
  future: SceneDocument[];
  camera: { current: Camera | null };
  cameraVersion: number;
  savedCameraVersion: number;
}

function startSession(document: SceneDocument, opened?: OpenedScene): Session {
  return {
    document, path: opened?.path ?? null, fingerprint: opened?.fingerprint ?? null,
    saved: opened || !document.nodes.length ? JSON.stringify(document) : null,
    past: [], future: [], camera: { current: document.camera }, cameraVersion: 0, savedCameraVersion: 0,
  };
}

const samePath = (a: string, b: string) => {
  const standard = (path: string) => path.replace(/^\\\\\?\\UNC\\/i, "\\\\").replace(/^\\\\\?\\/, "");
  const normalizedA = standard(a);
  const normalizedB = standard(b);
  return /^[a-z]:\\|^\\\\/i.test(normalizedA)
    ? normalizedA.toLowerCase() === normalizedB.toLowerCase() : normalizedA === normalizedB;
};

function ModelPreview({
  path, port, temporary, hasActiveScene, onRegister, onCreateScene, onAddToScene, onClose,
}: {
  path: string;
  port: number | null;
  temporary?: boolean;
  hasActiveScene?: boolean;
  onRegister?: () => void;
  onCreateScene?: () => void;
  onAddToScene?: () => void;
  onClose: () => void;
}) {
  const [preview, setPreview] = useState<PreviewModel | null>(null);
  const [error, setError] = useState("");
  const camera = useRef<Camera | null>(null);
  useEffect(() => {
    let current = true;
    invoke<PreviewModel>("preview_library_model", { path }).then((model) => {
      if (current) setPreview(model);
    }, (err: unknown) => { if (current) setError(String(err)); });
    return () => { current = false; };
  }, [path]);
  return <div className="modal-backdrop workbench-overlay" onClick={onClose}>
    <section className="modal-card workbench-dialog workbench-preview" role="dialog" aria-modal="true" aria-labelledby="library-preview-title" onClick={(event) => event.stopPropagation()}>
      <header className="modal-header">
        <h3 id="library-preview-title">{path.split(/[\\/]/).pop()}{temporary ? "（临时预览）" : ""}</h3>
        <div className="workbench-actions">
          {temporary && preview && onRegister && <button className="mini-btn" onClick={onRegister}>登记到模型库</button>}
          {temporary && preview && hasActiveScene && onAddToScene && <button className="mini-btn" onClick={onAddToScene}>加入当前场景</button>}
          {temporary && preview && onCreateScene && <button className="primary-btn" onClick={onCreateScene}>用此模型新建场景</button>}
          <button className="mini-btn" onClick={onClose} autoFocus>关闭</button>
        </div>
      </header>
      {preview && port ? <SceneCanvas port={port} objects={[{
        node: { ...newNode({ revisionId: "preview", name: "预览" } as SceneSource), id: "preview", locked: true },
        preview,
      }]} selected={null} tool="select" space="world" pivot="center" showGrid={false} camera={camera} focus={null}
      onSelect={() => {}} onCameraChange={() => {}} onTransform={() => {}} />
        : <div className="scene-workbench-empty" role={error ? "alert" : "status"}>{error || "正在读取模型…"}</div>}
    </section>
  </div>;
}

interface Props {
  route: AppRoute;
  navigate: (route: AppRoute) => void;
  port: number | null;
  projects: StudioProjectSummary[];
  running: boolean;
  runningStage: string | null;
  statusText: string;
  logs: ProcessLogPayload[];
  requestedModel: { paths: string[]; mode: "library" | "add" | "new" } | null;
  projectRevision: number;
  onModelRequestHandled: () => void;
  onOpenProject: (project: ProjectDetail, mode?: "scene" | "process" | "export", plyPath?: string) => void;
  onActiveScene: (id: string | null) => void;
  onCreateProject: () => void;
}

export function Workbench(props: Props) {
  const { route, navigate } = props;
  const [session, setSession] = useState<Session | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [assets, setAssets] = useState<ModelAsset[]>([]);
  const [scenes, setScenes] = useState<SceneEntry[]>([]);
  const [selection, setSelection] = useState<string[]>([]);
  const [replacing, setReplacing] = useState<string | null>(null);
  const [libraryProject, setLibraryProject] = useState<string | null>(null);
  const [libraryLoading, setLibraryLoading] = useState(false);
  const [busy, setBusy] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [confirmExit, setConfirmExit] = useState<((choice: "save" | "discard" | "cancel") => void) | null>(null);
  const [closePrompt, setClosePrompt] = useState(false);
  const [previewState, setPreviewState] = useState<{ path: string; temporary?: boolean } | null>(null);
  const [preflight, setPreflight] = useState<{ ids: string[]; refIndex: number } | null>(null);
  const [exporting, setExporting] = useState<Session | null>(null);
  const [recentFilter, setRecentFilter] = useState<"all" | "project" | "scene">("all");
  const [recent, setRecent] = useState<string | null>(null);
  const openMenuRef = useRef<HTMLDetailsElement>(null);
  const [dismissedRecent, setDismissedRecent] = useState<string[]>(() => {
    try {
      const stored: unknown = JSON.parse(localStorage.getItem("studio.dismissedRecents") ?? "[]");
      return Array.isArray(stored) ? stored.filter((item): item is string => typeof item === "string") : [];
    } catch {
      return [];
    }
  });
  const latest = useRef({ route, session, busy, confirmExit });
  latest.current = { route, session, busy, confirmExit };
  const saveLock = useRef(false);
  const operation = useRef(false);
  const dirty = Boolean(session && (session.saved !== JSON.stringify(session.document) || session.cameraVersion !== session.savedCameraVersion));
  const dirtyRef = useRef(dirty);
  dirtyRef.current = dirty;
  const runningRef = useRef(props.running);
  runningRef.current = props.running;

  useEffect(() => {
    try { localStorage.setItem("studio.dismissedRecents", JSON.stringify(dismissedRecent)); } catch { /* optional preference */ }
  }, [dismissedRecent]);

  const refreshLibrary = useCallback(async () => {
    setLibraryLoading(true);
    try {
      const next = await invoke<ModelAsset[]>("list_model_assets");
      setAssets(next);
      return next;
    } catch (err) {
      setError(String(err));
      return [];
    } finally {
      setLibraryLoading(false);
    }
  }, []);

  const refreshScenes = useCallback(() => {
    void invoke<SceneEntry[]>("list_scenes").then(setScenes, (err: unknown) => setError(String(err)));
  }, []);

  useEffect(() => { if ((route.page === "library" || route.page === "scene") && isTauri()) void refreshLibrary(); }, [route.page, props.projectRevision, refreshLibrary]);
  useEffect(() => { if ((route.page === "scenes" || route.page === "hub") && isTauri()) refreshScenes(); }, [route.page, refreshScenes]);
  useEffect(() => { props.onActiveScene(session?.document.sceneId ?? null); }, [session?.document.sceneId, props.onActiveScene]);

  useEffect(() => {
    const closeMenu = (event: PointerEvent) => {
      const menu = openMenuRef.current;
      if (menu?.open && event.target instanceof Node && !menu.contains(event.target)) menu.open = false;
    };
    window.addEventListener("pointerdown", closeMenu);
    return () => window.removeEventListener("pointerdown", closeMenu);
  }, []);

  useEffect(() => {
    const req = props.requestedModel;
    if (!req || !req.paths.length) return;
    let active = true;
    void refreshLibrary().then((next) => {
      if (!active) return;
      const matched = req.paths.map((p) => next.find((item) => samePath(item.path, p))).filter((item): item is ModelAsset => Boolean(item));
      if (matched.length) {
        const ids = matched.map((item) => item.id);
        setSelection(ids);
        setLibraryProject(matched[0].projectId);
        if (req.mode === "new") setPreflight({ ids, refIndex: ids.length > 1 ? 0 : -1 });
        else if (req.mode === "add" && session) void addAssetsToCurrent(ids);
      } else {
        setError("模型库中找不到所选项目模型，请检查版本是否仍可用。");
      }
      props.onModelRequestHandled();
    });
    return () => { active = false; };
  }, [props.requestedModel, refreshLibrary, props.onModelRequestHandled]);

  async function saveCurrent(saveAs = false): Promise<boolean> {
    const current = latest.current.session;
    if (!current || saveLock.current) return false;
    saveLock.current = true;
    setSaving(true);
    setError("");
    try {
      const name = current.document.name.replace(/[\\/:*?"<>|]/g, "_");
      const path = !saveAs && current.path ? current.path : await save({ defaultPath: name + ".3dgscene", filters: [SCENE_FILTER] });
      if (!path) return false;
      const savingAsCopy = Boolean(saveAs && current.path);
      const document = {
        ...current.document, sceneId: savingAsCopy ? crypto.randomUUID() : current.document.sceneId,
        camera: current.camera.current ?? current.document.camera,
      };
      const opened = await invoke<OpenedScene>("save_scene", { document, path, expected: saveAs ? null : current.fingerprint });
      setSession((previous) => previous?.document.sceneId === current.document.sceneId ? {
        ...previous, path: opened.path, fingerprint: opened.fingerprint, savedCameraVersion: current.cameraVersion,
        document: { ...previous.document, sceneId: document.sceneId },
        saved: JSON.stringify({ ...current.document, sceneId: document.sceneId }),
        past: savingAsCopy ? [] : previous.past, future: savingAsCopy ? [] : previous.future,
      } : previous);
      if (opened.indexWarning) setError("场景已保存。索引登记失败，仍可从文件打开。" + opened.indexWarning);
      if (savingAsCopy && latest.current.route.page === "scene") navigate({ page: "scene", id: document.sceneId });
      refreshScenes();
      return true;
    } catch (err) {
      setError(String(err));
      return false;
    } finally {
      saveLock.current = false;
      setSaving(false);
    }
  }

  async function resolveChanges() {
    if (saveLock.current || latest.current.confirmExit) return false;
    if (!dirtyRef.current) return true;
    const choice = await new Promise<"save" | "discard" | "cancel">((resolve) => {
      setConfirmExit(() => resolve);
    });
    if (choice === "cancel") return false;
    if (choice === "save") return saveCurrent();
    return true;
  }

  useEffect(() => {
    if (!isTauri()) return;
    const appWindow = getCurrentWindow();
    const unlistenClose = appWindow.onCloseRequested((event) => {
      event.preventDefault();
      if (!saveLock.current) {
        setClosePrompt(true);
      }
    });
    const unlistenTrayQuit = listen("tray-quit-requested", () => {
      if (!dirtyRef.current && !runningRef.current && !saveLock.current) {
        void invoke("exit_app");
      } else {
        setClosePrompt(true);
      }
    });
    return () => {
      void unlistenClose.then((dispose) => dispose(), () => {});
      void unlistenTrayQuit.then((dispose) => dispose(), () => {});
    };
  }, []);

  function enter(next: Session, changeRoute = true) {
    setSession(next);
    setSelected(next.document.nodes[1]?.id ?? next.document.nodes[0]?.id ?? null);
    setReplacing(null);
    setDismissedRecent((previous) => previous.filter((id) => id !== next.document.sceneId));
    if (changeRoute) navigate({ page: "scene", id: next.document.sceneId });
  }

  function change(document: SceneDocument) {
    setSession((previous) => {
      if (!previous || JSON.stringify(previous.document) === JSON.stringify(document)) return previous;
      return { ...previous, document, past: [...previous.past.slice(-99), previous.document], future: [] };
    });
  }

  function undo(redo = false) {
    setSession((previous) => {
      if (!previous) return previous;
      const stack = redo ? previous.future : previous.past;
      const next = stack[stack.length - 1];
      if (!next) return previous;
      return redo
        ? { ...previous, document: next, future: stack.slice(0, -1), past: [...previous.past, previous.document] }
        : { ...previous, document: next, past: stack.slice(0, -1), future: [...previous.future, previous.document] };
    });
  }

  async function exclusive(message: string, work: () => Promise<void>) {
    if (operation.current) return;
    operation.current = true;
    setError("");
    setBusy(message);
    try { await work(); }
    catch (err) { setError(String(err)); }
    finally {
      setBusy("");
      operation.current = false;
    }
  }

  function openSceneFile(path?: string) {
    void exclusive("正在打开场景…", async () => {
      const file = path ?? await open({ multiple: false, filters: [SCENE_FILTER] });
      if (typeof file !== "string" || !(await resolveChanges())) return;
      const opened = await invoke<OpenedScene>("open_scene", { path: file, sceneId: null });
      if (opened.indexWarning) setError(opened.indexWarning);
      enter(startSession(opened.document, opened));
    });
  }

  function relinkSceneFile(sceneId: string) {
    void exclusive("正在重新定位场景…", async () => {
      const file = await open({ multiple: false, filters: [SCENE_FILTER] });
      if (typeof file !== "string" || !(await resolveChanges())) return;
      const opened = await invoke<OpenedScene>("relink_scene", { sceneId, path: file });
      if (opened.indexWarning) setError(opened.indexWarning);
      refreshScenes();
      enter(startSession(opened.document, opened));
    });
  }
  const routeToOpen = route.page === "scene" && route.id !== session?.document.sceneId ? route.id : null;
  useEffect(() => {
    if (!routeToOpen || operation.current) return;
    const requestedId = routeToOpen;
    void exclusive("正在打开场景…", async () => {
      if (!(await resolveChanges())) {
        const current = latest.current.session?.document.sceneId;
        navigate(current ? { page: "scene", id: current } : { page: "scenes" });
        return;
      }
      try {
        const opened = await invoke<OpenedScene>("open_scene", { sceneId: requestedId, path: null });
        const now = latest.current.route;
        if (now.page !== "scene" || now.id !== requestedId) return;
        if (opened.indexWarning) setError(opened.indexWarning);
        enter(startSession(opened.document, opened), false);
      } catch (err) {
        const now = latest.current.route;
        if (now.page === "scene" && now.id === requestedId) navigate({ page: "scenes" });
        throw err;
      }
    });
  }, [routeToOpen, busy]);

  function createScene(ids: string[], referenceIndex: number | null = 0) {
    void exclusive("正在准备模型修订…", async () => {
      if (!(await resolveChanges())) return;
      const sources = ids.length ? await invoke<SceneSource[]>("pin_model_assets", { ids }) : [];
      enter(startSession(newScene(sources, referenceIndex)));
      setSelection([]);
      setPreflight(null);
    });
  }

  function addAssetsToCurrent(ids: string[]) {
    const current = latest.current.session;
    if (!current || !ids.length) return;
    return exclusive("正在保留所选修订…", async () => {
      const sources = await invoke<SceneSource[]>("pin_model_assets", { ids });
      if (replacing) {
        const entry = current.document.nodes.find((node) => node.id === replacing);
        if (!entry || entry.locked || sources.length !== 1) return;
        const source = sources[0];
        const next = patchNode(current.document, entry.id, { revisionId: source.revisionId });
        if (!next.sources.some((known) => known.revisionId === source.revisionId)) next.sources = [...next.sources, source];
        change(next);
        setSelected(entry.id);
      } else {
        const next = addSources(current.document, sources);
        change(next);
        setSelected(next.nodes[next.nodes.length - 1]?.id ?? null);
      }
      setSelection([]);
      setReplacing(null);
      navigate({ page: "scene", id: current.document.sceneId });
    });
  }

  function addToCurrent() {
    void addAssetsToCurrent(selection);
  }

  function previewExternalModel() {
    void exclusive("正在打开模型文件…", async () => {
      const file = await open({ multiple: false, filters: [PLY_FILTER] });
      if (typeof file !== "string") return;
      setPreviewState({ path: file, temporary: true });
    });
  }

  function importAssets() {
    void exclusive("正在登记模型…", async () => {
      const files = await open({ multiple: true, filters: [PLY_FILTER] });
      if (!files) return;
      const paths = typeof files === "string" ? [files] : files;
      const added: ModelAsset[] = [];
      const issues: string[] = [];
      for (const path of paths) {
        try { added.push(await invoke<ModelAsset>("import_model_asset", { path })); }
        catch (err) { issues.push(String(err)); }
      }
      if (added.length) {
        void refreshLibrary();
        setLibraryProject(null);
        setSelection((previous) => replacing ? [added[0].id] : [...new Set([...previous, ...added.map((asset) => asset.id)])]);
        navigate({ page: "library" });
      }
      if (issues.length) setError(issues.join("\n"));
    });
  }

  function openProject(path?: string) {
    void exclusive("正在打开训练项目…", async () => {
      const folder = path ?? await open({ directory: true, multiple: false });
      if (typeof folder === "string") {
        const project = await invoke<ProjectDetail>("open_project_cmd", { projectDir: folder });
        setDismissedRecent((previous) => previous.filter((id) => id !== project.summary.projectDir));
        props.onOpenProject(project);
      }
    });
  }

  const currentScene = session && route.page === "scene" && route.id === session.document.sceneId;
  const recentItems = [
    ...scenes.map((entry) => ({ key: entry.sceneId, name: entry.name, path: entry.path, type: "scene" as const, time: entry.updatedAt, exists: entry.exists !== false })),
    ...props.projects.map((entry) => ({ key: entry.projectDir, name: entry.name, path: entry.projectDir, type: "project" as const, time: entry.updatedAt, exists: true })),
  ].filter((entry) => !dismissedRecent.includes(entry.key) && (recentFilter === "all" || entry.type === recentFilter))
    .sort((a, b) => b.time.localeCompare(a.time));
  const currentRecent = recentItems.find((item) => item.key === recent) ?? recentItems[0];
  const openRecent = (entry: NonNullable<typeof currentRecent>) => {
    if (entry.type === "scene") navigate({ page: "scene", id: entry.key });
    else openProject(entry.path);
  };
  const closeOpenMenu = () => { if (openMenuRef.current) openMenuRef.current.open = false; };
  const preflightAssets = preflight ? preflight.ids.map((id) => assets.find((a) => a.id === id)).filter((a): a is ModelAsset => Boolean(a)) : [];

  return <>
    {error && <div className="workbench-banner workbench-error" role="alert"><span>{error}</span><button className="mini-btn" onClick={() => setError("")}>关闭</button></div>}
    {busy && <div className="workbench-banner" role="status">{busy}</div>}
    {route.page === "hub" && <section className="workbench-page">
      <header className="workbench-bar"><h2>首页</h2><div className="scene-toolbar-spacer" />
        <button className="primary-btn" disabled={Boolean(busy)} onClick={() => createScene([])}>新建场景</button>
        <button className="icon-btn" onClick={props.onCreateProject}>新建训练项目</button>
        <details ref={openMenuRef} className="workbench-menu"><summary className="icon-btn">打开…</summary><div>
          <button className="icon-btn" onClick={() => { closeOpenMenu(); openSceneFile(); }}>场景文件</button>
          <button className="icon-btn" onClick={() => { closeOpenMenu(); previewExternalModel(); }}>模型文件</button>
          <button className="icon-btn" onClick={() => { closeOpenMenu(); openProject(); }}>项目目录</button>
        </div></details>
      </header>
      <div className="workbench-home">
        <div className="workbench-recents">
          <header className="workbench-actions"><h3>最近打开</h3>
            <select value={recentFilter} aria-label="筛选最近工作" onChange={(event) => setRecentFilter(event.target.value as typeof recentFilter)}>
              <option value="all">全部</option><option value="project">训练项目</option><option value="scene">场景</option>
            </select>
          </header>
          {recentItems.map((entry) => <button key={entry.key} className="workbench-recent"
            aria-pressed={currentRecent?.key === entry.key} onClick={() => setRecent(entry.key)} onDoubleClick={() => entry.exists && openRecent(entry)}>
            <strong>{entry.name}</strong><span>{entry.exists ? (entry.type === "scene" ? "场景" : "训练项目") : "文件缺失"}</span>
          </button>)}
          {!recentItems.length && (
            <div className="workbench-welcome">
              <p>最近打开的训练项目和场景会显示在这里。你可以从右上角开始：</p>
              <ul>
                <li><strong>新建场景</strong>：从模型库挑选多个项目成果或外部 PLY，同屏调整位置、裁剪并导出合并文件。</li>
                <li><strong>新建训练项目</strong>：导入照片或视频，完成几何重建、遮罩与原生 3DGS 训练。</li>
                <li><strong>打开…</strong>：恢复已有 `.3dgscene` 场景、临时预览外部 PLY，或打开现有项目目录。</li>
              </ul>
            </div>
          )}
        </div>
        {currentRecent && <aside className="workbench-recent-detail"><h3>{currentRecent.name}</h3>
          <p className="workbench-path" title={currentRecent.path}>{currentRecent.path}</p>
          <p>{currentRecent.time.replace("T", " ").slice(0, 19)}</p>
          {!currentRecent.exists && <p className="workbench-error">找不到该文件，可能已被移动或重命名。</p>}
          <div className="workbench-actions">
            {currentRecent.exists && <button className="primary-btn" disabled={Boolean(busy)} onClick={() => openRecent(currentRecent)}>继续工作</button>}
            {!currentRecent.exists && currentRecent.type === "scene" && (
              <button className="primary-btn" onClick={() => relinkSceneFile(currentRecent.key)}>重新定位</button>
            )}
            <button className="mini-btn" onClick={() => setDismissedRecent((previous) => [...previous, currentRecent.key])}>从最近移除</button>
          </div>
        </aside>}
      </div>
    </section>}
    {route.page === "scenes" && <section className="workbench-page">
      <header className="workbench-bar"><h2>场景</h2><div className="scene-toolbar-spacer" />
        {session && <button className="icon-btn" onClick={() => navigate({ page: "scene", id: session.document.sceneId })}>继续编辑 {session.document.name}{dirty ? " *" : ""}</button>}
        <button className="icon-btn" onClick={() => openSceneFile()}>打开场景文件</button>
        <button className="primary-btn" onClick={() => createScene([])}>新建场景</button>
      </header>
      <div className="workbench-scene-list">
        {scenes.length ? scenes.map((entry) => <button className="workbench-recent" key={entry.sceneId} title={entry.path}
          onClick={() => entry.exists === false ? relinkSceneFile(entry.sceneId) : navigate({ page: "scene", id: entry.sceneId })}>
          <strong>{entry.name}{entry.exists === false ? "（文件缺失 · 点击重新定位）" : ""}</strong><span>{entry.path}</span></button>)
          : <div className="scene-workbench-empty">保存后的场景会出现在这里。</div>}
      </div>
    </section>}
    {route.page === "library" && <ModelLibrary key={libraryProject ?? ""} assets={assets} selectedIds={selection}
      existingAssetIds={session?.document.sources.map((s) => s.assetId) ?? []} port={props.port}
      activeScene={session?.document.name ?? null} replacing={Boolean(replacing)} initialProject={libraryProject}
      loading={libraryLoading} busy={Boolean(busy)}
      onSelection={setSelection} onImport={() => importAssets()} onRefresh={() => void refreshLibrary()}
      onPreview={(asset) => setPreviewState({ path: asset.path })}
      onOpenProjectModel={(asset, mode) => void exclusive("正在打开项目模型…", async () => {
        if (asset.projectDir) {
          const project = await invoke<ProjectDetail>("open_project_cmd", { projectDir: asset.projectDir });
          const model = project.modelVersions.find((version) => version.id === asset.version);
          props.onOpenProject(project, mode, model?.plyPath ?? asset.path);
        }
      })}
      onHide={(asset) => void exclusive("正在更新模型库…", async () => {
        await invoke("hide_model_asset", { id: asset.id });
        setSelection((previous) => previous.filter((id) => id !== asset.id));
        await refreshLibrary();
      })}
      onRelink={(asset) => void exclusive("正在重新定位模型…", async () => {
        const path = await open({ multiple: false, filters: [PLY_FILTER] });
        if (typeof path !== "string") return;
        await invoke("relink_external_model_asset", { id: asset.id, path });
        await refreshLibrary();
      })}
      onNew={() => setPreflight({ ids: selection, refIndex: selection.length > 1 ? 0 : -1 })} onAdd={addToCurrent} onReturn={() => {
        if (session) navigate({ page: "scene", id: session.document.sceneId });
        setReplacing(null);
      }} />}
    {currentScene && <SceneEditor key={session!.document.sceneId} document={session!.document} path={session!.path} camera={session!.camera}
      dirty={dirty} port={props.port} selected={selected} canUndo={Boolean(session!.past.length)} canRedo={Boolean(session!.future.length)} saving={saving}
      assets={assets} runningStage={props.runningStage} statusText={props.statusText} logs={props.logs}
      onRefreshAssets={() => void refreshLibrary()}
      onAddAsset={(assetId) => { void addAssetsToCurrent([assetId]); }}
      onReplaceRevision={(nodeId, latestAssetId) => {
        void exclusive("正在替换修订…", async () => {
          const current = latest.current.session;
          if (!current) return;
          const [source] = await invoke<SceneSource[]>("pin_model_assets", { ids: [latestAssetId] });
          const next = patchNode(current.document, nodeId, { revisionId: source.revisionId });
          if (!next.sources.some((known) => known.revisionId === source.revisionId)) next.sources = [...next.sources, source];
          change(next);
        });
      }}
      onChange={change} onSelect={setSelected} onUndo={() => undo()} onRedo={() => undo(true)} onSave={(asCopy) => void saveCurrent(asCopy)}
      onCameraChange={() => setSession((previous) => previous && ({ ...previous, cameraVersion: previous.cameraVersion + 1 }))}
      onExport={() => setExporting(session)} onBrowse={(id) => {
        setReplacing(id ?? null);
        if (id) setSelection([]);
        setLibraryProject(null);
        navigate({ page: "library" });
      }} onScenes={() => navigate({ page: "scenes" })} modalOpen={Boolean(confirmExit || closePrompt || exporting || previewState || preflight)} />}
    {route.page === "scene" && !currentScene && <div className="scene-workbench-empty" role="status">正在恢复场景…</div>}
    {confirmExit && <div className="modal-backdrop workbench-overlay">
      <section className="modal-card workbench-dialog" role="dialog" aria-modal="true" aria-labelledby="scene-unsaved-title">
        <header className="modal-header"><h3 id="scene-unsaved-title">保存场景修改？</h3></header>
        <p>{session?.document.name} 有未保存的修改。</p>
        <div className="workbench-actions">
          {([["cancel", "取消"], ["discard", "放弃修改"], ["save", "保存场景"]] as const).map(([choice, label]) =>
            <button key={choice} className={choice === "save" ? "primary-btn" : "icon-btn"} autoFocus={choice === "cancel"} onClick={() => { setConfirmExit(null); confirmExit(choice); }}>{label}</button>)}
        </div>
      </section>
    </div>}
    {closePrompt && <div className="modal-backdrop workbench-overlay" onClick={() => !saving && setClosePrompt(false)}>
      <section className="modal-card workbench-dialog" role="dialog" aria-modal="true" aria-labelledby="app-close-title" onClick={(event) => event.stopPropagation()}>
        <header className="modal-header"><h3 id="app-close-title">关闭 3DGS Studio</h3></header>
        {dirty && <p className="workbench-error">当前场景「{session?.document.name}」有未保存的修改。</p>}
        {props.running && <p>当前有后台任务正在运行，最小化到托盘可继续在后台运行；关闭应用将尝试停止任务。</p>}
        {!dirty && !props.running && <p>请选择关闭应用或最小化到系统托盘。</p>}
        <div className="workbench-actions">
          <button className="icon-btn" autoFocus disabled={saving} onClick={() => setClosePrompt(false)}>取消</button>
          <span className="scene-toolbar-spacer" />
          <button className="icon-btn" disabled={saving} onClick={() => {
            setClosePrompt(false);
            void invoke("hide_to_tray").catch((err) => setError(String(err)));
          }}>最小化托盘</button>
          {dirty && <button className="primary-btn" disabled={saving} onClick={() => {
            void saveCurrent().then((ok) => {
              if (ok) {
                setClosePrompt(false);
                void invoke("exit_app");
              }
            });
          }}>{saving ? "正在保存…" : "保存并关闭"}</button>}
          <button className={dirty ? "danger-btn" : "primary-btn"} disabled={saving} onClick={() => {
            setClosePrompt(false);
            void invoke("exit_app");
          }}>{dirty ? "不保存直接关闭" : "关闭应用"}</button>
        </div>
      </section>
    </div>}
    {preflight && <div className="modal-backdrop workbench-overlay" onClick={() => setPreflight(null)}>
      <section className="modal-card workbench-dialog" role="dialog" aria-modal="true" aria-labelledby="scene-preflight-title" onClick={(event) => event.stopPropagation()}>
        <header className="modal-header">
          <h3 id="scene-preflight-title">用 {preflightAssets.length} 个模型新建场景</h3>
          <button className="mini-btn" onClick={() => setPreflight(null)}>取消</button>
        </header>
        <div className="workbench-checklist">
          {preflightAssets.map((asset, index) => (
            <label key={asset.id}>
              <input type="radio" name="scene-ref" checked={preflight.refIndex === index}
                onChange={() => setPreflight({ ...preflight, refIndex: index })} />
              <span>{asset.projectName ? `${asset.projectName} · ${asset.name}` : asset.name}</span>
              <small>{asset.info ? `${asset.info.pointCount.toLocaleString()} 点 · ${formatBytes(asset.info.bytes)} · SH ${asset.info.shDegree}` : ""}</small>
            </label>
          ))}
        </div>
        <p className="workbench-path">
          默认将选中的参考对象锁定作为基准（可选下方“不预设参考”）。预计模型文件总计{" "}
          {formatBytes(preflightAssets.reduce((sum, a) => sum + (a.info?.bytes ?? 0), 0))}。
        </p>
        <div className="workbench-actions">
          <button className="mini-btn" onClick={() => setPreflight({ ...preflight, refIndex: -1 })}
            aria-pressed={preflight.refIndex === -1}>不预设参考</button>
          <span className="scene-toolbar-spacer" />
          <button className="primary-btn" disabled={!preflightAssets.length || Boolean(busy)}
            onClick={() => createScene(preflight.ids, preflight.refIndex >= 0 ? preflight.refIndex : null)}>
            确认创建场景
          </button>
        </div>
      </section>
    </div>}
    {exporting && <SceneExportDialog document={exporting.document} scenePath={exporting.path} blocked={props.running}
      onClose={() => setExporting(null)} onDone={() => void refreshLibrary()} onPreview={(path) => { setExporting(null); setPreviewState({ path }); }} />}
    {previewState && <ModelPreview key={previewState.path} port={props.port} path={previewState.path}
      temporary={previewState.temporary} hasActiveScene={Boolean(session)}
      onRegister={() => {
        const path = previewState.path;
        setPreviewState(null);
        void exclusive("正在登记模型…", async () => {
          const asset = await invoke<ModelAsset>("import_model_asset", { path });
          await refreshLibrary();
          setSelection([asset.id]);
          navigate({ page: "library" });
        });
      }}
      onAddToScene={() => {
        const path = previewState.path;
        setPreviewState(null);
        void exclusive("正在登记并加入场景…", async () => {
          const asset = await invoke<ModelAsset>("import_model_asset", { path });
          await refreshLibrary();
          await addAssetsToCurrent([asset.id]);
        });
      }}
      onCreateScene={() => {
        const path = previewState.path;
        setPreviewState(null);
        void exclusive("正在登记并创建场景…", async () => {
          const asset = await invoke<ModelAsset>("import_model_asset", { path });
          await refreshLibrary();
          createScene([asset.id], null);
        });
      }}
      onClose={() => setPreviewState(null)} />}
  </>;
}

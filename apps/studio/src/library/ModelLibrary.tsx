import { useEffect, useMemo, useRef, useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { Box, FolderOpen, Grid2X2, List, RefreshCw, Search, X } from "lucide-react";
import { formatBytes } from "../utils/splatViewerUtils";
import { AssetReferenceImpact, ModelAsset } from "../scene/types";

const SOURCE_LABELS = { project: "训练项目", external: "外部导入", merged: "合并结果" } as const;

interface Props {
  assets: ModelAsset[];
  selectedIds: string[];
  existingAssetIds?: string[];
  port: number | null;
  loading: boolean;
  busy: boolean;
  activeScene: string | null;
  replacing: boolean;
  initialProject: string | null;
  onSelection: (ids: string[]) => void;
  onImport: () => void;
  onRefresh: () => void;
  onPreview: (asset: ModelAsset) => void;
  onOpenProjectModel: (asset: ModelAsset, mode: "scene" | "process" | "export") => void;
  onHide: (asset: ModelAsset) => void;
  onRelink: (asset: ModelAsset) => void;
  onNew: () => void;
  onAdd: () => void;
  onReturn: () => void;
}

function ModelThumb({ path, port, enabled }: { path: string; port: number | null; enabled: boolean }) {
  const host = useRef<HTMLDivElement>(null);
  const [thumbPath, setThumbPath] = useState<string | null>(null);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const el = host.current;
    if (!el || !enabled || !port || !isTauri()) return;
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        setVisible(true);
        observer.disconnect();
      }
    }, { rootMargin: "120px" });
    observer.observe(el);
    return () => observer.disconnect();
  }, [enabled, port]);

  useEffect(() => {
    if (!visible || !enabled || !port || !isTauri()) return;
    let active = true;
    invoke<string>("get_model_thumbnail", { path })
      .then((res) => { if (active) setThumbPath(res); })
      .catch(() => {});
    return () => { active = false; };
  }, [visible, enabled, port, path]);

  return (
    <div ref={host} className="library-model-preview" aria-hidden="true">
      {thumbPath && port ? (
        <img src={`http://127.0.0.1:${port}/file?path=${encodeURIComponent(thumbPath)}`} alt="" loading="lazy" />
      ) : (
        <Box size={30} strokeWidth={1.2} />
      )}
    </div>
  );
}

interface ParsedProvenance {
  sceneId?: string;
  nodes?: Array<{ name?: string; revisionId?: string }>;
  sources?: Array<{ name?: string; sha256?: string }>;
}

function parseProvenance(raw: string | null): ParsedProvenance | null {
  if (!raw) return null;
  try {
    return JSON.parse(raw) as ParsedProvenance;
  } catch {
    return null;
  }
}

export function ModelLibrary(props: Props) {
  const { assets, selectedIds, onSelection } = props;
  const [search, setSearch] = useState("");
  const [source, setSource] = useState(props.initialProject ?? "");
  const [status, setStatus] = useState("");
  const [layout, setLayout] = useState<"grid" | "list">("grid");
  const [focused, setFocused] = useState<string | null>(null);
  const [detailRefs, setDetailRefs] = useState<AssetReferenceImpact | null>(null);
  const projects = useMemo(() => new Map(assets.flatMap((asset) =>
    asset.projectId && asset.projectName ? [[asset.projectId, asset.projectName] as const] : [])), [assets]);
  const assetById = useMemo(() => new Map(assets.map((asset) => [asset.id, asset])), [assets]);
  const matches = assets.filter((asset) => (
    (!source || asset.kind === source || asset.projectId === source) &&
    (!status || (status === "ready" ? !asset.error : Boolean(asset.error))) &&
    [asset.name, asset.projectName, asset.version, asset.path].some((value) => value?.toLowerCase().includes(search.trim().toLowerCase()))
  ));
  const selection = selectedIds.map((id) => assetById.get(id));
  const invalid = selection.some((asset) => !asset?.info);
  const points = selection.reduce((total, asset) => total + (asset?.info?.pointCount ?? 0), 0);
  const size = selection.reduce((total, asset) => total + (asset?.info?.bytes ?? 0), 0);
  const detail = focused ? assetById.get(focused) : null;
  const noAction = !selectedIds.length || invalid || props.busy;
  const alreadyInScene = Boolean(props.existingAssetIds?.length && selectedIds.some((id) => props.existingAssetIds!.includes(id)));
  const provenance = useMemo(() => parseProvenance(detail?.provenance ?? null), [detail?.provenance]);

  useEffect(() => {
    setDetailRefs(null);
    if (!detail || !isTauri()) return;
    let active = true;
    invoke<AssetReferenceImpact>("list_asset_references", { assetId: detail.id })
      .then((impact) => { if (active) setDetailRefs(impact); })
      .catch(() => {});
    return () => { active = false; };
  }, [detail?.id]);

  function toggle(id: string) {
    if (selectedIds.includes(id)) onSelection(selectedIds.filter((item) => item !== id));
    else onSelection(props.replacing ? [id] : [...selectedIds, id]);
  }

  return <section className="workbench-page library-page">
    <header className="workbench-bar">
      <h2>模型库</h2>
      <label className="library-search"><Search size={15} /><input value={search} onChange={(event) => setSearch(event.target.value)}
        aria-label="搜索模型或项目" placeholder="搜索模型或项目" /></label>
      <select aria-label="模型状态" value={status} onChange={(event) => setStatus(event.target.value)}>
        <option value="">全部状态</option><option value="ready">可用</option><option value="error">需处理</option>
      </select>
      <button className="icon-btn" aria-label="网格视图" title="网格视图" aria-pressed={layout === "grid"} onClick={() => setLayout("grid")}><Grid2X2 size={15} /></button>
      <button className="icon-btn" aria-label="列表视图" title="列表视图" aria-pressed={layout === "list"} onClick={() => setLayout("list")}><List size={15} /></button>
      <button className="icon-btn" aria-label="刷新模型库" title="刷新模型库" disabled={props.loading} onClick={props.onRefresh}><RefreshCw size={15} /></button>
      <div className="scene-toolbar-spacer" />
      {props.activeScene && <button className="icon-btn" onClick={props.onReturn}>返回场景</button>}
      <button className="primary-btn" disabled={props.busy} onClick={props.onImport}><FolderOpen size={15} /> 导入 PLY</button>
    </header>
    <div className="library-columns">
      <aside className="library-sources" aria-label="模型来源">
        <button className="icon-btn" aria-pressed={!source} onClick={() => setSource("")}>全部模型</button>
        {Object.entries(SOURCE_LABELS).map(([value, label]) =>
          <button className="icon-btn" key={value} aria-pressed={source === value} onClick={() => setSource(value)}>{label}</button>)}
        {projects.size > 0 && <hr />}
        {[...projects].map(([id, name]) => {
          const project = assets.find((asset) => asset.projectId === id);
          return <button className="icon-btn" key={id} title={project?.projectDir ?? name} aria-pressed={source === id} onClick={() => setSource(id)}>{name}</button>;
        })}
      </aside>
      <main className="library-models">
        {props.loading && <p role="status">正在读取模型索引…</p>}
        {!props.loading && !matches.length && <div className="scene-workbench-empty">
          <div>
            <p>当前筛选下没有模型</p>
            {(search || source || status) && <button className="mini-btn" onClick={() => { setSearch(""); setSource(""); setStatus(""); }}>清除筛选</button>}
          </div>
        </div>}
        <div className={"library-model-list library-" + layout}>
          {matches.map((asset) => <article className={"library-model" + (focused === asset.id ? " selected" : "")} key={asset.id}>
            <input type="checkbox" aria-label={"选择 " + asset.name} checked={selectedIds.includes(asset.id)} disabled={props.busy}
              onChange={() => toggle(asset.id)} />
            <button className="library-model-body" title={asset.path} onClick={() => setFocused(asset.id)}
              onDoubleClick={() => { if (asset.info) props.onPreview(asset); }}>
              {layout === "grid" && <ModelThumb path={asset.path} port={props.port} enabled={Boolean(asset.info)} />}
              <strong>{asset.name}</strong>
              <span>{asset.projectName ?? SOURCE_LABELS[asset.kind]} {asset.version ? " · " + asset.version : ""}</span>
              <small className={asset.error ? "workbench-error" : ""}
                title={asset.error ?? undefined}>{asset.info ? asset.info.pointCount.toLocaleString() + " 点 · " + formatBytes(asset.info.bytes) : "模型不可用"}</small>
            </button>
          </article>)}
        </div>
      </main>
      <aside className="library-selection">
        <h3>{props.replacing ? "选择替换修订" : "已选模型"} <span>{selectedIds.length}</span></h3>
        <div className="workbench-checklist">
          {selection.map((asset, index) => <div className="library-choice" key={selectedIds[index]}>
            <div><strong>{asset?.name ?? "模型不可用"}</strong>
              <small title={asset?.path}>{asset?.projectName ?? (asset ? SOURCE_LABELS[asset.kind] : "")}</small></div>
            <button className="icon-btn" title="从选择移除" aria-label="从选择移除" disabled={props.busy} onClick={() => toggle(selectedIds[index])}><X size={15} /></button>
          </div>)}
        </div>
        <p>{points.toLocaleString()} 点 · {formatBytes(size)}</p>
        {invalid && <p className="workbench-error" role="alert">请先修复或移除不可用项。</p>}
        {!props.replacing && <button className="primary-btn" disabled={noAction} onClick={props.onNew}>用所选 {selectedIds.length} 个模型新建场景</button>}
        {props.activeScene && <button className="icon-btn" disabled={noAction || (props.replacing && selectedIds.length !== 1)} onClick={props.onAdd}>
          {props.replacing ? "应用修订" : alreadyInScene ? "再添加一个实例" : "加入当前场景"}
        </button>}
        {detail && <div className="library-detail">
          <h3>{detail.name}</h3>
          <div className="workbench-path" title={detail.path}>{detail.path}</div>
          {detail.steps !== null && <small>{detail.steps.toLocaleString()} 步</small>}
          {detail.info && <p>SH {detail.info.shDegree} · {formatBytes(detail.info.bytes)}</p>}
          {detailRefs && detailRefs.scenes.length > 0 && (
            <div className="library-refs">
              <small>被 {detailRefs.scenes.length} 个场景引用：</small>
              {detailRefs.scenes.slice(0, 4).map((ref) => (
                <div key={`${ref.sceneId}-${ref.nodeId}`} className="workbench-path" title={ref.scenePath}>{ref.sceneName}</div>
              ))}
            </div>
          )}
          {provenance?.sources && provenance.sources.length > 0 && (
            <div className="library-refs">
              <small>合并来源（{provenance.sources.length} 份）：</small>
              {provenance.sources.map((src, idx) => (
                <div key={idx} className="workbench-path">{src.name ?? "来源模型"}</div>
              ))}
            </div>
          )}
          {detail.error ? <p className="workbench-error">{detail.error}</p>
            : <button className="icon-btn" onClick={() => props.onPreview(detail)}>预览模型</button>}
          <div className="workbench-actions">
            {detail.projectDir && <>
              <button className="mini-btn" disabled={!detail.info} onClick={() => props.onOpenProjectModel(detail, "scene")}>项目质检</button>
              <button className="mini-btn" disabled={!detail.info} onClick={() => props.onOpenProjectModel(detail, "process")}>处理单个模型</button>
              <button className="mini-btn" disabled={!detail.info} onClick={() => props.onOpenProjectModel(detail, "export")}>导出模型</button>
            </>}
            {detail.kind !== "project" && detail.error && <button className="mini-btn" onClick={() => props.onRelink(detail)}>重新定位</button>}
            <button className="mini-btn" disabled={props.busy} onClick={() => props.onHide(detail)}>从模型库移除</button>
          </div>
        </div>}
      </aside>
    </div>
  </section>;
}

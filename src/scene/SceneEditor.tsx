import { useEffect, useMemo, useRef, useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import {
  BoxSelect, ChevronDown, ChevronUp, Crosshair, Eye, EyeOff, Footprints,
  GitCompareArrows, Lock, MousePointer2, Move, RotateCw, Scaling, Unlock,
} from "lucide-react";
import { Euler, MathUtils, Quaternion as ThreeQuaternion } from "three";
import { ProcessLogPayload } from "../types";
import { formatBytes, ViewPreset } from "../utils/splatViewerUtils";
import { PointPairAlignModal } from "./PointPairAlignModal";
import { FocusRequest, pivotAdjustedTransform, SceneCanvas, SceneTool, ViewObject } from "./SceneCanvas";
import {
  Camera, Crop, ModelAsset, patchNode, PreviewModel, SceneDocument, SceneNode,
  SceneSource, SourceUpdateInfo, Vector,
} from "./types";

export const PLY_FILTER = { name: "高斯 PLY", extensions: ["ply"] };
export const SCENE_FILTER = { name: "3DGS 场景", extensions: ["3dgscene"] };

interface Props {
  document: SceneDocument;
  path: string | null;
  port: number | null;
  camera: { current: Camera | null };
  dirty: boolean;
  selected: string | null;
  canUndo: boolean;
  canRedo: boolean;
  saving: boolean;
  assets: ModelAsset[];
  runningStage: string | null;
  statusText: string;
  logs: ProcessLogPayload[];
  onRefreshAssets: () => void;
  onAddAsset: (assetId: string) => void;
  onReplaceRevision: (nodeId: string, latestAssetId: string) => void;
  onChange: (next: SceneDocument) => void;
  onCameraChange: () => void;
  onSelect: (id: string | null) => void;
  onUndo: () => void;
  onRedo: () => void;
  onSave: (saveAs?: boolean) => void;
  onExport: () => void;
  onBrowse: (replaceId?: string) => void;
  onScenes: () => void;
  modalOpen: boolean;
}

const BG_PRESETS = [
  { label: "深空黑", value: "#0d1421" },
  { label: "石板灰", value: "#1e293b" },
  { label: "中性灰", value: "#64748b" },
  { label: "浅灰白", value: "#e2e8f0" },
];

type PreviewEntry = { result?: PreviewModel; error?: string };

function NumberField({ label, value, onCommit }: { label: string; value: number; onCommit: (n: number) => void }) {
  const [text, setText] = useState("");
  const [editing, setEditing] = useState(false);
  const escape = useRef(false);
  return <label className="scene-number">
    <span>{label}</span>
    <input aria-label={label} type="text" inputMode="decimal"
      value={editing ? text : Number(value.toPrecision(7)).toString()}
      onFocus={(event) => { setEditing(true); setText(event.currentTarget.value); event.currentTarget.select(); }}
      onChange={(event) => setText(event.target.value)}
      onBlur={() => {
        setEditing(false);
        const number = Number(text);
        if (!escape.current && text.trim() && Number.isFinite(number) && number !== value) onCommit(number);
        escape.current = false;
      }}
      onKeyDown={(event) => {
        if (event.nativeEvent.isComposing) return;
        if (event.key === "Escape") {
          escape.current = true;
          event.currentTarget.blur();
        } else if (event.key === "Enter") event.currentTarget.blur();
      }} />
  </label>;
}

function TripleField({ label, value, onCommit }: { label: string; value: Vector; onCommit: (v: Vector) => void }) {
  return <fieldset className="scene-fieldset">
    <legend>{label}</legend>
    <div className="scene-vector">
      {(["X", "Y", "Z"] as const).map((axis, index) => <NumberField key={axis} label={axis} value={value[index]} onCommit={(number) => {
        const next: Vector = [...value];
        next[index] = number;
        onCommit(next);
      }} />)}
    </div>
  </fieldset>;
}

function NameField({ label, value, onCommit }: { label: string; value: string; onCommit: (name: string) => void }) {
  return <label className="scene-name-field">{label}
    <input key={value} defaultValue={value} onBlur={(event) => {
      const name = event.currentTarget.value.trim();
      if (name && name !== value) onCommit(name);
      else event.currentTarget.value = value;
    }} onKeyDown={(event) => {
      if (event.nativeEvent.isComposing) return;
      if (event.key === "Escape") event.currentTarget.value = value;
      if (event.key === "Enter" || event.key === "Escape") event.currentTarget.blur();
    }} />
  </label>;
}

function previewKey(node: SceneNode) {
  return JSON.stringify([node.revisionId, node.cropLocal]);
}

const TOOLS = [
  { id: "select", label: "选择", icon: MousePointer2 },
  { id: "translate", label: "移动", icon: Move },
  { id: "rotate", label: "旋转", icon: RotateCw },
  { id: "scale", label: "等比缩放", icon: Scaling },
] as const;

export function SceneEditor(props: Props) {
  const { document, path, selected } = props;
  const [tool, setTool] = useState<SceneTool>("select");
  const [space, setSpace] = useState<"world" | "local">("world");
  const [pivot, setPivot] = useState<"center" | "origin">("center");
  const [grid, setGrid] = useState(true);
  const [bgColor, setBgColor] = useState("#0d1421");
  const [walkMode, setWalkMode] = useState(false);
  const [viewPreset, setViewPreset] = useState<ViewPreset>("iso");
  const [focus, setFocus] = useState<FocusRequest | null>(null);
  const [unloaded, setUnloaded] = useState<string[]>([]);
  const [solo, setSolo] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [drawer, setDrawer] = useState<"library" | "tasks" | "logs" | null>(null);
  const [drawerSearch, setDrawerSearch] = useState("");
  const [cropDraft, setCropDraft] = useState<{ nodeId: string; crop: Crop } | null>(null);
  const [alignOpen, setAlignOpen] = useState(false);
  const [updates, setUpdates] = useState<Map<string, SourceUpdateInfo>>(new Map());
  const [dismissedUpdates, setDismissedUpdates] = useState<string[]>([]);
  const [panelWidths, setPanelWidths] = useState<{ left: number; right: number }>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("studio.scenePanels") ?? "null") as { left?: number; right?: number } | null;
      return {
        left: typeof saved?.left === "number" ? Math.min(340, Math.max(184, saved.left)) : 232,
        right: typeof saved?.right === "number" ? Math.min(400, Math.max(264, saved.right)) : 304,
      };
    } catch {
      return { left: 232, right: 304 };
    }
  });
  const [objectPanel, showObjectPanel] = useState(() => window.innerWidth >= 1200);
  const [previews, setPreviews] = useState<Map<string, PreviewEntry>>(new Map());
  const [retry, setRetry] = useState(0);
  const [error, setError] = useState("");
  const latest = useRef(props);
  latest.current = props;
  const sourceById = useMemo(() => new Map(document.sources.map((source) => [source.revisionId, source])), [document.sources]);
  const requested = new Map(document.nodes.filter((node) => !unloaded.includes(node.id)).map((node) => [previewKey(node), node]));
  const requestKey = JSON.stringify([...requested.keys()].sort());
  const previewCache = useRef(new Map<string, Promise<PreviewEntry>>());

  useEffect(() => {
    try { localStorage.setItem("studio.scenePanels", JSON.stringify(panelWidths)); } catch { /* ignore */ }
  }, [panelWidths]);

  useEffect(() => {
    if (!isTauri() || !document.sources.length) {
      setUpdates(new Map());
      return;
    }
    let active = true;
    invoke<SourceUpdateInfo[]>("check_scene_updates", { sources: document.sources })
      .then((list) => {
        if (active) setUpdates(new Map(list.map((item) => [item.revisionId, item])));
      })
      .catch(() => {});
    return () => { active = false; };
  }, [document.sources, props.assets]);

  useEffect(() => {
    setCropDraft((prev) => (prev && prev.nodeId === selected ? prev : null));
  }, [selected]);

  useEffect(() => {
    let active = true;
    const requests = [...requested].map(async ([key, node]): Promise<[string, PreviewEntry]> => {
      const source = sourceById.get(node.revisionId);
      if (!source) return [key, { error: "场景缺少此修订" }];
      let request = previewCache.current.get(key);
      if (!request) {
        request = invoke<PreviewModel>("preview_scene_model", { source, scenePath: path, crop: node.cropLocal })
          .then((result) => ({ result }), (err: unknown) => ({ error: String(err) }));
        previewCache.current.set(key, request);
      }
      return [key, await request];
    });
    void Promise.all(requests).then((results) => { if (active) setPreviews(new Map(results)); });
    return () => { active = false; };
  }, [requestKey, path, sourceById, retry]);

  const node = document.nodes.find((entry) => entry.id === selected);
  const source = node && sourceById.get(node.revisionId);
  const preview = node && previews.get(previewKey(node));
  const visibleNodes = document.nodes.filter((entry) => entry.name.toLowerCase().includes(filter.toLowerCase()));
  const viewObjects = document.nodes.flatMap((entry) => {
    const model = previews.get(previewKey(entry))?.result;
    if (!model || !model.model.pointCount || unloaded.includes(entry.id)) return [];
    return [{ node: solo ? { ...entry, visible: entry.id === solo } : entry, preview: model }];
  });
  const pending = [...requested.keys()].some((key) => !previews.has(key));

  function changeNode(id: string, patch: Partial<SceneNode>) {
    const current = latest.current;
    current.onChange(patchNode(current.document, id, patch));
  }

  function removeNode(id: string) {
    const current = latest.current;
    const doc = current.document;
    const target = doc.nodes.find((entry) => entry.id === id);
    if (!target || target.locked) return;
    current.onChange({ ...doc, nodes: doc.nodes.filter((entry) => entry.id !== id) });
    current.onSelect(null);
    if (solo === id) setSolo(null);
  }

  useEffect(() => {
    const handle = (event: KeyboardEvent) => {
      const current = latest.current;
      if (current.modalOpen || alignOpen || event.isComposing || event.defaultPrevented || (event.target instanceof HTMLElement &&
        (event.target.closest("input, textarea, select, [contenteditable=true], [role=dialog]")))) return;
      const key = event.key.toLowerCase();
      if (event.ctrlKey || event.metaKey) {
        if (key === "s") { event.preventDefault(); current.onSave(event.shiftKey); }
        if (key === "z") { event.preventDefault(); if (event.shiftKey) current.onRedo(); else current.onUndo(); }
      } else if (key === "f" && current.selected) {
        event.preventDefault();
        setFocus({ id: current.selected, preset: "iso" });
      } else if (key === "delete" && current.selected) {
        event.preventDefault();
        removeNode(current.selected);
      }
    };
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, [solo, alignOpen]);

  function refreshPreview(key: string) {
    previewCache.current.delete(key);
    setPreviews((previous) => {
      const next = new Map(previous);
      next.delete(key);
      return next;
    });
    setRetry((value) => value + 1);
  }

  async function relink(entry: SceneNode, model: SceneSource) {
    setError("");
    try {
      const replacement = await open({ multiple: false, filters: [PLY_FILTER] });
      if (typeof replacement !== "string") return;
      await invoke("relink_scene_model", { sha256: model.sha256, path: replacement });
      for (const object of document.nodes.filter((object) => object.revisionId === entry.revisionId)) refreshPreview(previewKey(object));
    } catch (err) {
      setError(String(err));
    }
  }

  function editCrop(entry: SceneNode, crop: Crop | null) {
    if (crop && crop.min.some((min, index) => min > crop.max[index])) {
      setError("裁剪盒的最小值不能大于最大值");
      return;
    }
    setError("");
    changeNode(entry.id, { cropLocal: crop });
  }

  function startResize(side: "left" | "right", startX: number) {
    const initial = side === "left" ? panelWidths.left : panelWidths.right;
    const onMove = (ev: PointerEvent) => {
      const delta = side === "left" ? ev.clientX - startX : startX - ev.clientX;
      setPanelWidths((prev) => ({
        ...prev,
        [side]: side === "left" ? Math.min(340, Math.max(184, initial + delta)) : Math.min(400, Math.max(264, initial + delta)),
      }));
    };
    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  }

  const angle = node ? new Euler().setFromQuaternion(new ThreeQuaternion(...node.rotationXyzw), "XYZ") : null;
  const activeCrop = node && cropDraft?.nodeId === node.id ? cropDraft.crop : node?.cropLocal ?? null;
  const selectedViewObject = node ? viewObjects.find((v) => v.node.id === node.id) : undefined;
  const alignCandidates: ViewObject[] = selectedViewObject ? viewObjects.filter((v) => v.node.id !== selectedViewObject.node.id) : [];
  const defaultAlignRefId = (document.referenceNodeId && alignCandidates.some((c) => c.node.id === document.referenceNodeId))
    ? document.referenceNodeId
    : alignCandidates[0]?.node.id ?? "";
  const sourceUpdate = source ? updates.get(source.revisionId) : undefined;
  const showUpdateNotice = Boolean(sourceUpdate && !dismissedUpdates.includes(source!.revisionId));
  const readyAssets = props.assets.filter((asset) => !asset.error && [asset.name, asset.projectName, asset.version]
    .some((v) => v?.toLowerCase().includes(drawerSearch.trim().toLowerCase())));

  const gridCols = window.innerWidth >= 1200
    ? `${objectPanel ? panelWidths.left : 0}px minmax(0, 1fr) ${panelWidths.right}px`
    : undefined;

  return <section className={"scene-editor" + (objectPanel ? "" : " scene-objects-collapsed") + (drawer ? " scene-drawer-open" : "")}
    style={gridCols ? { gridTemplateColumns: gridCols } : undefined}>
    <header className="workbench-bar scene-toolbar">
      <button className="icon-btn" onClick={props.onScenes}>场景列表</button>
      <span className="scene-document-title" title={path ?? document.name}>{document.name}{props.dirty ? " *" : ""}</span>
      <div className="scene-tool-group">
        <button className="mini-btn" disabled={!props.canUndo} onClick={props.onUndo}>撤销</button>
        <button className="mini-btn" disabled={!props.canRedo} onClick={props.onRedo}>重做</button>
      </div>
      <div className="scene-tool-group">
        {TOOLS.map(({ id, label, icon: Icon }) => <button key={id} className="icon-btn" aria-label={label}
          aria-pressed={tool === id} title={label} onClick={() => { setTool(id); if (id !== "select") setWalkMode(false); }}><Icon size={15} /></button>)}
        <button className="icon-btn" aria-label="对象裁剪" title="对象裁剪" aria-pressed={tool === "crop"} disabled={!node}
          onClick={() => {
            setWalkMode(false);
            setTool("crop");
            if (node && !cropDraft && preview?.result) {
              const b = preview.result.fullBounds;
              setCropDraft({ nodeId: node.id, crop: node.cropLocal ?? { min: [b.minX, b.minY, b.minZ], max: [b.maxX, b.maxY, b.maxZ] } });
            }
            window.document.getElementById("scene-crop")?.focus();
          }}><BoxSelect size={15} /></button>
        <button className="icon-btn" aria-label="对应点对齐" title="对应点对齐"
          disabled={!selectedViewObject || selectedViewObject.node.locked || alignCandidates.length === 0}
          onClick={() => setAlignOpen(true)}><GitCompareArrows size={15} /></button>
      </div>
      <div className="scene-toolbar-spacer" />
      <button className="icon-btn" disabled={props.saving} onClick={() => props.onSave(true)}>另存为</button>
      <button className="icon-btn" disabled={props.saving} onClick={() => props.onSave()}>{props.saving ? "正在保存…" : "保存场景"}</button>
      <button className="primary-btn" disabled={!document.nodes.length} onClick={props.onExport}>导出合并 PLY</button>
    </header>
    <aside className="scene-object-panel">
      <div className="scene-panel-resizer right" title="拖动调整对象栏宽度" onPointerDown={(e) => startResize("left", e.clientX)} />
      <div className="workbench-actions"><strong>对象</strong><span className="scene-toolbar-spacer" />
        <button className="mini-btn" onClick={() => props.onBrowse()}>添加模型</button>
      </div>
      <input type="search" placeholder="搜索对象" aria-label="搜索对象" value={filter} onChange={(event) => setFilter(event.target.value)} />
      <div className="scene-object-list">
        {visibleNodes.map((entry) => {
          const state = previews.get(previewKey(entry));
          return <div className={"scene-object-row" + (selected === entry.id ? " selected" : "")} key={entry.id}>
            <button className="scene-object-label" onClick={() => props.onSelect(entry.id)}
              onDoubleClick={() => setFocus({ id: entry.id, preset: "iso" })} title={entry.name}>
              <span>{entry.name}</span><small>{[
                document.referenceNodeId === entry.id ? "参考" : "", unloaded.includes(entry.id) ? "预览已卸载" :
                  state?.error ? "修订不可用" : !state ? "正在读取" : !state.result?.model.pointCount ? "裁剪后为空" : "",
              ].filter(Boolean).join(" · ")}</small>
            </button>
            <button className="icon-btn" title={entry.visible ? "隐藏" : "显示"} aria-label={entry.visible ? "隐藏" : "显示"}
              onClick={() => { setSolo(null); changeNode(entry.id, { visible: !entry.visible }); }}>
              {entry.visible ? <Eye size={15} /> : <EyeOff size={15} />}
            </button>
            <button className="icon-btn" title={entry.locked ? "解锁" : "锁定"} aria-label={entry.locked ? "解锁" : "锁定"} onClick={() =>
              props.onChange({ ...patchNode(document, entry.id, { locked: !entry.locked }),
                referenceNodeId: entry.id === document.referenceNodeId ? null : document.referenceNodeId })}>
              {entry.locked ? <Lock size={14} /> : <Unlock size={14} />}
            </button>
          </div>;
        })}
      </div>
    </aside>
    <div className="scene-view-panel"
      onDragOver={(event) => { if (event.dataTransfer.types.includes("application/x-3dgs-asset")) event.preventDefault(); }}
      onDrop={(event) => {
        const assetId = event.dataTransfer.getData("application/x-3dgs-asset");
        if (assetId) { event.preventDefault(); props.onAddAsset(assetId); }
      }}>
      <div className="scene-view-actions">
        <button className="mini-btn" aria-expanded={objectPanel} onClick={() => showObjectPanel((open) => !open)}>对象</button>
        <select aria-label="切换视角" value={viewPreset} onChange={(event) => {
          const preset = event.target.value as ViewPreset;
          setViewPreset(preset);
          setFocus({ preset });
        }}>
          <option value="iso">透视</option><option value="front">正视</option><option value="top">俯视</option><option value="side">侧视</option>
        </select>
        <select aria-label="操作坐标轴" value={space} onChange={(event) => setSpace(event.target.value === "world" ? "world" : "local")}>
          <option value="world">世界轴</option><option value="local">局部轴</option>
        </select>
        <select aria-label="视口背景" value={bgColor} onChange={(event) => setBgColor(event.target.value)}>
          {BG_PRESETS.map((preset) => <option key={preset.value} value={preset.value}>{preset.label}</option>)}
        </select>
        <button className="mini-btn" aria-pressed={grid} onClick={() => setGrid((enabled) => !enabled)}>网格</button>
        <button className="mini-btn" aria-pressed={walkMode} disabled={tool !== "select"} title="WASD 第一人称漫游"
          onClick={() => setWalkMode((enabled) => !enabled)}><Footprints size={13} /> 漫游</button>
        <button className="mini-btn" disabled={!node} onClick={() => setFocus({ id: node?.id, preset: viewPreset })}><Crosshair size={13} /> 聚焦</button>
        <button className="mini-btn" onClick={() => setFocus({ preset: viewPreset })}>全景</button>
      </div>
      {props.port && viewObjects.length > 0 ?
        <SceneCanvas port={props.port} objects={viewObjects} selected={selected} tool={tool} space={space} pivot={pivot}
          showGrid={grid} bgColor={bgColor} walkMode={walkMode} cropDraft={cropDraft} focus={focus} camera={props.camera}
          onSelect={props.onSelect} onTransform={changeNode} onCameraChange={props.onCameraChange} />
        : <div className="scene-workbench-empty">
          {pending ? "正在读取模型修订…" : document.nodes.length ? "当前没有可预览的对象" : <button className="primary-btn" onClick={() => props.onBrowse()}>从模型库添加对象</button>}
        </div>}
    </div>
    <aside className="scene-properties">
      <div className="scene-panel-resizer left" title="拖动调整属性栏宽度" onPointerDown={(e) => startResize("right", e.clientX)} />
      {node ? <>
        <NameField label="对象名称" value={node.name} onCommit={(name) => changeNode(node.id, { name })} />
        <div className="scene-source" title={source?.pathHint ?? ""}>{source?.name}<br /><code title={source?.sha256}>{source?.sha256.slice(0, 12)}</code></div>
        {showUpdateNotice && sourceUpdate && (
          <div className="scene-update-notice" role="status">
            <div>
              <strong>发现更新版本</strong>
              <p>模型库当前为 {sourceUpdate.latestSteps !== null ? `${sourceUpdate.latestSteps.toLocaleString()} 步 · ` : ""}{sourceUpdate.latestPointCount.toLocaleString()} 点</p>
            </div>
            <div className="workbench-actions">
              <button className="mini-btn" disabled={node.locked} onClick={() => props.onReplaceRevision(node.id, sourceUpdate.latestAssetId)}>换用新修订</button>
              <button className="mini-btn" onClick={() => setDismissedUpdates((prev) => [...prev, source!.revisionId])}>保留原修订</button>
            </div>
          </div>
        )}
        {preview?.error && <p className="workbench-error" role="alert">{preview.error}</p>}
        {error && <p className="workbench-error" role="alert">{error}</p>}
        <div className="workbench-actions">
          <button className="mini-btn" disabled={document.referenceNodeId === node.id} onClick={() =>
            props.onChange({ ...patchNode(document, node.id, { locked: true }), referenceNodeId: node.id })}>设为参考</button>
          <button className="mini-btn" aria-pressed={solo === node.id} onClick={() => setSolo(solo === node.id ? null : node.id)}>单独显示</button>
          <button className="mini-btn" onClick={() => setUnloaded((previous) => previous.includes(node.id)
            ? previous.filter((id) => id !== node.id) : [...previous, node.id])}>{unloaded.includes(node.id) ? "加载预览" : "卸载预览"}</button>
        </div>
        <fieldset className="scene-node-controls" disabled={node.locked}>
          <legend>变换 {node.locked ? "· 已锁定" : ""}</legend>
          <TripleField label="位置" value={node.position} onCommit={(position) => changeNode(node.id, { position })} />
          <TripleField label="旋转（°）" value={[angle!.x, angle!.y, angle!.z].map(MathUtils.radToDeg) as Vector} onCommit={(values) => {
            const rotationXyzw = new ThreeQuaternion().setFromEuler(new Euler(...values.map(MathUtils.degToRad) as Vector, "XYZ")).toArray();
            changeNode(node.id, { rotationXyzw, position: pivotAdjustedTransform(node, preview?.result, pivot, rotationXyzw, node.scale) });
          }} />
          <div className="scene-vector">
            <NumberField label="比例" value={node.scale} onCommit={(scale) => {
              if (scale > 0) { setError(""); changeNode(node.id, { scale, position: pivotAdjustedTransform(node, preview?.result, pivot, node.rotationXyzw, scale) }); }
              else setError("比例必须大于 0");
            }} />
            <label className="scene-number"><span>枢轴</span><select value={pivot} onChange={(event) => setPivot(event.target.value === "origin" ? "origin" : "center")}>
              <option value="center">模型中心</option><option value="origin">模型原点</option>
            </select></label>
          </div>
          <button className="mini-btn" onClick={() => changeNode(node.id, { position: [0, 0, 0], rotationXyzw: [0, 0, 0, 1], scale: 1 })}>重置变换</button>
        </fieldset>
        <fieldset className="scene-node-controls" disabled={node.locked}>
          <legend>局部裁剪</legend>
          <label className="workbench-checkbox"><input id="scene-crop" type="checkbox" checked={Boolean(activeCrop)}
            disabled={!activeCrop && !preview?.result} onChange={(event) => {
              const b = preview?.result?.fullBounds;
              if (event.target.checked && b) {
                setCropDraft({ nodeId: node.id, crop: { min: [b.minX, b.minY, b.minZ], max: [b.maxX, b.maxY, b.maxZ] } });
              } else {
                setCropDraft(null);
                if (node.cropLocal) editCrop(node, null);
              }
            }} /> 启用裁剪盒</label>
          {activeCrop && <>
            <TripleField label="最小坐标" value={activeCrop.min} onCommit={(min) => setCropDraft({ nodeId: node.id, crop: { min, max: activeCrop.max } })} />
            <TripleField label="最大坐标" value={activeCrop.max} onCommit={(max) => setCropDraft({ nodeId: node.id, crop: { min: activeCrop.min, max } })} />
            <div className="workbench-actions">
              <button className="mini-btn" disabled={!cropDraft} onClick={() => { if (cropDraft) { editCrop(node, cropDraft.crop); setCropDraft(null); } }}>应用裁剪</button>
              <button className="mini-btn" disabled={!cropDraft} onClick={() => setCropDraft(null)}>取消预览</button>
              <button className="mini-btn" disabled={!node.cropLocal} onClick={() => { setCropDraft(null); editCrop(node, null); }}>清除裁剪</button>
            </div>
          </>}
        </fieldset>
        <div className="workbench-actions">
          <button className="mini-btn" onClick={() => props.onBrowse(node.id)} disabled={node.locked}>替换修订</button>
          {source && <button className="mini-btn" onClick={() => void relink(node, source)}>重新定位</button>}
          {preview?.error && <button className="mini-btn" onClick={() => refreshPreview(previewKey(node))}>重试</button>}
          <button className="mini-btn" onClick={() => {
            const duplicate = { ...node, id: crypto.randomUUID(), locked: false, name: node.name + " 副本" };
            props.onChange({ ...document, nodes: [...document.nodes, duplicate] });
            props.onSelect(duplicate.id);
          }}>复制</button>
          <button className="mini-btn" disabled={node.locked} onClick={() => removeNode(node.id)}>移除</button>
        </div>
      </> : <>
        <NameField label="场景名称" value={document.name} onCommit={(name) => props.onChange({ ...document, name })} />
        <p>{document.nodes.length} 个对象</p>
        <div className="workbench-actions">
          <button className="icon-btn" onClick={() => props.onBrowse()}>添加模型</button>
          <button className="mini-btn" onClick={() => setPanelWidths({ left: 232, right: 304 })}>恢复默认布局</button>
        </div>
      </>}
    </aside>
    {drawer && <section className="scene-drawer" aria-label="场景底部抽屉">
      {drawer === "library" && <div className="scene-drawer-body">
        <div className="scene-drawer-bar">
          <input type="search" placeholder="搜索模型添加到当前场景…" value={drawerSearch} onChange={(e) => setDrawerSearch(e.target.value)} />
          <button className="mini-btn" onClick={props.onRefreshAssets}>刷新</button>
          <button className="mini-btn" onClick={() => props.onBrowse()}>打开完整模型库</button>
          <span className="workbench-path">提示：可点击添加，或直接拖拽到视口</span>
        </div>
        <div className="scene-drawer-cards">
          {readyAssets.map((asset) => (
            <div key={asset.id} className="scene-drawer-card" draggable
              onDragStart={(e) => e.dataTransfer.setData("application/x-3dgs-asset", asset.id)}>
              <div>
                <strong>{asset.projectName ? `${asset.projectName} · ${asset.name}` : asset.name}</strong>
                <small>{asset.info ? `${asset.info.pointCount.toLocaleString()} 点 · ${formatBytes(asset.info.bytes)}` : ""}</small>
              </div>
              <button className="mini-btn" onClick={() => props.onAddAsset(asset.id)}>添加</button>
            </div>
          ))}
          {!readyAssets.length && <p className="workbench-path">没有匹配的可用模型。</p>}
        </div>
      </div>}
      {drawer === "tasks" && <div className="scene-drawer-body">
        <p>{props.runningStage ? `当前运行阶段：${props.runningStage}` : "当前没有后台运行任务。"}</p>
        <p className="workbench-path">状态：{props.statusText}</p>
      </div>}
      {drawer === "logs" && <div className="scene-drawer-body scene-drawer-logs">
        {props.logs.length ? props.logs.slice(-80).map((entry, idx) => (
          <div key={idx} className="workbench-path">[{entry.stage}] {entry.line}</div>
        )) : <p className="workbench-path">暂无运行日志。</p>}
      </div>}
    </section>}
    <footer className="scene-status">
      {([["library", "模型库"], ["tasks", "任务"], ["logs", "日志"]] as const).map(([key, label]) => (
        <button key={key} className="mini-btn" aria-expanded={drawer === key}
          onClick={() => setDrawer((prev) => prev === key ? null : key)}>
          {label} {drawer === key ? <ChevronDown size={12} /> : <ChevronUp size={12} />}
        </button>
      ))}
      <span>可见 {document.nodes.filter((entry) => entry.visible).length} / {document.nodes.length}</span>
      <span>预览 {viewObjects.filter(({ node }) => node.visible).reduce((total, { preview }) => total + preview.model.pointCount, 0).toLocaleString()} 点</span>
      <span>场景单位</span>
      {pending && <span role="status">正在读取修订…</span>}
      {solo && <button className="mini-btn" onClick={() => setSolo(null)}>退出单独显示</button>}
      {props.dirty && <span>已修改</span>}
    </footer>
    {alignOpen && props.port && selectedViewObject && alignCandidates.length > 0 && (
      <PointPairAlignModal port={props.port} target={selectedViewObject} candidates={alignCandidates}
        initialReferenceId={defaultAlignRefId}
        onApply={(patch) => { changeNode(selectedViewObject.node.id, patch); setAlignOpen(false); }}
        onClose={() => setAlignOpen(false)} />
    )}
  </section>;
}

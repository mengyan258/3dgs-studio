import { PlyBounds } from "../types";

export type Vector = [number, number, number];
export type Quaternion = [number, number, number, number];
export type Crop = { min: Vector; max: Vector };
export type Camera = { position: Vector; target: Vector; up: Vector };

export interface SceneSource {
  assetId: string;
  revisionId: string;
  sha256: string;
  name: string;
  projectId: string | null;
  modelUid: string | null;
  pathHint: string | null;
}

export interface SceneNode {
  id: string;
  revisionId: string;
  name: string;
  position: Vector;
  rotationXyzw: Quaternion;
  scale: number;
  visible: boolean;
  locked: boolean;
  cropLocal: Crop | null;
}

export interface SceneDocument {
  schemaVersion: 1;
  sceneId: string;
  name: string;
  referenceNodeId: string | null;
  sources: SceneSource[];
  nodes: SceneNode[];
  camera: Camera | null;
}

export interface SceneEntry {
  sceneId: string;
  name: string;
  path: string;
  updatedAt: string;
  exists?: boolean;
}

export interface OpenedScene {
  document: SceneDocument;
  path: string;
  fingerprint: string;
  indexWarning: string | null;
}

export interface ModelInfo {
  pointCount: number;
  bytes: number;
  shDegree: number;
}

export interface ModelAsset {
  id: string;
  name: string;
  path: string;
  kind: "project" | "external" | "merged";
  projectId: string | null;
  projectDir: string | null;
  projectName: string | null;
  modelUid: string | null;
  version: string | null;
  steps: number | null;
  updatedAt: string;
  provenance: string | null;
  info: ModelInfo | null;
  error: string | null;
}

export interface SceneReferenceInfo {
  sceneId: string;
  sceneName: string;
  scenePath: string;
  nodeId: string;
  sha256: string;
  bytes: number;
  pinned: boolean;
}

export interface AssetReferenceImpact {
  targetName: string;
  scenes: SceneReferenceInfo[];
  totalBytes: number;
  unpinnedBytes: number;
}

export interface SourceUpdateInfo {
  revisionId: string;
  latestAssetId: string;
  latestName: string;
  latestSteps: number | null;
  latestPointCount: number;
  latestBytes: number;
  latestUpdatedAt: string;
}

export interface PointPair {
  source: Vector;
  target: Vector;
}

export interface AlignmentResult {
  position: Vector;
  rotationXyzw: Quaternion;
  scale: number;
  residuals: number[];
  rmse: number;
}

export interface PreviewModel {
  path: string;
  fullBounds: PlyBounds;
  model: ModelInfo;
}

export interface ExportResult {
  path: string;
  pointCount: number;
  bytes: number;
  indexWarning: string | null;
}

export function newNode(source: SceneSource): SceneNode {
  return {
    id: crypto.randomUUID(), revisionId: source.revisionId, name: source.name,
    position: [0, 0, 0], rotationXyzw: [0, 0, 0, 1], scale: 1, visible: true,
    locked: false, cropLocal: null,
  };
}

export function addSources(document: SceneDocument, sources: SceneSource[], referenceIndex: number | null = 0): SceneDocument {
  const revisions = new Map(document.sources.map((source) => [source.revisionId, source]));
  sources.forEach((source) => revisions.set(source.revisionId, source));
  const nodes = [...document.nodes, ...sources.map(newNode)];
  const reference = !document.nodes.length && nodes.length > 1 && referenceIndex !== null ? nodes[referenceIndex] : undefined;
  if (reference) reference.locked = true;
  return { ...document, sources: [...revisions.values()], nodes, referenceNodeId: reference?.id ?? document.referenceNodeId };
}

export function newScene(sources: SceneSource[] = [], referenceIndex: number | null = 0): SceneDocument {
  return addSources({
    schemaVersion: 1, sceneId: crypto.randomUUID(), name: "未命名场景", referenceNodeId: null,
    sources: [], nodes: [], camera: null,
  }, sources, referenceIndex);
}

export function patchNode(document: SceneDocument, id: string, patch: Partial<SceneNode>): SceneDocument {
  return { ...document, nodes: document.nodes.map((node) => node.id === id ? { ...node, ...patch } : node) };
}

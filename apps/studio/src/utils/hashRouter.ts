import { WorkspaceModule } from "../types";

export type ProcessTab = "crop" | "filter" | "transform" | "stats";

export interface HubRoute {
  page: "hub";
}

export interface WorkspaceRoute {
  page: "workspace";
  dir: string;
  module: WorkspaceModule;
  model?: string;
  batch?: string;
  sub?: ProcessTab;
}

export type AppRoute = HubRoute | WorkspaceRoute | { page: "training" | "library" | "scenes" } | { page: "scene"; id: string };

const VALID_MODULES = new Set<WorkspaceModule>([
  "overview",
  "assets",
  "colmap",
  "masks",
  "train",
  "scene",
  "process",
  "export",
]);

const VALID_PROCESS_TABS = new Set<ProcessTab>([
  "crop",
  "filter",
  "transform",
  "stats",
]);

export function parseHashRoute(rawHash: string = window.location.hash): AppRoute {
  const cleaned = rawHash.startsWith("#") ? rawHash.slice(1) : rawHash;
  const path = cleaned.split("?")[0];
  if (path === "/training") return { page: "training" };
  if (path === "/library") return { page: "library" };
  if (path === "/scenes") return { page: "scenes" };
  const scene = /^\/scenes\/([a-zA-Z0-9_-]{1,128})$/.exec(path);
  if (scene) return { page: "scene", id: scene[1] };
  if (path !== "/workspace") {
    return { page: "hub" };
  }

  const qIdx = cleaned.indexOf("?");
  const queryStr = qIdx >= 0 ? cleaned.slice(qIdx + 1) : "";
  const params = new URLSearchParams(queryStr);
  const dir = params.get("dir")?.trim() ?? "";
  if (!dir) {
    return { page: "hub" };
  }

  const rawMod = params.get("module");
  const modParam = (rawMod === "geometry" ? "colmap" : rawMod) as WorkspaceModule | null;
  const module: WorkspaceModule =
    modParam && VALID_MODULES.has(modParam) ? modParam : "overview";

  const subParam = params.get("sub") as ProcessTab | null;
  const sub: ProcessTab | undefined =
    subParam && VALID_PROCESS_TABS.has(subParam) ? subParam : undefined;

  const model = params.get("model")?.trim() || undefined;
  const batch = params.get("batch")?.trim() || undefined;

  return {
    page: "workspace",
    dir,
    module,
    model,
    batch,
    sub,
  };
}

export function buildHashFromRoute(route: AppRoute): string {
  if (route.page === "hub") {
    return "#/";
  }
  if (route.page === "scene") return "#/scenes/" + route.id;
  if (route.page !== "workspace") return "#/" + route.page;
  const params = new URLSearchParams();
  params.set("dir", route.dir);
  params.set("module", route.module);
  if (route.model) params.set("model", route.model);
  if (route.batch) params.set("batch", route.batch);
  if (route.sub && route.module === "process") params.set("sub", route.sub);
  return `#/workspace?${params.toString()}`;
}

export function navigateHash(route: AppRoute, replace = false) {
  const nextHash = buildHashFromRoute(route);
  if (window.location.hash === nextHash) return;
  if (replace) {
    window.history.replaceState(null, "", nextHash);
  } else {
    window.location.hash = nextHash;
  }
}

/// <reference types="vite/client" />
/// <reference types="@webgpu/types" />

declare module "@mkkellogg/gaussian-splats-3d" {
  import * as THREE from "three";

  export interface ViewerOptions {
    rootElement?: HTMLElement;
    threeScene?: THREE.Scene;
    cameraUp?: [number, number, number];
    initialCameraPosition?: [number, number, number];
    initialCameraLookAt?: [number, number, number];
    sharedMemoryForWorkers?: boolean;
    selfDrivenMode?: boolean;
    useBuiltInControls?: boolean;
    [key: string]: unknown;
  }

  export const SceneFormat: {
    readonly Splat: 0;
    readonly KSplat: 1;
    readonly Ply: 2;
    readonly Spz: 3;
  };

  export class Viewer {
    constructor(options?: ViewerOptions);
    addSplatScene(
      path: string,
      options?: {
        format?: number;
        splatAlphaRemovalThreshold?: number;
        showLoadingUI?: boolean;
        [key: string]: unknown;
      }
    ): Promise<void>;
    addSplatScenes(
      scenes: Array<{ path: string; format?: number; splatAlphaRemovalThreshold?: number }>,
      showLoadingUI?: boolean,
      onProgress?: (percent: number) => void,
    ): Promise<void>;
    start(): void;
    stop(): void;
    dispose(): Promise<void>;
  }
}

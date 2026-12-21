import { MathUtils, Matrix4, PerspectiveCamera, Sphere, WebGPUCoordinateSystem } from "three";
import { ColmapSparseSnapshot } from "../types";
import type { CoordMode } from "../utils/splatViewerUtils";
import { DecodedPreviewFrame } from "./previewProtocol";

const SPLAT_SHADER = /* wgsl */ `
struct Uniforms {
  view_proj: mat4x4<f32>,
  world_xform: mat4x4<f32>,
  inv_screen: vec2<f32>,
  point_radius_px: f32,
  adaptive_mode: f32,
  transforms_stride: u32,
  sh_stride: u32,
  focal_y_px: f32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> transforms: array<f32>;
@group(0) @binding(2) var<storage, read> sh_coeffs: array<f32>;
@group(0) @binding(3) var<storage, read> raw_opacities: array<f32>;

const SH_C0: f32 = 0.28209479177387814;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) color: vec3<f32>,
  @location(2) alpha: f32,
};

fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-clamp(x, -20.0, 20.0)));
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
  var out: VsOut;
  let tbase = ii * u.transforms_stride;
  let local_pos = vec3<f32>(transforms[tbase], transforms[tbase + 1u], transforms[tbase + 2u]);
  let world_pos = (u.world_xform * vec4<f32>(local_pos, 1.0)).xyz;
  let clip = u.view_proj * vec4<f32>(world_pos, 1.0);

  if (clip.w <= 0.001) {
    out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    out.alpha = 0.0;
    return out;
  }

  let alpha = sigmoid(raw_opacities[ii]);
  if (alpha < 0.008) {
    out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    out.alpha = 0.0;
    return out;
  }

  let sbase = ii * u.sh_stride;
  let sh0 = vec3<f32>(sh_coeffs[sbase], sh_coeffs[sbase + 1u], sh_coeffs[sbase + 2u]);
  let color = clamp(vec3<f32>(0.5) + SH_C0 * sh0, vec3<f32>(0.0), vec3<f32>(1.0));

  var radius_px = u.point_radius_px;
  if (u.adaptive_mode > 0.5) {
    let sx = exp(clamp(transforms[tbase + 7u], -10.0, 4.0));
    let sy = exp(clamp(transforms[tbase + 8u], -10.0, 4.0));
    let sz = exp(clamp(transforms[tbase + 9u], -10.0, 4.0));
    let world_r = max(sx, max(sy, sz));
    let proj_r = (world_r * u.focal_y_px) / clip.w;
    radius_px = clamp(proj_r * 1.4, 1.4, max(u.point_radius_px * 3.0, 14.0));
  }

  let corner = vec2<f32>(
    f32((vi & 1u) * 2u) - 1.0,
    f32(((vi >> 1u) & 1u) * 2u) - 1.0,
  );
  let offset = corner * radius_px * 2.0 * u.inv_screen * clip.w;

  out.pos = vec4<f32>(clip.xy + offset, clip.z, clip.w);
  out.uv = corner;
  out.color = color;
  out.alpha = alpha;
  return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.uv, in.uv);
  if (r2 > 1.0) { discard; }
  let falloff = exp(-2.2 * r2) * (1.0 - r2);
  let a = clamp(in.alpha * falloff, 0.0, 1.0);
  return vec4<f32>(in.color * a, a);
}
`;

const LINE_SHADER = /* wgsl */ `
struct LineUniforms {
  view_proj: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> u: LineUniforms;

struct VsIn {
  @location(0) pos: vec3<f32>,
  @location(1) color: vec4<f32>,
};
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
};

@vertex
fn vs(in: VsIn) -> VsOut {
  var out: VsOut;
  out.pos = u.view_proj * vec4<f32>(in.pos, 1.0);
  out.color = in.color;
  return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
  return in.color;
}
`;

const SPARSE_SHADER = /* wgsl */ `
struct SparseUniforms {
  view_proj: mat4x4<f32>,
  world_xform: mat4x4<f32>,
  inv_screen: vec2<f32>,
  point_px: f32,
  _pad: f32,
};
@group(0) @binding(0) var<uniform> u: SparseUniforms;
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> colors: array<vec4<f32>>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) color: vec3<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
  var out: VsOut;
  let wp = (u.world_xform * vec4<f32>(points[ii].xyz, 1.0)).xyz;
  let clip = u.view_proj * vec4<f32>(wp, 1.0);
  if (clip.w <= 0.001) {
    out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    return out;
  }
  let corner = vec2<f32>(
    f32((vi & 1u) * 2u) - 1.0,
    f32(((vi >> 1u) & 1u) * 2u) - 1.0,
  );
  let offset = corner * u.point_px * 2.0 * u.inv_screen * clip.w;
  out.pos = vec4<f32>(clip.xy + offset, clip.z, clip.w);
  out.uv = corner;
  out.color = colors[ii].xyz;
  return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.uv, in.uv);
  if (r2 > 1.0) { discard; }
  let a = (1.0 - r2) * 0.72;
  return vec4<f32>(in.color * a, a);
}
`;

export interface SplatGpuBinding {
  transforms: GPUBuffer;
  shCoeffs: GPUBuffer;
  rawOpacities: GPUBuffer;
  count: number;
  shStride: number;
}

const SPLAT_UNIFORM_BYTES = 160;
const LINE_UNIFORM_BYTES = 64;
const SPARSE_UNIFORM_BYTES = 144;

export class WebGpuSplatRenderer {
  private context: GPUCanvasContext;
  private format: GPUTextureFormat;
  private splatPipeline: GPURenderPipeline;
  private splatUniformBuffer: GPUBuffer;
  private splatBindGroup: GPUBindGroup | null = null;
  private currentSplat: SplatGpuBinding | null = null;

  private linePipeline: GPURenderPipeline;
  private lineUniformBuffer: GPUBuffer;
  private lineBindGroup: GPUBindGroup;
  private gridVertexBuffer: GPUBuffer;
  private gridVertexCount = 0;

  private sparsePipeline: GPURenderPipeline;
  private sparseUniformBuffer: GPUBuffer;
  private sparsePosBuffer: GPUBuffer | null = null;
  private sparseColBuffer: GPUBuffer | null = null;
  private sparseBindGroup: GPUBindGroup | null = null;
  private sparseCount = 0;

  private previewTransformsBuffer: GPUBuffer | null = null;
  private previewShBuffer: GPUBuffer | null = null;
  private previewOpacityBuffer: GPUBuffer | null = null;
  private previewTransformsCap = 0;
  private previewShCap = 0;
  private previewOpacityCap = 0;
  private previewPackedTransforms: Float32Array | null = null;

  private coordMode: CoordMode = "y-down";
  private flipX180 = false;
  pointRadiusPx = 3.5;
  adaptiveSplatSize = true;

  readonly camera = new PerspectiveCamera(50, 1, 0.02, 300);
  private readonly viewProjection = new Matrix4();
  private readonly viewProjectionUniform = new Float32Array(16);

  constructor(
    private device: GPUDevice,
    private canvas: HTMLCanvasElement
  ) {
    this.camera.coordinateSystem = WebGPUCoordinateSystem;
    this.camera.updateProjectionMatrix();
    const ctx = canvas.getContext("webgpu");
    if (!ctx) {
      throw new Error("WebGPU canvas 上下文初始化失败 (canvas.getContext('webgpu') 返回 null)");
    }
    this.context = ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device,
      format: this.format,
      alphaMode: "opaque",
    });

    const splatModule = device.createShaderModule({ code: SPLAT_SHADER });
    this.splatPipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: splatModule, entryPoint: "vs" },
      fragment: {
        module: splatModule,
        entryPoint: "fs",
        targets: [
          {
            format: this.format,
            blend: {
              color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-strip" },
    });

    this.splatUniformBuffer = device.createBuffer({
      size: SPLAT_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const lineModule = device.createShaderModule({ code: LINE_SHADER });
    this.linePipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: {
        module: lineModule,
        entryPoint: "vs",
        buffers: [
          {
            arrayStride: 28,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x4" },
            ],
          },
        ],
      },
      fragment: {
        module: lineModule,
        entryPoint: "fs",
        targets: [
          {
            format: this.format,
            blend: {
              color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
            },
          },
        ],
      },
      primitive: { topology: "line-list" },
    });

    this.lineUniformBuffer = device.createBuffer({
      size: LINE_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.lineBindGroup = device.createBindGroup({
      layout: this.linePipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.lineUniformBuffer } }],
    });

    const gridData = buildGridVertices(10, 20);
    this.gridVertexCount = gridData.length / 7;
    this.gridVertexBuffer = device.createBuffer({
      size: gridData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.gridVertexBuffer, 0, gridData as Float32Array<ArrayBuffer>);

    const sparseModule = device.createShaderModule({ code: SPARSE_SHADER });
    this.sparsePipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: sparseModule, entryPoint: "vs" },
      fragment: {
        module: sparseModule,
        entryPoint: "fs",
        targets: [
          {
            format: this.format,
            blend: {
              color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-strip" },
    });
    this.sparseUniformBuffer = device.createBuffer({
      size: SPARSE_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  setOrientation(coordMode: CoordMode, flipX180: boolean) {
    this.coordMode = coordMode;
    this.flipX180 = flipX180;
  }

  setSparseSnapshot(snapshot: ColmapSparseSnapshot | null) {
    this.sparsePosBuffer?.destroy();
    this.sparseColBuffer?.destroy();
    this.sparsePosBuffer = null;
    this.sparseColBuffer = null;
    this.sparseBindGroup = null;
    this.sparseCount = 0;

    if (!snapshot || snapshot.positions.length < 3) return;
    const count = Math.floor(snapshot.positions.length / 3);
    const pos4 = new Float32Array(count * 4);
    const col4 = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) {
      pos4[i * 4] = snapshot.positions[i * 3];
      pos4[i * 4 + 1] = snapshot.positions[i * 3 + 1];
      pos4[i * 4 + 2] = snapshot.positions[i * 3 + 2];
      pos4[i * 4 + 3] = 1;
      const r = snapshot.colors[i * 3] ?? 180;
      const g = snapshot.colors[i * 3 + 1] ?? 200;
      const b = snapshot.colors[i * 3 + 2] ?? 220;
      col4[i * 4] = r / 255;
      col4[i * 4 + 1] = g / 255;
      col4[i * 4 + 2] = b / 255;
      col4[i * 4 + 3] = 1;
    }

    this.sparsePosBuffer = this.device.createBuffer({
      size: pos4.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.sparsePosBuffer, 0, pos4);

    this.sparseColBuffer = this.device.createBuffer({
      size: col4.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.sparseColBuffer, 0, col4);

    this.sparseBindGroup = this.device.createBindGroup({
      layout: this.sparsePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.sparseUniformBuffer } },
        { binding: 1, resource: { buffer: this.sparsePosBuffer } },
        { binding: 2, resource: { buffer: this.sparseColBuffer } },
      ],
    });
    this.sparseCount = count;
  }

  bindSplats(b: SplatGpuBinding | null): void {
    if (!b || b.count <= 0) {
      this.currentSplat = null;
      this.splatBindGroup = null;
      return;
    }
    const same =
      this.currentSplat &&
      this.currentSplat.transforms === b.transforms &&
      this.currentSplat.shCoeffs === b.shCoeffs &&
      this.currentSplat.rawOpacities === b.rawOpacities;

    if (!same) {
      try {
        this.splatBindGroup = this.device.createBindGroup({
          layout: this.splatPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.splatUniformBuffer } },
            { binding: 1, resource: { buffer: b.transforms } },
            { binding: 2, resource: { buffer: b.shCoeffs } },
            { binding: 3, resource: { buffer: b.rawOpacities } },
          ],
        });
      } catch {
        this.splatBindGroup = null;
        this.currentSplat = null;
        return;
      }
    }
    this.currentSplat = b;
  }

  /**
   * Upload a CPU-decoded binary preview snapshot into GPU storage buffers and bind it.
   * Reallocates storage buffers whenever topology/count exceeds current capacity.
   */
  bindCpuPreviewFrame(frame: DecodedPreviewFrame): void {
    const count = frame.header.pointCount;
    if (count <= 0) {
      this.currentSplat = null;
      this.splatBindGroup = null;
      return;
    }

    const neededTransformsFloats = count * 10;
    if (!this.previewPackedTransforms || this.previewPackedTransforms.length < neededTransformsFloats) {
      this.previewPackedTransforms = new Float32Array(neededTransformsFloats);
    }
    const packed = this.previewPackedTransforms;
    const pos = frame.positions;
    const rot = frame.rotationsXyzw;
    const scales = frame.logScales;
    for (let i = 0; i < count; i++) {
      const tb = i * 10;
      const p3 = i * 3;
      const r4 = i * 4;
      packed[tb] = pos[p3];
      packed[tb + 1] = pos[p3 + 1];
      packed[tb + 2] = pos[p3 + 2];
      // Pack as [w, x, y, z] inside transforms[3..7] for internal consistency
      packed[tb + 3] = rot[r4 + 3];
      packed[tb + 4] = rot[r4];
      packed[tb + 5] = rot[r4 + 1];
      packed[tb + 6] = rot[r4 + 2];
      packed[tb + 7] = scales[p3];
      packed[tb + 8] = scales[p3 + 1];
      packed[tb + 9] = scales[p3 + 2];
    }

    const tBytes = count * 10 * 4;
    const shBytes = frame.shCoeffs.byteLength;
    const opBytes = frame.rawOpacities.byteLength;
    let buffersReallocated = false;

    if (!this.previewTransformsBuffer || this.previewTransformsCap < tBytes) {
      this.previewTransformsBuffer?.destroy();
      this.previewTransformsCap = Math.max(tBytes, 1024);
      this.previewTransformsBuffer = this.device.createBuffer({
        size: this.previewTransformsCap,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffersReallocated = true;
    }
    if (!this.previewShBuffer || this.previewShCap < shBytes) {
      this.previewShBuffer?.destroy();
      this.previewShCap = Math.max(shBytes, 1024);
      this.previewShBuffer = this.device.createBuffer({
        size: this.previewShCap,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffersReallocated = true;
    }
    if (!this.previewOpacityBuffer || this.previewOpacityCap < opBytes) {
      this.previewOpacityBuffer?.destroy();
      this.previewOpacityCap = Math.max(opBytes, 1024);
      this.previewOpacityBuffer = this.device.createBuffer({
        size: this.previewOpacityCap,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffersReallocated = true;
    }

    this.device.queue.writeBuffer(
      this.previewTransformsBuffer,
      0,
      packed.buffer as ArrayBuffer,
      0,
      tBytes
    );
    this.device.queue.writeBuffer(
      this.previewShBuffer,
      0,
      frame.shCoeffs.buffer as ArrayBuffer,
      frame.shCoeffs.byteOffset,
      shBytes
    );
    this.device.queue.writeBuffer(
      this.previewOpacityBuffer,
      0,
      frame.rawOpacities.buffer as ArrayBuffer,
      frame.rawOpacities.byteOffset,
      opBytes
    );

    if (buffersReallocated || !this.splatBindGroup) {
      this.splatBindGroup = this.device.createBindGroup({
        layout: this.splatPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.splatUniformBuffer } },
          { binding: 1, resource: { buffer: this.previewTransformsBuffer } },
          { binding: 2, resource: { buffer: this.previewShBuffer } },
          { binding: 3, resource: { buffer: this.previewOpacityBuffer } },
        ],
      });
    }

    this.currentSplat = {
      transforms: this.previewTransformsBuffer,
      shCoeffs: this.previewShBuffer,
      rawOpacities: this.previewOpacityBuffer,
      count,
      shStride: frame.shStride,
    };
  }

  toWorldSphere(sphere: Sphere): Sphere {
    return sphere.clone().applyMatrix4(new Matrix4().fromArray(this.computeWorldTransform()));
  }

  private computeWorldTransform(): Float32Array {
    // Canonical render space is Y-up.
    // COLMAP/Brush native space is Y-down (rotate 180deg around X -> negate Y & Z).
    let flipYZ = this.coordMode === "y-down";
    if (this.flipX180) flipYZ = !flipYZ;
    if (this.coordMode === "z-up") {
      // Rotate -90 deg around X so Z becomes Y
      const m = new Float32Array([
        1, 0, 0, 0,
        0, 0, -1, 0,
        0, 1, 0, 0,
        0, 0, 0, 1,
      ]);
      if (this.flipX180) {
        m[5] = 0;
        m[6] = 1;
        m[9] = -1;
      }
      return m;
    }
    if (flipYZ) {
      return new Float32Array([
        1, 0, 0, 0,
        0, -1, 0, 0,
        0, 0, -1, 0,
        0, 0, 0, 1,
      ]);
    }
    return new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]);
  }

  render(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = Math.max(1, this.canvas.clientWidth | 0);
    const cssH = Math.max(1, this.canvas.clientHeight | 0);
    const w = Math.max(1, Math.min(4096, Math.round(cssW * dpr)));
    const h = Math.max(1, Math.min(4096, Math.round(cssH * dpr)));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    if (this.camera.aspect !== w / h) {
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
    this.camera.updateMatrixWorld();
    this.viewProjection.multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse);
    const viewProj = this.viewProjectionUniform;
    viewProj.set(this.viewProjection.elements);
    const worldXform = this.computeWorldTransform();
    const focalYPx = (0.5 * h) / Math.tan(MathUtils.degToRad(this.camera.getEffectiveFOV() / 2));

    this.device.queue.writeBuffer(this.lineUniformBuffer, 0, viewProj);

    if (this.sparseCount > 0) {
      const sUni = new ArrayBuffer(SPARSE_UNIFORM_BYTES);
      const sf = new Float32Array(sUni);
      sf.set(viewProj, 0);
      sf.set(worldXform, 16);
      sf[32] = 1 / w;
      sf[33] = 1 / h;
      sf[34] = 3.2 * dpr;
      this.device.queue.writeBuffer(this.sparseUniformBuffer, 0, sUni);
    }

    if (this.currentSplat && this.splatBindGroup) {
      const uni = new ArrayBuffer(SPLAT_UNIFORM_BYTES);
      const f32 = new Float32Array(uni);
      const u32 = new Uint32Array(uni);
      f32.set(viewProj, 0);
      f32.set(worldXform, 16);
      f32[32] = 1 / w;
      f32[33] = 1 / h;
      f32[34] = this.pointRadiusPx * dpr;
      f32[35] = this.adaptiveSplatSize ? 1.0 : 0.0;
      u32[36] = 10;
      u32[37] = this.currentSplat.shStride;
      f32[38] = focalYPx;
      u32[39] = 0;
      this.device.queue.writeBuffer(this.splatUniformBuffer, 0, uni);
    }

    let texView: GPUTextureView;
    try {
      texView = this.context.getCurrentTexture().createView();
    } catch {
      return;
    }

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: texView,
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0.043, g: 0.059, b: 0.09, a: 1.0 },
        },
      ],
    });

    // 1. Reference grid
    pass.setPipeline(this.linePipeline);
    pass.setBindGroup(0, this.lineBindGroup);
    pass.setVertexBuffer(0, this.gridVertexBuffer);
    pass.draw(this.gridVertexCount, 1, 0, 0);

    // 2. COLMAP sparse reference cloud (when no splats yet)
    if (!this.currentSplat && this.sparseCount > 0 && this.sparseBindGroup) {
      pass.setPipeline(this.sparsePipeline);
      pass.setBindGroup(0, this.sparseBindGroup);
      pass.draw(4, this.sparseCount, 0, 0);
    }

    // 3. Live Brush GPU Gaussian Splats
    if (this.currentSplat && this.splatBindGroup && this.currentSplat.count > 0) {
      pass.setPipeline(this.splatPipeline);
      pass.setBindGroup(0, this.splatBindGroup);
      pass.draw(4, this.currentSplat.count, 0, 0);
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  dispose(): void {
    this.currentSplat = null;
    this.splatBindGroup = null;
    this.splatUniformBuffer.destroy();
    this.lineUniformBuffer.destroy();
    this.gridVertexBuffer.destroy();
    this.sparseUniformBuffer.destroy();
    this.sparsePosBuffer?.destroy();
    this.sparseColBuffer?.destroy();
    this.previewTransformsBuffer?.destroy();
    this.previewShBuffer?.destroy();
    this.previewOpacityBuffer?.destroy();
    this.previewTransformsBuffer = null;
    this.previewShBuffer = null;
    this.previewOpacityBuffer = null;
    this.previewPackedTransforms = null;
  }
}

function buildGridVertices(halfSize: number, divisions: number): Float32Array {
  const step = (halfSize * 2) / divisions;
  const verts: number[] = [];
  const pushLine = (
    x1: number,
    y1: number,
    z1: number,
    x2: number,
    y2: number,
    z2: number,
    r: number,
    g: number,
    b: number,
    a: number
  ) => {
    verts.push(x1, y1, z1, r, g, b, a, x2, y2, z2, r, g, b, a);
  };
  for (let i = 0; i <= divisions; i++) {
    const p = -halfSize + i * step;
    const isCenter = Math.abs(p) < 1e-4;
    const c = isCenter ? [0.18, 0.28, 0.42, 0.55] : [0.1, 0.14, 0.22, 0.45];
    pushLine(-halfSize, 0, p, halfSize, 0, p, c[0], c[1], c[2], c[3]);
    pushLine(p, 0, -halfSize, p, 0, halfSize, c[0], c[1], c[2], c[3]);
  }
  return new Float32Array(verts);
}

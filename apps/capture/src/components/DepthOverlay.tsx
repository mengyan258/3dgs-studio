import { useEffect, useRef } from "react";
import type { LocalView } from "../types";

type Sweep = NonNullable<LocalView["sweep"]>;
const side = 120;
const vertex = `#version 300 es
void main() {
  vec2 xy = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(xy * 2.0 - 1.0, 0.0, 1.0);
}`;

// Test inverse-depth planes per pixel. A peak must be textured, unique,
// and agree with nearby, geometrically verified landmarks. Uncertain pixels
// stay transparent. This display pass never updates counts in the native map.
const fragment = `#version 300 es
precision highp float;
uniform highp sampler2D stereo;
uniform mat3 warp;
uniform vec3 offset;
uniform vec2 limits;
out vec4 color;

float correlation(vec2 p, vec2 q) {
  vec2 sums = vec2(0.0), squares = vec2(0.0);
  float product = 0.0;
  for(int y=-1; y<=1; ++y) for(int x=-1; x<=1; ++x) {
    vec2 delta = vec2(x, y);
    vec2 v = vec2(texture(stereo, (p + delta + 0.5) / 120.0).r,
                  texture(stereo, (q + delta + 0.5) / 120.0).g);
    sums += v;
    squares += v * v;
    product += v.x * v.y;
  }
  vec2 varSum = squares - sums * sums / 9.0;
  if (min(varSum.x, varSum.y) < 0.012) return -1.0;
  return (product - sums.x * sums.y / 9.0) * inversesqrt(varSum.x * varSum.y);
}

void main() {
  vec2 p = vec2(gl_FragCoord.x - 0.5, 119.5 - gl_FragCoord.y);
  vec2 evidence = texelFetch(stereo, ivec2(p), 0).ba;
  if (evidence.y < 0.1) discard;
  vec3 ray = warp * vec3(p, 1.0);
  float best = -1.0, other = -1.0, depth = 0.0;
  vec2 winner = vec2(-100.0);
  for (int i = 0; i < 24; ++i) {
    float level = float(i) / 23.0;
    vec3 proj = ray + offset * mix(limits.x, limits.y, level);
    if (proj.z <= 0.0) continue;
    vec2 q = proj.xy / proj.z;
    if (any(lessThan(q, vec2(2.0))) || any(greaterThan(q, vec2(117.0)))) continue;
    float score = correlation(p, q);
    if (score > best) {
      if (distance(q, winner) > 1.5) other = max(other, best);
      best = score;
      depth = level;
      winner = q;
    } else if (distance(q, winner) > 1.5) other = max(other, score);
  }
  if (best < 0.88 || best - other < 0.07 || abs(depth - evidence.x) > 0.115) discard;
  vec3 tint = evidence.y > 0.9 ? vec3(0.12, 0.96, 0.60)
            : evidence.y > 0.52 ? vec3(1.0, 0.74, 0.17) : vec3(0.90, 0.95, 1.0);
  color = vec4(tint, 0.21);
}`;

function createRenderer(canvas: HTMLCanvasElement) {
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: false, depth: false, premultipliedAlpha: false });
  if (!gl) return null;
  const program = gl.createProgram();
  if (!program) return null;
  for (const [kind, code] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
    const shader = gl.createShader(kind);
    if (!shader) { gl.deleteProgram(program); return null; }
    gl.shaderSource(shader, code);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) { gl.deleteProgram(program); return null; }
  gl.useProgram(program);
  const tex = gl.createTexture();
  if (!tex) { gl.deleteProgram(program); return null; }
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  const warp = gl.getUniformLocation(program, "warp");
  const offset = gl.getUniformLocation(program, "offset");
  const limits = gl.getUniformLocation(program, "limits");
  const bytes = new Uint8Array(4 * side * side);
  const radius = new Uint8Array(side * side);
  return {
    dispose() { gl.deleteTexture(tex); gl.deleteProgram(program); },
    draw(data: Sweep) {
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (gl.isContextLost()) return;
      radius.fill(26);
      for (let i = 0; i < side * side; i++) {
        bytes[4*i] = data.current[i];
        bytes[4*i+1] = data.reference[i];
        bytes[4*i+3] = 0;
      }
      for (const [cx, cy, depth, views] of data.support) {
        for (let y = Math.max(2, cy - 5); y <= Math.min(117, cy + 5); y++) {
          for (let x = Math.max(2, cx - 5); x <= Math.min(117, cx + 5); x++) {
            const d = (cx-x)**2 + (cy-y)**2;
            const i = y * side + x;
            if (d >= radius[i]) continue;
            radius[i] = d;
            bytes[4*i+2] = depth;
            bytes[4*i+3] = views * 85;
          }
        }
      }
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, side, side, 0, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
      gl.uniformMatrix3fv(warp, false, data.transform.slice(0, 3).flat());
      gl.uniform3fv(offset, data.transform[3]);
      gl.uniform2fv(limits, data.inverse);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
  };
}

export function DepthOverlay({ sweep, aspect }: { sweep?: Sweep; aspect?: number | null }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const renderer = useRef<ReturnType<typeof createRenderer>>();
  useEffect(() => () => {
    renderer.current?.dispose();
    renderer.current = undefined;
  }, []);
  useEffect(() => {
    if (!sweep || !canvas.current) return;
    if (renderer.current === undefined) renderer.current = createRenderer(canvas.current);
    renderer.current?.draw(sweep);
  }, [sweep]);
  const ratio = aspect && aspect > 0 ? aspect : 1;
  const size = `max(${100 / Math.max(1, ratio)}vw, ${100 / Math.max(1, 1 / ratio)}vh)`;
  return <canvas className="scan-depth" ref={canvas} width={side} height={side} aria-hidden="true"
    hidden={!sweep} style={{ width: size, height: size }}/>;
}

import { useEffect, useRef } from "react";
import type { SceneKind } from "../types";

// Offline scene illustrations. Render only when the selection changes.
function drawScene(ctx: CanvasRenderingContext2D, scene: SceneKind) {
  const { sin, cos, PI } = Math;
  let seed = 435;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const dots: [number, number, number, number][] = [];
  function dot(x: number, y: number, z: number, light: number) {
    const angle = scene === "object" ? -0.36 : -0.6;
    const depth = z * cos(angle) - x * sin(angle);
    const tilt = scene === "object" ? 0.21 : 0.38;
    dots.push([180 + x * cos(angle) + z * sin(angle),
      124 - y * cos(tilt) + depth * sin(tilt), depth, light]);
  }
  function box(x: number, y: number, z: number, w: number, h: number, d: number) {
    for (let i = 0; i < (w*h + d*h + w*d) * 0.28; i++) {
      const u = random() - 0.5, v = random() - 0.5;
      const p = random() * (w*h + d*h + w*d);
      if (p < w*h) dot(x + u*w, y + v*h, z + d/2, 0.84);
      else if (p < w*h + d*h) dot(x + w/2, y + v*h, z + u*d, 0.38);
      else dot(x + u*w, y + h/2, z + v*d, 1);
    }
  }

  if (scene === "object") {
    // Ribbed amphora, including the opening and two loop handles.
    const profile = [[-97,35],[-93,36],[-89,26],[-82,24],[-74,29],
      [-50,52],[-32,61],[-15,65],[5,64],[22,57],[39,40],[48,25],
      [57,20],[80,22],[90,32],[96,32],[96,26],[82,18]];
    for (let j = 1; j < profile.length; j++) {
      const [a,b] = profile[j-1], [c,d] = profile[j];
      for (let i = 0; i < Math.hypot(c-a,d-b) * (b+d) * 0.48; i++) {
        const t = random(), u = random()*2*PI;
        const rib = cos(32*u + t*0.06);
        const r = b + t*(d-b) + rib*0.65;
        dot(r*sin(u), a + t*(c-a), r*cos(u), 0.58+0.34*cos(u+0.48)+0.18*rib);
      }
    }
    for (const side of [-1,1]) {
      for (let i = 0; i < 1550; i++) {
        const a = random()*PI, b = random()*PI*2;
        dot(side*(21+44*sin(a)+5*cos(b)+13*(1-cos(a))),
          45+36*cos(a)+4*sin(b), 6*sin(b), 0.7+0.24*sin(b));
      }
    }
  } else if (scene === "indoor") {
    box(0,-72,0,186,3,152);
    box(-23,4,-35,116,78,18);
    box(-23,-34,0,116,23,88);
    for (const x of [-76,30]) {
      box(x,-16,0,16,42,92);
      for (const z of [-34,34]) box(x,-57,z,8,30,8);
    }
    box(68,-68,-34,32,4,32);
    box(68,0,-34,3,134,3);
    for (let i=0; i<1750; i++) {
      const a=random()*PI*2, t=random(), r=28-12*t;
      dot(68+r*sin(a),54+t*34,-34+r*cos(a),0.7+0.3*cos(a));
    }
  } else if (scene === "large_scene") {
    box(0,-71,0,184,4,148);
    for (const [x,z,w,d,floors] of [[-40,-20,78,78,8],[40,14,70,84,5]]) {
      for (let floor=0; floor<floors; floor++) {
        const y = -68+floor*19;
        box(x,y,z,w+6,3,d+6);
        for(let i=-2;i<=2;i++) {
          box(x+i*w/5,y+9,z+d/2,3,17,3);
          box(x+w/2,y+9,z+i*d/5,3,17,3);
        }
      }
      box(x,-68+floors*19,z,w+6,6,d+6);
    }
  } else {
    for (let i=0; i<15800; i++) {
      const z=random()*208-104, x=random()*208-104;
      const path=26*sin(z/29);
      const y=-40+Math.min(1,Math.abs(x-path)/70)**2 *
        (79+24*sin(x/14)+26*cos(z/17)+6*sin(x/4+z/6));
      dot(x,y,z,Math.abs(x-path)<6 ? 1.5 : 0.42+y/190+random()*0.3);
    }
  }
  const palette = ["#347b98","#48afba","#57e1cf","#9af7de","#e0ffef"];
  dots.sort((a,b)=>a[2]-b[2]);
  // Thin out occluded points on flat surfaces to keep silhouettes legible.
  const depth = new Float32Array(180*125).fill(-Infinity);
  const cell = (x: number, y: number) => Math.floor(x/2) + Math.floor(y/2)*180;
  for (const [x,y,z] of dots) depth[cell(x,y)] = z;
  for (const [x,y,z,light] of dots) {
    if (z < depth[cell(x,y)] - 4 && scene !== "object") continue;
    ctx.globalAlpha = Math.max(0.1,0.61+z/480)*(.35+.65*random());
    ctx.fillStyle = palette[Math.max(0, Math.min(4,Math.floor((light+random()*0.4)*3.2)))];
    const size = 0.55+random()*1.25;
    ctx.fillRect(x,y,size,size);
  }
  ctx.globalAlpha=1;
}

export function ScenePreview({ scene }: { scene: SceneKind }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(3,0,0,3,0,0);
    ctx.clearRect(0,0,360,250);
    drawScene(ctx,scene);
  }, [scene]);
  return <div className="scene-preview" aria-hidden="true">
    <svg viewBox="0 0 360 250">
      <path d="M19 42V24H37M323 24H341V42M19 208V226H37M323 226H341V208" stroke="currentColor" fill="none"/>
      <ellipse cx="180" cy="145" rx="142" ry="43" stroke="#78edce" opacity=".4" strokeDasharray="2 5" fill="none"/>
    </svg>
    <canvas key={scene} ref={ref} width="1080" height="750" />
    <svg viewBox="0 0 360 250" fill="none" stroke="#97ffdf">
      <path d="M38 145a142 43 0 0 0 142 43" opacity=".85" />
      <path d="m173 183 8 5-8 5"/>
      <circle cx="38" cy="145" r="4" fill="#97ffdf"/>
      <circle cx="38" cy="145" r="8" opacity=".35"/>
    </svg>
  </div>;
}

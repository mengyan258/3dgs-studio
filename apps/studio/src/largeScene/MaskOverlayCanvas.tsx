import React, { useEffect, useRef, useState } from "react";

interface MaskOverlayCanvasProps {
  staticPort: number | null;
  imagePath: string;
  maskPath: string | null;
  showMask: boolean;
  overlayOpacity: number;
  tintRgb: [number, number, number];
}

export const MaskOverlayCanvas: React.FC<MaskOverlayCanvasProps> = ({
  staticPort,
  imagePath,
  maskPath,
  showMask,
  overlayOpacity,
  tintRgb,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !staticPort || !imagePath) return;

    let cancelled = false;
    setLoadError(null);

    const imgUrl = `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(imagePath)}`;
    const baseImg = new Image();
    baseImg.crossOrigin = "anonymous";

    const maskImg = maskPath ? new Image() : null;
    if (maskImg) {
      maskImg.crossOrigin = "anonymous";
    }

    const draw = () => {
      if (cancelled || !canvas) return;
      if (!baseImg.complete || baseImg.naturalWidth === 0) return;
      if (maskImg && (!maskImg.complete || maskImg.naturalWidth === 0)) return;

      const maxW = 460;
      const scale = Math.min(1, maxW / Math.max(1, baseImg.naturalWidth));
      const w = Math.max(1, Math.round(baseImg.naturalWidth * scale));
      const h = Math.max(1, Math.round(baseImg.naturalHeight * scale));
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(baseImg, 0, 0, w, h);

      if (showMask && maskImg) {
        const off = document.createElement("canvas");
        off.width = w;
        off.height = h;
        const octx = off.getContext("2d");
        if (octx) {
          octx.drawImage(maskImg, 0, 0, w, h);
          const mData = octx.getImageData(0, 0, w, h);
          const out = octx.createImageData(w, h);
          const alphaScale = Math.max(0, Math.min(1, overlayOpacity));
          for (let i = 0; i < mData.data.length; i += 4) {
            const weight = mData.data[i] / 255;
            if (weight > 0.05) {
              // Kept region tinted in block color
              out.data[i] = tintRgb[0];
              out.data[i + 1] = tintRgb[1];
              out.data[i + 2] = tintRgb[2];
              out.data[i + 3] = Math.round(weight * 120 * alphaScale);
            } else {
              // Ignored / occluded / outside-block region darkened in crimson
              out.data[i] = 15;
              out.data[i + 1] = 23;
              out.data[i + 2] = 42;
              out.data[i + 3] = Math.round(195 * alphaScale);
            }
          }
          octx.putImageData(out, 0, 0);
          ctx.drawImage(off, 0, 0);
        }
      }
    };

    baseImg.onload = draw;
    baseImg.onerror = () => {
      if (!cancelled) setLoadError("原图加载失败");
    };
    baseImg.src = imgUrl;

    if (maskImg && maskPath) {
      maskImg.onload = draw;
      maskImg.onerror = () => {
        if (!cancelled) setLoadError("遮罩图加载失败");
      };
      maskImg.src = `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(maskPath)}`;
    }

    return () => {
      cancelled = true;
    };
  }, [staticPort, imagePath, maskPath, showMask, overlayOpacity, tintRgb]);

  if (!staticPort || !imagePath) {
    return <div className="ls-mask-empty">静态服务或图像路径不可用</div>;
  }
  return (
    <div className="ls-mask-canvas-wrap">
      <canvas ref={canvasRef} className="ls-mask-canvas" />
      {loadError && <div className="ls-mask-err">{loadError}</div>}
      {!maskPath && (
        <div className="ls-mask-badge-dim">本块无监督遮罩文件（未入选或已剔除）</div>
      )}
    </div>
  );
};

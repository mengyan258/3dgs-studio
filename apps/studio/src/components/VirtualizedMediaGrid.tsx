import React, { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Check, Trash2, X, ZoomIn } from "lucide-react";
import { MediaItem, RegistrationStatus } from "../types";
import { registrationLabels } from "../hooks/useGeometryRegistration";

export type ThumbSize = "sm" | "md" | "lg";

interface VirtualizedMediaGridProps {
  items: MediaItem[];
  staticPort: number | null;
  thumbSize: ThumbSize;
  registrationStatuses?: Map<number, RegistrationStatus>;
  onToggleStatus: (item: MediaItem) => void;
  onZoom: (index: number) => void;
  onDelete: (item: MediaItem) => void;
  deletionDisabled: boolean;
}

const MIN_COL_WIDTH: Record<ThumbSize, number> = {
  sm: 130,
  md: 185,
  lg: 250,
};

const GRID_PADDING = 14;
const GRID_GAP = 12;
const CARD_BORDER_TOTAL = 4; // 2px top + 2px bottom
const FOOTER_HEIGHT = 28;
const OVERSCAN_ROWS = 2;

interface MediaCardProps {
  item: MediaItem;
  index: number;
  thumbUrl: string;
  registrationStatus?: RegistrationStatus;
  onToggleStatus: (item: MediaItem) => void;
  onZoom: (index: number) => void;
  onDelete: (item: MediaItem) => void;
  deletionDisabled: boolean;
}

const MediaCard = memo<MediaCardProps>(
  ({ item, index, thumbUrl, registrationStatus, onToggleStatus, onZoom, onDelete, deletionDisabled }) => {
    const isKeep = item.status === "keep";
    return (
      <div
        className={`media-card ${isKeep ? "keep" : "excluded"}`}
        onClick={() => onToggleStatus(item)}
        title="点击切换「保留 / 排除」，点击右上角放大镜查看大图"
      >
        <div className="media-thumb-wrap">
          {thumbUrl && (
            <img
              src={thumbUrl}
              alt={item.fileName}
              loading="lazy"
              decoding="async"
              draggable={false}
            />
          )}
          <button
            type="button"
            className="media-zoom-btn"
            onClick={(e) => {
              e.stopPropagation();
              onZoom(index);
            }}
            title="查看大图"
          >
            <ZoomIn size={14} />
          </button>
          <span className={`media-status-pill ${isKeep ? "ok" : "off"}`}>
            {isKeep ? <Check size={11} /> : <X size={11} />}
            {isKeep ? "保留" : "排除"}
          </span>
          {registrationStatus && (
            <span className={`media-registration-pill ${registrationStatus}`}>
              {registrationLabels[registrationStatus]}
            </span>
          )}
        </div>
        <div className="media-card-footer">
          <span className="media-name">{item.fileName}</span>
          <button className="mini-btn" title="删除图片" aria-label={`删除 ${item.fileName}`}
            disabled={deletionDisabled} onClick={(event) => { event.stopPropagation(); onDelete(item); }}>
            <Trash2 size={12} />
          </button>
        </div>
      </div>
    );
  }
);

MediaCard.displayName = "MediaCard";

export const VirtualizedMediaGrid: React.FC<VirtualizedMediaGridProps> = ({
  items,
  staticPort,
  thumbSize,
  registrationStatuses,
  onToggleStatus,
  onZoom,
  onDelete,
  deletionDisabled,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [viewport, setViewport] = useState({ width: 800, height: 600 });
  const [scrollTop, setScrollTop] = useState(0);
  const rafRef = useRef<number | null>(null);

  useLayoutEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const measure = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      setViewport((prev) => (prev.width === w && prev.height === h ? prev : { width: w, height: h }));
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
      }
    };
  }, []);

  const layout = useMemo(() => {
    const minW = MIN_COL_WIDTH[thumbSize];
    const innerWidth = Math.max(100, viewport.width - GRID_PADDING * 2);
    const cols = Math.max(1, Math.floor((innerWidth + GRID_GAP) / (minW + GRID_GAP)));
    const cardWidth = (innerWidth - GRID_GAP * (cols - 1)) / cols;
    const thumbHeight = Math.max(40, cardWidth - CARD_BORDER_TOTAL) * (10 / 16);
    const cardHeight = Math.round(thumbHeight + CARD_BORDER_TOTAL + FOOTER_HEIGHT);
    const rowStep = cardHeight + GRID_GAP;
    const totalRows = Math.ceil(items.length / cols);
    const totalHeight =
      totalRows > 0 ? totalRows * rowStep - GRID_GAP + GRID_PADDING * 2 : 0;

    return { cols, rowStep, totalRows, totalHeight };
  }, [viewport.width, thumbSize, items.length]);

  // Clamp scrollTop when filtered list shrinks
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const maxScroll = Math.max(0, layout.totalHeight - viewport.height);
    if (el.scrollTop > maxScroll) {
      el.scrollTop = maxScroll;
      setScrollTop(maxScroll);
    }
  }, [layout.totalHeight, viewport.height]);

  const handleScroll = useCallback(() => {
    if (rafRef.current !== null) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null;
      const el = containerRef.current;
      if (el) {
        setScrollTop(el.scrollTop);
      }
    });
  }, []);

  const visible = useMemo(() => {
    if (layout.totalRows === 0) {
      return { startRow: 0, endRow: -1, topOffset: GRID_PADDING };
    }
    const contentScroll = Math.max(0, scrollTop - GRID_PADDING);
    const firstVisible = Math.floor(contentScroll / layout.rowStep);
    const visibleCount = Math.ceil(viewport.height / layout.rowStep) + 1;
    const startRow = Math.max(0, firstVisible - OVERSCAN_ROWS);
    const endRow = Math.min(layout.totalRows - 1, firstVisible + visibleCount + OVERSCAN_ROWS);
    const topOffset = GRID_PADDING + startRow * layout.rowStep;
    return { startRow, endRow, topOffset };
  }, [layout.totalRows, layout.rowStep, scrollTop, viewport.height]);

  const visibleSlice = useMemo(() => {
    if (visible.endRow < visible.startRow) return [];
    const startIdx = visible.startRow * layout.cols;
    const endIdx = Math.min(items.length, (visible.endRow + 1) * layout.cols);
    return items.slice(startIdx, endIdx).map((item, offset) => ({
      item,
      index: startIdx + offset,
    }));
  }, [items, visible.startRow, visible.endRow, layout.cols]);

  return (
    <div
      ref={containerRef}
      className="media-grid media-grid-virtual"
      onScroll={handleScroll}
    >
      <div style={{ position: "relative", height: layout.totalHeight, width: "100%" }}>
        {visibleSlice.length > 0 && (
          <div
            className="media-grid-window"
            style={{
              top: visible.topOffset,
              left: GRID_PADDING,
              right: GRID_PADDING,
              gridTemplateColumns: `repeat(${layout.cols}, minmax(0, 1fr))`,
              gap: GRID_GAP,
            }}
          >
            {visibleSlice.map(({ item, index }) => {
              const thumbUrl = staticPort
                ? `http://127.0.0.1:${staticPort}/thumb?path=${encodeURIComponent(
                    item.filePath
                  )}&w=400&v=${encodeURIComponent(item.createdAt)}`
                : "";
              return (
                <MediaCard
                  key={item.id}
                  item={item}
                  index={index}
                  thumbUrl={thumbUrl}
                  registrationStatus={registrationStatuses?.get(item.id)}
                  onToggleStatus={onToggleStatus}
                  onZoom={onZoom}
                  onDelete={onDelete}
                  deletionDisabled={deletionDisabled}
                />
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};

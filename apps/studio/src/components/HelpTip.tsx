import React, { useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { HelpCircle } from "lucide-react";

interface HelpTipProps {
  title: string;
  children: React.ReactNode;
}

export const HelpTip: React.FC<HelpTipProps> = ({ title, children }) => {
  const [open, setOpen] = useState(false);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);
  const popoverId = useId();

  useLayoutEffect(() => {
    const trigger = triggerRef.current;
    const popover = popoverRef.current;
    if (!open || !trigger || !popover) return;

    const positionPopover = () => {
      const margin = 8;
      const gap = 6;
      const viewport = document.documentElement;
      const anchor = trigger.getBoundingClientRect();
      const below = viewport.clientHeight - anchor.bottom - gap - margin;
      const above = anchor.top - gap - margin;
      const openAbove = popover.scrollHeight + 2 > below && above > below;
      popover.style.maxHeight = `${Math.max(0, openAbove ? above : below)}px`;
      const { width, height } = popover.getBoundingClientRect();
      popover.style.left = `${Math.max(margin, Math.min(anchor.left, viewport.clientWidth - width - margin))}px`;
      popover.style.top = `${openAbove ? anchor.top - gap - height : anchor.bottom + gap}px`;
    };

    const onPointerDown = (event: PointerEvent) => {
      if (event.target instanceof Node && !trigger.contains(event.target) && !popover.contains(event.target)) {
        setOpen(false);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };

    positionPopover();
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", positionPopover);
    window.addEventListener("scroll", positionPopover, true);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", positionPopover);
      window.removeEventListener("scroll", positionPopover, true);
    };
  }, [open]);

  return (
    <span className="help-tip-wrap">
      <button
        ref={triggerRef}
        type="button"
        className={`help-tip-btn ${open ? "active" : ""}`}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        title="点击查看填写建议"
        aria-label={title}
        aria-expanded={open}
        aria-controls={open ? popoverId : undefined}
      >
        <HelpCircle size={13} />
      </button>
      {open && createPortal(
        <div id={popoverId} ref={popoverRef} className="help-tip-popover" onClick={(e) => e.stopPropagation()}>
          <div className="help-tip-title">{title}</div>
          <div className="help-tip-body">{children}</div>
        </div>,
        document.body,
      )}
    </span>
  );
};

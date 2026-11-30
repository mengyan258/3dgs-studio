import React, { useEffect, useRef, useState } from "react";
import { HelpCircle } from "lucide-react";

interface HelpTipProps {
  title: string;
  children: React.ReactNode;
}

export const HelpTip: React.FC<HelpTipProps> = ({ title, children }) => {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLSpanElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, [open]);

  return (
    <span className="help-tip-wrap" ref={wrapRef}>
      <button
        type="button"
        className={`help-tip-btn ${open ? "active" : ""}`}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        title="点击查看填写建议"
        aria-label={title}
      >
        <HelpCircle size={13} />
      </button>
      {open && (
        <div className="help-tip-popover" onClick={(e) => e.stopPropagation()}>
          <div className="help-tip-title">{title}</div>
          <div className="help-tip-body">{children}</div>
        </div>
      )}
    </span>
  );
};

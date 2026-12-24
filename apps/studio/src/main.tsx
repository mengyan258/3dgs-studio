import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./styles.css";
import "./scene/workbench.css";

function preventWebviewZoom() {
  window.addEventListener(
    "wheel",
    (event) => {
      if (event.ctrlKey || event.metaKey) {
        event.preventDefault();
      }
    },
    { passive: false, capture: true }
  );

  window.addEventListener(
    "keydown",
    (event) => {
      if (event.isComposing || event.altKey || !(event.ctrlKey || event.metaKey)) {
        return;
      }
      const isZoomKey =
        event.key === "+" ||
        event.key === "-" ||
        event.key === "=" ||
        event.key === "_" ||
        event.key === "0" ||
        event.code === "Equal" ||
        event.code === "Minus" ||
        event.code === "Digit0" ||
        event.code === "NumpadAdd" ||
        event.code === "NumpadSubtract" ||
        event.code === "Numpad0";
      if (isZoomKey) {
        event.preventDefault();
      }
    },
    { capture: true }
  );

  const preventGesture = (event: Event) => {
    event.preventDefault();
  };
  window.addEventListener("gesturestart", preventGesture, { passive: false, capture: true });
  window.addEventListener("gesturechange", preventGesture, { passive: false, capture: true });
  window.addEventListener("gestureend", preventGesture, { passive: false, capture: true });
}

preventWebviewZoom();

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);

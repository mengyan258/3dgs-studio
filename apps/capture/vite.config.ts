import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const host = process.env.TAURI_DEV_HOST;

export default defineConfig({
  plugins: [
    react(),
    {
      name: "capture-warmup",
      apply: "serve",
      configureServer(server) {
        // Prepare the dev modules before the first WebView request over USB.
        server.httpServer?.once("listening", () => {
          for (const url of ["/@vite/client", "/@react-refresh", "/src/main.tsx"]) {
            void server.environments.client.warmupRequest(url);
          }
        });
      },
    },
  ],
  build: {
    target: "es2022",
  },
  clearScreen: false,
  server: {
    port: 1425,
    host: host || "127.0.0.1",
    // The Android WebView serves assets at tauri.localhost. Send HMR over adb reverse.
    hmr: host ? { host, protocol: "ws", clientPort: 1425 } : undefined,
    strictPort: true,
    watch: {
      ignored: ["**/src-tauri/**"],
    },
  },
});

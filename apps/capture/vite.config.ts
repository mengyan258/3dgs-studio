import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    target: "es2022",
  },
  clearScreen: false,
  server: {
    port: 1425,
    strictPort: true,
    watch: {
      ignored: ["**/src-tauri/**"],
    },
  },
});

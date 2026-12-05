import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// The build goes straight into the Python package (served at /ui/), so running LocalDeploy needs no Node.
// `npm run dev` serves the UI with hot reload and forwards API calls to a gateway on port 8000.
const gateway = process.env.LOCALDEPLOY_URL || "http://127.0.0.1:8000";
const api = ["/hub", "/system", "/models", "/registry", "/benchmark", "/profiles", "/strata", "/v1", "/health"];

export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
  build: {
    outDir: "../localdeploy/web",
    emptyOutDir: true,
    chunkSizeWarningLimit: 1500,
  },
  server: { proxy: Object.fromEntries(api.map((p) => [p, { target: gateway, changeOrigin: true }])) },
});

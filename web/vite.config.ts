import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { viteStaticCopy } from "vite-plugin-static-copy";

// Speech detection runs in the browser: its model, worklet and runtime are served from /vad/.
const vad = "node_modules/@ricky0123/vad-web/dist";
const ort = "node_modules/onnxruntime-web/dist";

export default defineConfig({
  plugins: [
    react(),
    viteStaticCopy({
      targets: [
        { src: `${vad}/silero_vad_v5.onnx`, dest: "vad", rename: { stripBase: true } },
        { src: `${vad}/vad.worklet.bundle.min.js`, dest: "vad", rename: { stripBase: true } },
        { src: `${ort}/ort-wasm-simd-threaded.mjs`, dest: "vad", rename: { stripBase: true } },
        { src: `${ort}/ort-wasm-simd-threaded.wasm`, dest: "vad", rename: { stripBase: true } },
      ],
    }),
  ],
  build: { outDir: "../src/atlas/web", emptyOutDir: true },
  server: {
    proxy: { "/api": { target: "http://127.0.0.1:8787", ws: true } },
  },
});

import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  worker: { format: "es" },
  build: {
    target: "es2022",
    // The WebGL renderer is lazy. It includes a WASM decoder and sorting workers.
    reportCompressedSize: true,
  },
});

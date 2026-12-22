import { defineConfig } from "vite";

// One self-contained IIFE, injected into meeting pages before their own scripts run.
export default defineConfig({
  build: {
    target: "es2022",
    outDir: "dist",
    emptyOutDir: true,
    minify: true,
    sourcemap: false,
    lib: {
      entry: "src/index.ts",
      name: "__cumulusInject",
      formats: ["iife"],
      fileName: () => "inject.js",
    },
  },
});

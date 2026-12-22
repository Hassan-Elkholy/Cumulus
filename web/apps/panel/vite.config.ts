import { defineConfig } from "vite";

// Relative base: the panel works under /panel/ or behind any reverse-proxy prefix.
// In dev, API calls go to a locally running `cumulus serve`.
export default defineConfig({
  base: "./",
  build: { target: "es2022" },
  server: { proxy: { "/v1": "http://127.0.0.1:8765" } },
});

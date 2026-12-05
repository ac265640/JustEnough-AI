import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Two pages: the landing (index.html, built on the design kit in public/assets) and the console
// (app.html, React). In development the API runs on :8000; /v1 is proxied so the browser sees one origin.
export default defineConfig({
  plugins: [react()],
  build: {
    assetsDir: "_app",
    rollupOptions: { input: { main: resolve(__dirname, "index.html"), app: resolve(__dirname, "app.html") } },
  },
  server: { port: 3000, proxy: { "/v1": "http://127.0.0.1:8000", "/metrics": "http://127.0.0.1:8000" } },
});

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the API runs on :8000; /v1 is proxied so the browser sees one origin.
export default defineConfig({
  plugins: [react()],
  server: { port: 3000, proxy: { "/v1": "http://127.0.0.1:8000", "/metrics": "http://127.0.0.1:8000" } },
});

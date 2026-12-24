import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

// onnxruntime-web loads its ~26 MB WASM runtime from jsDelivr CDN at runtime;
// omit the duplicate emitted file so dist/ stays well under Cloudflare Pages' 25 MiB per-file limit.
function excludeOrtWasm(): Plugin {
  return {
    name: "exclude-ort-wasm",
    generateBundle(_options, bundle) {
      for (const fileName of Object.keys(bundle)) {
        if (fileName.endsWith(".wasm") && fileName.includes("ort-wasm")) {
          delete bundle[fileName];
        }
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), excludeOrtWasm()],
});

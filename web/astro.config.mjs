import react from "@astrojs/react";
import { defineConfig } from "astro/config";

export default defineConfig({
  integrations: [react()],
  i18n: {
    locales: ["en", "it"],
    defaultLocale: "en",
    routing: { prefixDefaultLocale: true, redirectToDefaultLocale: false },
  },
  vite: {
    // The demo trace and the thesis live outside web/ (data/demo, docs/thesis).
    server: { fs: { allow: [".."] } },
    // React ships CommonJS: without pre-bundling, `astro dev` cannot hydrate the islands.
    optimizeDeps: { include: ["react", "react-dom", "react-dom/client", "react/jsx-runtime", "react/jsx-dev-runtime"] },
  },
});

import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    // Stylesheets a test reads as text are real; the ones components import stay stubbed.
    css: { include: [/\.css\?raw$/] },
  },
});

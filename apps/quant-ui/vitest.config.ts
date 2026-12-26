import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    testTimeout: 20_000, // longer than one wait of the setup file, so that what is missing is named
    // Stylesheets a test reads as text are real; the ones components import stay stubbed.
    css: { include: [/\.css\?raw$/] },
  },
});

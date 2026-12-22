import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    // Only the token sheet is read by a test; every other stylesheet stays stubbed.
    css: { include: [/tokens\.css/] },
  },
});

import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["reconstruction/**/*.test.ts", "capture/**/*.test.ts", "viewer/src/**/*.test.ts"],
    maxWorkers: 4,
  },
});

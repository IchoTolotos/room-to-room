import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { scoreAlignment } from "./score-alignment";

const berlin = new URL("../experiments/berlin/", import.meta.url);

function load(name: string) {
  return JSON.parse(readFileSync(new URL(name + ".json", berlin), "utf8"));
}

// Similarity fits can differ by a few last-place bits across CPUs and JS engines.
function rounded(value: unknown) {
  return JSON.parse(JSON.stringify(value, (_, v) => (typeof v === "number" ? Math.round(v * 1e7) / 1e7 : v)));
}

for (const method of ["incremental", "global"]) {
  const report = scoreAlignment((name: string) => load("replay/" + name), method);
  assert.deepStrictEqual(rounded(report), rounded(load("results/alignment-" + method)));
  const lines = [report.backbone, report.linked].map((r, i) => ({
    layout: i ? "linked" : "backbone",
    registered: r.registered + "/" + r.unique,
    "position p95": r.allErrors.p95Position.toFixed(4),
    "rotation p95 (°)": r.allErrors.p95RotationDegrees.toFixed(3),
    unplaced: r.unplaced.length,
  }));
  console.info(method, "·", report.common, "cameras common to both runs");
  console.table(lines);
}

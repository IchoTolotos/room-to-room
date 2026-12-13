import { readFileSync, writeFileSync } from "node:fs";

const root = new URL("../", import.meta.url);
const notices = [
  ["Room to Room", "NOTICE"],
  ["Research terms", "LICENSE"],
  ["Apache License 2.0", "licenses/apache-2.0.txt"],
  ["LiteGS", "licenses/litegs.txt"],
  ["SPZ reference format", "licenses/spz.txt"],
  ["Spark", "node_modules/@sparkjsdev/spark/LICENSE"],
  ["Three.js", "node_modules/three/LICENSE"],
  ["fflate", "licenses/fflate.txt"],
];
const text =
  notices
    .map(([title, file]) =>
      [
        title,
        "=".repeat(title.length),
        readFileSync(new URL(file, root), "utf8").replace(/\r\n/g, "\n").trimEnd(),
      ].join("\n"),
    )
    .join("\n\n") + "\n";
const path = new URL("viewer/public/licenses.txt", root);
if (process.argv.includes("--check")) {
  if (readFileSync(path, "utf8") !== text) throw new Error("Run npm run credits to refresh browser licenses");
} else writeFileSync(path, text);

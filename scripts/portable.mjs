// Build a double-clickable, offline copy. User data and additional files in public/ are never globbed in.
import assert from "node:assert/strict";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { extname, resolve } from "node:path";
import { build } from "vite";

const [result] = await build({
  configFile: false,
  mode: "portable",
  root: resolve("viewer"),
  base: "./",
  worker: { format: "iife" },
  build: {
    target: "es2022",
    write: false,
    copyPublicDir: false,
    lib: { entry: resolve("viewer/src/portable.ts"), name: "RoomToRoom", formats: ["iife"] },
    rolldownOptions: { output: { codeSplitting: false } },
  },
});

const script = result.output.find((o) => o.type === "chunk" && o.isEntry);
const css = result.output.find((o) => o.fileName.endsWith(".css"));
assert(
  script && css && result.output.length === 2,
  "Portable build must contain only one script and one stylesheet",
);
const read = (path) => readFileSync("viewer/public/" + path);
const content = JSON.parse(read("berlin/index.json"));
const cameras = JSON.parse(read("berlin/cameras/index.json"));
const paths = [
  "licenses.txt",
  "berlin/index.json",
  "berlin/cameras/index.json",
  "berlin/cameras/section.webp",
  "berlin/cameras/cutaway.bin",
  "berlin/completion/patch.json",
  ...Object.values(content.files)
    .flat()
    .map((file) => "berlin/" + file),
  "berlin/walkthrough.mp4",
];
for (const { name } of JSON.parse(read("berlin/completion/patch.json")))
  paths.push("berlin/completion/" + name);
for (const { id } of content.rooms)
  for (const ext of ["jpg", "webp"]) paths.push(`berlin/rooms/${id}.${ext}`);
for (const { id } of content.matches) {
  paths.push(`berlin/matches/${id}.webp`);
  for (const variant of ["photo", ...Object.keys(content.models)]) {
    paths.push(`berlin/matches/${id}-${variant}.jpg`);
  }
}
for (let i = 0; i < Math.ceil(cameras.photos.length / cameras.tiles ** 2); i++)
  paths.push(`berlin/cameras/${i}.webp`);
const types = {
  ".bin": "application/octet-stream",
  ".mp4": "video/mp4",
  ".jpg": "image/jpeg",
  ".webp": "image/webp",
  ".json": "application/json",
  ".spz": "application/octet-stream",
  ".txt": "text/plain;charset=utf-8",
};
const data = paths.map((path) => {
  const mime = types[extname(path.replace(/\.spz\.\d+$/, ".spz"))];
  assert(/^[a-z0-9/-]+\.[a-z0-9]+(?:\.\d+)?$/.test(path) && mime, "Unexpected asset path");
  return `<script type="application/octet-stream" id="asset:${path}" data-mime="${mime}">${read(path).toString("base64")}</script>`;
});
const html = readFileSync("viewer/index.html", "utf8")
  .replace('<link rel="preload" as="image" href="./berlin/rooms/living.jpg" />', "")
  .replace("./mark.svg", "data:image/svg+xml;base64," + read("mark.svg").toString("base64"))
  .replace('<link rel="stylesheet" href="./src/style.css" />', () => `<style>${css.source}</style>`)
  .replace('src="./berlin/rooms/living.jpg"', 'data-img="berlin/rooms/living.jpg"')
  .replace('src="./berlin/walkthrough.mp4"', 'data-video="berlin/walkthrough.mp4"')
  .replace(/href="\.\/(berlin\/[^"]+|licenses.txt)"/g, 'href="#" data-file="$1"')
  .replace(
    '<script type="module" src="./src/main.ts"></script>',
    () => data.join("\n") + "\n<script>" + script.code.replace(/<\/script/gi, "<\\/script") + "</script>",
  );
assert(!html.includes("./src/main.ts") && html.includes("data-video=") && html.includes("data-img="));
mkdirSync("outputs", { recursive: true });
writeFileSync("outputs/room-to-room.html", html);
console.info(`Wrote outputs/room-to-room.html (${(Buffer.byteLength(html) / 1e6).toFixed(1)} MB)`);

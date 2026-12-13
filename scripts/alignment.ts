import { scoreAlignment } from "./score-alignment";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { blurScore } from "../capture/blur";
import { planLinkedRuns, planPosingRuns } from "../reconstruction/posing-plan";
import { FrameView } from "../reconstruction/visibility";
import type { PosedCamera } from "../reconstruction/point-cloud";
import { selectSplatFrames } from "../reconstruction/frame-selection";

type Shot = { id: string; roomId: string; thumbnail: number[] };
const [mode, root, mapper = "incremental"] = process.argv.slice(2);
if (!root) throw new Error("Specify a workspace");
const read = <T>(name: string): T => JSON.parse(readFileSync(join(root, name + ".json"), "utf8"));
const save = (name: string, obj: unknown) =>
  writeFileSync(join(root, name + ".json"), JSON.stringify(obj) + "\n");

function plan() {
  const photos = read<Shot[]>("photos").map(({ id, roomId, thumbnail }) => {
    const data = readFileSync(join(root, "pixels", id + ".rgb"));
    const blur = blurScore({ data, width: 400, height: 228 });
    return { id, roomId, blur, thumbnail: Uint8Array.from(thumbnail) };
  });
  const linked = planLinkedRuns(photos);
  const old = planPosingRuns(photos);
  const ids = (indices: number[]) => indices.map((index) => photos[index].id);
  const runs: Record<string, string[]> = { backbone: ids(old.backbone) };
  for (const [name, rooms] of [
    ["base", old.rooms],
    ["link", linked.rooms],
  ] as const) {
    for (const [roomId, indices] of rooms) runs[name + roomId] = ids(indices);
  }
  save("inputs/runs", runs);
  save("plan", {
    photos: photos.map(({ id, roomId, blur }) => ({ id, roomId, blur })),
    links: linked.links.map((l) => ({ rooms: l.rooms, shared: ids(l.shared) })),
  });
  const reference = read<Record<string, PosedCamera>>("reference");
  const candidates = photos.map(({ id, roomId, blur }) => {
    const camera = reference[id];
    const frame = new FrameView(camera.extrinsics.position);
    const bytes = readFileSync(join(root, "pixels", id + ".xyz"));
    for (let i = 0; i < bytes.length; i += 12)
      frame.addPoint(bytes.readFloatLE(i), bytes.readFloatLE(i + 4), bytes.readFloatLE(i + 8));
    return { camera, roomId, blur, confidence: 255, ...frame.result() };
  });
  const result = selectSplatFrames(candidates);
  const selected = ids(result.indices);
  save("selected", { ids: selected, stats: result.stats });
  const uniform = Array.from(
    { length: selected.length },
    (_, i) => photos[Math.floor(((i + 0.5) * photos.length) / selected.length)].id,
  );
  save("uniform", { ids: uniform });
  console.info(
    "Room plans",
    Object.entries(runs).map(([id, f]) => [id, f.length]),
  );
  console.info("Selection", result.stats);
}
if (mode === "plan") plan();
else if (mode === "score") {
  if (!["incremental", "global"].includes(mapper)) throw new Error("Unknown mapper");
  const result = scoreAlignment(read, mapper);
  save("alignment-" + mapper, result);
  console.info({
    mapper,
    common: result.common,
    backbone: result.backbone.registered,
    linked: result.linked.registered,
  });
} else throw new Error("Use plan or score");

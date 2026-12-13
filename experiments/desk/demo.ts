/** Replay the capture policy against actual virtual depth maps and draw the target in plan view. */
import { readFileSync, writeFileSync } from "node:fs";
import { followCard } from "../../capture/gap-targets/virtual-camera";
import { cardWording } from "../../capture/gap-targets/wording";
import { DESK, scanRoom } from "./room";

const { tracker, result, photos, room } = scanRoom(DESK);
const card = result.cards[0];
if (!card) throw new Error("No gap under the desk");
const stand = card.stands[0];
const cells = Array.from(card.cells);
const hidden = () => cells.filter((i) => tracker.grid.state(i) === "unseen");
const before = hidden();
const run = followCard(tracker, card, room.states);
const after = hidden();
const position = stand.eye.map((v) => +v.toFixed(2));
const cue = cardWording(card, stand);

console.info({
  passes: 3,
  photos: photos.length,
  hiddenBefore: before.length,
  eyeMetres: position,
  ...cue,
  retakes: run.photos,
  hiddenAfter: after.length,
  completedBy: run.state.doneBy,
});

function panel(x: number, isAfter: boolean) {
  // Floor plan of a 1.2 m desk. One square is 10 cm, the layer height is the target's centre.
  const X = (x: number) => Math.round((x - 1.4) * 320);
  const Z = (z: number) => Math.round(z * 320);
  const remaining = isAfter ? after : before;
  const eye = [X(stand.eye[0]), Z(stand.eye[2])];
  const tiles = cells
    .map((i) => {
      const [x, , z] = tracker.grid.center(i);
      const color = remaining.includes(i) ? "#f64418" : "#365c81";
      return `<rect x="${X(x) - 15}" y="${Z(z) - 15}" width="30" height="30" fill="${color}"/>`;
    })
    .join("\n");
  const rays = isAfter
    ? `<path d="M${eye.join(" ")} L${X(card.boxMin[0])} ${Z(card.center[2])} H${X(card.boxMax[0])}Z" fill="#171d2d" fill-opacity=".09" stroke="#171d2d" stroke-dasharray="6 6" />
    <circle cx="${eye[0]}" cy="${eye[1]}" r="13" fill="#171d2d"/>
    <text class="note" text-anchor="end" x="${eye[0] - 24}" y="${eye[1] + 6}">Camera · ${stand.eyeHeightM.toFixed(2)} m</text>`
    : `<text class="note" x="0" y="${eye[1] + 6}">Slice at ${card.center[1].toFixed(2)} m above floor</text>`;
  return `<g transform="translate(${x} 0)">
  <text class="code" y="46">${isAfter ? "02 / " + run.photos + " EXTRA PHOTOS" : "01 / " + photos.length + " PHOTOS"}</text>
  <text class="title" y="98">${remaining.length} hidden cells</text>
  <g transform="translate(0 136)">
    <rect width="384" height="224" fill="url(#grid)" stroke="#171d2d" stroke-width="2"/>
    <path d="M0 0h32v224H0zM352 0h32v224h-32z" fill="#171d2d"/>
    ${rays}
    ${tiles}
  </g>
</g>`;
}

const diagram = `<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="570" viewBox="0 0 1040 570" role="img" aria-labelledby="title description">
<title id="title">Hidden cells under a simulated desk</title>
<desc id="description">Top view. The camera moves to a crouch. ${before.length - after.length} of the ${before.length} target cells now have depth evidence.</desc>
<style>
text{font-family:"Helvetica Neue",Arial,sans-serif;fill:#171d2d}
.code{font:500 19px "SFMono-Regular",Menlo,monospace;letter-spacing:1px}
.title{font-size:45px;font-weight:700;letter-spacing:-2px}
.note{font-size:21px;letter-spacing:-.4px}
</style>
<defs><pattern id="grid" patternUnits="userSpaceOnUse" width="32" height="32"><path d="M32 0H0V32" fill="none" stroke="#171d2d" stroke-opacity=".44"/></pattern></defs>
<path fill="#b6d4f0" d="M0 0h1040v570H0z"/>
<path d="M520 35V490M64 508H976" stroke="#171d2d" stroke-opacity=".46"/>
${panel(64, false)}
${panel(592, true)}
<g transform="translate(64 528)">
  <rect width="19" height="19" fill="#f64418"/><text x="30" y="17" class="note">Still hidden</text>
  <rect x="211" width="19" height="19" fill="#365c81"/><text x="241" y="17" class="note">Newly seen</text>
  <rect x="438" width="19" height="19" fill="#171d2d"/><text x="468" y="17" class="note">Desk panels</text>
  <text text-anchor="end" x="912" y="17" class="code">10 CM GRID</text>
</g>
</svg>
`;
const output = new URL("../../docs/desk.svg", import.meta.url);
if (process.argv.includes("--write")) writeFileSync(output, diagram);
else if (readFileSync(output, "utf8") !== diagram)
  throw new Error("Simulation changed. Run npm run gaps -- --write and inspect the diagram.");

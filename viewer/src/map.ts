import { berlin, el, failure, format, read, serial, stepper } from "./dom";
import type { Viewpoint } from "./types";

type Subset = "full" | "held" | "uniform" | "selected" | "linked" | "backbone" | "all";
type Photo = Omit<Viewpoint["pose"], "coordinate_system"> & {
  id: number;
  fov: number;
  holdout: boolean;
};
type Dot = Photo & { x: number; y: number; direction: number; index: number };
type Data = {
  bounds: { left: number; top: number; width: number; height: number };
  photos: Photo[];
  tiles: number;
  filters: Record<Exclude<Subset, "all" | "full" | "held">, number[]>;
};
const explanations: Record<Subset, string> = {
  all: "Each dot is a photograph. Pick a point or scrub through the capture, then step into its view.",
  full: "The photos used to train the full model. The same sparse landmarks initialize all three runs.",
  held: "Every sixteenth photo was kept out of training. These 95 views test the reconstruction.",
  uniform: "512 photos evenly spaced in capture order. These trained the uniform baseline.",
  selected:
    "512 photos chosen for sharpness, pose diversity and surface coverage. Compare the result under Coverage.",
  linked:
    "667 of 780 cameras registered across six groups using overlapping photographs. Dots show their reference positions.",
  backbone:
    "170 of 900 cameras registered with one shared alignment run. Four groups failed to join. Dots show reference positions.",
};

function project({ photos, bounds }: Data): Dot[] {
  return photos.map((photo, index) => {
    // Third column of the RDF camera-to-world rotation projected onto the XZ plane.
    const [x, y, z, w] = photo.quaternion;
    const direction = Math.atan2(1 - 2 * (x * x + y * y), 2 * (x * z + w * y));
    return {
      ...photo,
      index,
      direction,
      x: (photo.position[0] - bounds.left) / bounds.width,
      y: (photo.position[2] - bounds.top) / bounds.height,
    };
  });
}

function visible(data: Data, dots: Dot[], key: Subset) {
  if (key === "all") return dots;
  if (key === "full" || key === "held") return dots.filter((p) => p.holdout === (key === "held"));
  const ids = new Set(data.filters[key]);
  return dots.filter((p) => ids.has(p.id));
}

function draw(canvas: HTMLCanvasElement, dots: Dot[], current: Dot) {
  const { clientWidth: width, clientHeight: height } = canvas;
  if (!width || !height) return;
  const ratio = Math.min(3, devicePixelRatio);
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d")!;
  ctx.scale(ratio, ratio);
  const size = Math.max(0.9, Math.min(2.4, width / 460));
  ctx.fillStyle = "rgba(210,236,255,.82)";
  for (const p of dots) {
    ctx.beginPath();
    ctx.arc(p.x * width, p.y * height, size, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.translate(current.x * width, current.y * height);
  ctx.rotate(current.direction);
  const range = Math.max(52, width / 8);
  const gradient = ctx.createRadialGradient(0, 0, 0, 0, 0, range);
  gradient.addColorStop(0, "#ff6134");
  gradient.addColorStop(1, "rgba(246,68,24,0)");
  ctx.fillStyle = gradient;
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.arc(0, 0, range, -0.85, 0.85);
  ctx.closePath();
  ctx.fill();
  ctx.beginPath();
  ctx.arc(0, 0, Math.max(size * 3, 5), 0, Math.PI * 2);
  ctx.fillStyle = "#ff5625";
  ctx.strokeStyle = "#171d2d";
  ctx.lineWidth = 2;
  ctx.fill();
  ctx.stroke();
}

function preview(p: Dot, tiles: number) {
  const image = el("#source-shot");
  const sheet = Math.floor(p.index / (tiles * tiles));
  const offset = p.index % (tiles * tiles);
  const position = (i: number) => (100 * i) / (tiles - 1) + "%";
  image.style.backgroundImage = `url("${berlin("cameras/" + sheet + ".webp")}")`;
  image.style.backgroundSize = `${tiles * 100}% ${tiles * 100}%`;
  image.style.backgroundPosition = position(offset % tiles) + " " + position(Math.floor(offset / tiles));
  image.setAttribute("aria-label", "Source photo " + serial(p.id));
  el("#camera-name").textContent = "Photo " + serial(p.id);
  el("#camera-use").textContent = p.holdout ? "Held out" : "Training set";
}

export async function cameraMap(enter: (start: Viewpoint) => void) {
  const canvas = el<HTMLCanvasElement>("#markers");
  const slider = el<HTMLInputElement>("#camera-index");
  const picker = el<HTMLSelectElement>("#subset");
  const image = el<HTMLImageElement>("#section");
  image.src = berlin("cameras/section.webp");
  const [data] = await Promise.all([read<Data>("cameras/index.json"), image.decode()]);
  const all = project(data);
  let dots = all;
  let current = all.find((p) => p.id === 191)!;
  function select(index: number) {
    current = dots[(index + dots.length) % dots.length];
    slider.value = String(dots.indexOf(current));
    slider.setAttribute("aria-valuetext", "Photo " + serial(current.id));
    slider.style.setProperty("--progress", `${(100 * Number(slider.value)) / Math.max(1, dots.length - 1)}%`);
    preview(current, data.tiles);
    draw(canvas, dots, current);
  }
  function filter() {
    const key = picker.value as Subset;
    dots = visible(data, all, key);
    slider.max = String(dots.length - 1);
    el("#subset-note").textContent = explanations[key];
    el("#map-count").textContent = `${format(dots.length)} cameras`;
    const closest = dots.findIndex((p) => p.index >= current.index);
    select(closest === -1 ? dots.length - 1 : closest);
  }
  function nearest(e: PointerEvent) {
    const rect = canvas.getBoundingClientRect();
    let best = Infinity,
      index = 0;
    for (const [i, p] of dots.entries()) {
      const distance =
        (e.clientX - rect.x - p.x * rect.width) ** 2 + (e.clientY - rect.y - p.y * rect.height) ** 2;
      if (distance < best) {
        best = distance;
        index = i;
      }
    }
    select(index);
  }
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    nearest(e);
  };
  canvas.onpointermove = (e) => {
    if (canvas.hasPointerCapture(e.pointerId)) nearest(e);
  };
  canvas.onpointerup = (e) => {
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
  };
  picker.onchange = filter;
  slider.oninput = () => select(Number(slider.value));
  stepper("#camera-prev", "#camera-next", (step) => select(Number(slider.value) + step));
  el("#from-camera").onclick = () => {
    const { id, fov, position, quaternion } = current;
    enter({ label: "Photo " + serial(id), fov, pose: { position, quaternion, coordinate_system: "rdf" } });
  };
  new ResizeObserver(() => draw(canvas, dots, current)).observe(canvas);
  filter();
}

export function mapError(error: unknown) {
  failure("The camera map couldn’t load. Reopen this view to try again.", error);
}

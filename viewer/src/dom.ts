import { berlin } from "./assets";
const paths = {
  expand: "M8 4H4v4m12-4h4v4M4 16v4h4m12-4v4h-4",
  shrink: "M4 8h4V4m8 0v4h4M8 20v-4H4m16 0h-4v4",
  info: "M21.5 12a9.5 9.5 0 1 1-19 0a9.5 9.5 0 1 1 19 0M12 16.3v-5m0-3.6v.2",
  cube: "m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10",
  down: "m6 9 6 6 6-6",
  next: "M3 12h17m-7-7 7 7-7 7",
  back: "M21 12H4m7-7-7 7 7 7",
  close: "M5.5 5.5l13 13m0-13-13 13",
  reset: "M3.3 10a9 9 0 1 1 .8 6M3 4v6h6",
  help: "M21.5 12a9.5 9.5 0 1 1-19 0a9.5 9.5 0 1 1 19 0M9 9a3 3 0 1 1 5 2.2l-1.6 1.4q-.4.4-.4 1.4m0 2.8v.1",
  slider: "m8 7-5 5 5 5m8-10 5 5-5 5",
  layers: "m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5",
  download: "M12 3v12m-5-5 5 5 5-5m-14 6v4h18v-4",
  star: "M12 0 13.5 8 20.5 3.5 16 10.5 24 12 16 13.5 20.5 20.5 13.5 16 12 24 10.5 16 3.5 20.5 8 13.5 0 12 8 10.5 3.5 3.5 10.5 8Z",
  pause: "M5 4h5v16H5zM14 4h5v16h-5z",
  play: "M6 4v16l14-8z",
};

export function el<T extends HTMLElement = HTMLElement>(selector: string) {
  const match = document.querySelector<T>(selector);
  if (!match) throw new Error(`Missing element ${selector}`);
  return match;
}

export function paintIcons() {
  const ns = "http://www.w3.org/2000/svg";
  for (const host of document.querySelectorAll<HTMLElement>("[data-icon]")) {
    const name = host.dataset.icon as keyof typeof paths;
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", paths[name]);
    if (name === "play" || name === "pause" || name === "star") {
      path.setAttribute("fill", "currentColor");
      path.setAttribute("stroke", "none");
    }
    svg.append(path);
    host.replaceChildren(svg);
  }
}

export { berlin };

export async function read<T>(path: string): Promise<T> {
  const r = await fetch(berlin(path));
  if (!r.ok) throw new Error(`Cannot read ${path} (HTTP ${r.status})`);
  return r.json();
}

export function failure(message: string, cause: unknown) {
  console.error(message, cause);
  el("#problem span").textContent = message;
  el("#problem").hidden = false;
}

export const format = (count: number) => count.toLocaleString("en-US");
export const serial = (id: number) => String(id).padStart(4, "0");

export function stepper(prev: string, next: string, shift: (dx: number) => void) {
  el(prev).onclick = () => shift(-1);
  el(next).onclick = () => shift(1);
}

export function show(id: string) {
  el<HTMLDialogElement>(id).showModal();
}

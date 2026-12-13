import { berlin, el, paintIcons } from "./dom";

// An axonometric view of a clipped, voxelised sample. This runs before Three or Spark is loaded.
function projector(canvas: HTMLCanvasElement, bytes: Uint8Array) {
  const { width: w, height: h } = canvas;
  const ctx = canvas.getContext("2d");
  if (!ctx || !bytes.length || bytes.length % 6) throw new Error("Cannot draw the cutaway");
  const frame = ctx.createImageData(w, h);
  const rgba = new Uint32Array(frame.data.buffer);
  const depth = new Float32Array(w * h);
  const n = bytes.length / 6;
  const x = new Float32Array(n),
    y = new Float32Array(n),
    z = new Float32Array(n);
  const colors = new Uint32Array(n);
  const palette = new Uint8ClampedArray(colors.buffer);
  const elevation = 0.6;
  const up = Math.cos(elevation),
    front = Math.sin(elevation);
  // One voxel is 0.047 scene units. Centre on the clipping box in showcase.py.
  const scale = w / 312;
  for (let i = 0; i < n; i++) {
    x[i] = (bytes[i * 6] - 127) * scale;
    y[i] = (bytes[i * 6 + 1] - 16.5) * scale;
    z[i] = (bytes[i * 6 + 2] - 85) * scale;
    for (let k = 0; k < 3; k++) {
      palette[i * 4 + k] = (bytes[i * 6 + 3 + k] - 108) * 1.12 + 108;
    }
    palette[i * 4 + 3] = 255;
  }
  // Square samples leave the walls legible as the cut plane turns edge-on.
  const footprint = [
    -w - 1,
    -w,
    -w + 1,
    -w + 2,
    -1,
    0,
    1,
    2,
    w - 1,
    w,
    w + 1,
    w + 2,
    2 * w - 1,
    2 * w,
    2 * w + 1,
    2 * w + 2,
  ];
  return (angle: number) => {
    rgba.fill(0);
    depth.fill(-Infinity);
    const sin = Math.sin(angle),
      cos = Math.cos(angle);
    for (let i = 0; i < n; i++) {
      const lateral = x[i] * cos - z[i] * sin;
      const along = x[i] * sin + z[i] * cos;
      const col = (w * 0.5 + lateral) | 0;
      const row = (h * 0.5 + along * front - y[i] * up) | 0;
      const d = along * up + y[i] * front;
      if (col < 2 || row < 2 || col >= w - 2 || row >= h - 2) continue;
      const base = row * w + col;
      for (let j = 0; j < footprint.length; j++) {
        const pixel = base + footprint[j];
        if (depth[pixel] < d) {
          depth[pixel] = d;
          rgba[pixel] = colors[i];
        }
      }
    }
    ctx.putImageData(frame, 0, 0);
  };
}

export function cutaway() {
  const canvas = el<HTMLCanvasElement>("#cutaway");
  const button = el<HTMLButtonElement>("#spin");
  const icon = el<HTMLElement>("#spin i");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const turn = Math.PI * 2;
  let angle = turn * 0.058;
  let playing = !reduced.matches;
  let visible = false;
  let loading = false;
  let draw: ReturnType<typeof projector> | undefined;
  let request = 0;
  let last = 0;
  function paint() {
    angle = ((angle % turn) + turn) % turn;
    const degrees = Math.floor((360 * angle) / turn);
    canvas.setAttribute("aria-valuenow", String(degrees));
    canvas.setAttribute("aria-valuetext", degrees + " degrees");
    draw?.(angle);
  }
  function frame(t: number) {
    if (t - last >= 1000 / 24) {
      angle += (Math.min(t - last, 80) * turn) / 42000;
      last = t;
      paint();
    }
    request = requestAnimationFrame(frame);
  }
  function sync() {
    cancelAnimationFrame(request);
    if (playing && visible && draw && !document.hidden && !document.querySelector("dialog[open]")) {
      last = performance.now();
      request = requestAnimationFrame(frame);
    }
  }
  function play(on: boolean) {
    playing = on;
    button.title = on ? "Pause rotation" : "Start rotation";
    button.setAttribute("aria-label", button.title);
    icon.dataset.icon = on ? "pause" : "play";
    paintIcons();
    sync();
  }
  async function load() {
    if (loading || draw) return;
    loading = true;
    try {
      const data = await fetch(berlin("cameras/cutaway.bin"));
      if (!data.ok) throw new Error("Missing samples");
      draw = projector(canvas, new Uint8Array(await data.arrayBuffer()));
      paint();
      sync();
    } catch (error) {
      console.error("Couldn’t open the apartment cutaway", error);
      canvas.hidden = button.hidden = true;
      el(".model figcaption span").textContent = "The cutaway couldn’t load.";
    }
  }
  let start = 0,
    from = 0;
  canvas.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    start = e.clientX;
    from = angle;
    play(false);
  };
  canvas.onpointermove = (e) => {
    if (!canvas.hasPointerCapture(e.pointerId)) return;
    angle = from + ((e.clientX - start) * turn) / canvas.clientWidth;
    paint();
  };
  canvas.onkeydown = (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    switch (e.key) {
      case "ArrowRight":
      case "ArrowUp":
        angle += turn / 36;
        break;
      case "ArrowLeft":
      case "ArrowDown":
        angle -= turn / 36;
        break;
      case "Home":
        angle = 0;
        break;
      case "End":
        angle = (359.5 * turn) / 360;
        break;
      case " ":
        e.preventDefault();
        play(!playing);
        return;
      default:
        return;
    }
    e.preventDefault();
    play(false);
    paint();
  };
  button.onclick = () => play(!playing);
  play(playing);
  reduced.onchange = () => play(!reduced.matches);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) void load();
    sync();
  }).observe(canvas);
  document.addEventListener("visibilitychange", sync);
  const dialogs = new MutationObserver(sync);
  for (const dialog of document.querySelectorAll("dialog"))
    dialogs.observe(dialog, { attributeFilter: ["open"] });
}

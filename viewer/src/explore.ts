import { filmstrip } from "./filmstrip";
import { berlin, el, failure, show, stepper } from "./dom";
import type { LocalScene } from "./local";
import type { Guide, Quality, Room, Viewpoint } from "./types";
import type { SceneHandle } from "./walk/scene";

type Mode = "cover" | "loading" | "live";

function qualityMenu(guide: Guide) {
  const button = el("#choose");
  const menu = el("#quality");
  const choices = menu.querySelectorAll<HTMLButtonElement>("[data-quality]");
  let value: Quality = matchMedia("(max-width: 760px), (pointer:coarse)").matches ? "uniform" : "full";
  function open(visible: boolean) {
    button.setAttribute("aria-expanded", String(visible));
    menu.hidden = !visible;
  }
  function choose(key: Quality) {
    value = key;
    const label = key === "full" ? "Full detail" : "Light";
    const size = (guide.models[value].bytes / 1e6).toFixed(1);
    button.title = `Model quality · ${label} (${size} MB)`;
    button.setAttribute("aria-label", button.title);
    for (const choice of choices)
      choice.setAttribute("aria-pressed", String(choice.dataset.quality === value));
    open(false);
  }
  button.onclick = () => {
    open(Boolean(menu.hidden));
    if (!menu.hidden) menu.querySelector<HTMLButtonElement>("[aria-pressed=true]")?.focus();
  };
  for (const choice of choices)
    choice.onclick = () => {
      choose(choice.dataset.quality as Quality);
      button.focus();
    };
  document.addEventListener("pointerdown", (e) => {
    if (!(e.target as Element).closest(".split")) open(false);
  });
  document.addEventListener("focusin", (e) => {
    if (!(e.target as Element).closest(".split")) open(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !menu.hidden) {
      open(false);
      button.focus();
    }
  });
  choose(value);
  return { get: () => value, close: () => open(false) };
}

function cover(rooms: Room[]) {
  let revision = 0;
  let visible = 0;
  return async (i: number) => {
    const token = ++revision;
    if (visible === i) return;
    const room = rooms[i];
    const image = new Image();
    image.src = berlin("rooms/" + room.id + ".jpg");
    image.alt = "Reconstructed view · " + room.label;
    image.className = "poster";
    try {
      await image.decode();
      if (token !== revision) return;
      const previous = el("#poster");
      previous.removeAttribute("id");
      image.id = "poster";
      previous.after(image);
      visible = i;
      const motion = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 340;
      image
        .animate([{ opacity: 0 }, { opacity: 1 }], { duration: motion, easing: "ease-out" })
        .finished.then(() => previous.remove());
    } catch (error) {
      if (token === revision) failure("Couldn’t load the new viewpoint. Try a different room.", error);
    }
  };
}

export function explore(guide: Guide) {
  const { rooms } = guide;
  const enter = el<HTMLButtonElement>("#enter");
  const stage = el("#stage");
  const status = el("#load-status");
  const quality = qualityMenu(guide);
  const poster = cover(rooms);
  const reel = el(".shots .reel");
  const mark = filmstrip(
    reel,
    rooms.map(({ id, label }) => ({ path: "rooms/" + id + ".webp", label })),
    choose,
  );
  function highlight(key: number, label: string) {
    el("#shot-title").textContent = label;
    el("#shot-number").textContent = String(key + 1).padStart(2, "0");
    el(".index").hidden = key === -1;
    mark(key);
  }
  const warning = el("#walk-notice");
  const track = el(".local-track");
  const scrubber = el<HTMLInputElement>("#local-index");
  let local: LocalScene | undefined;
  let viewpoint: Viewpoint = rooms[0];
  let at = 0;
  let controller: AbortController | undefined;
  let scene: SceneHandle | undefined;
  let canvas: HTMLCanvasElement | undefined;
  let mode: Mode = "cover";

  function runIfVisible() {
    const active =
      !document.hidden && document.body.dataset.page === "explore" && !document.querySelector("dialog[open]");
    scene?.setInteractive(active);
    scene?.setRunning(active);
  }
  function setMode(next: Mode) {
    mode = next;
    document.body.dataset.mode = next;
    el(".shots").inert = next === "loading";
  }
  function jump() {
    scene?.jump(viewpoint.pose, viewpoint.fov);
    canvas?.focus({ preventScroll: true });
  }
  function pickLocal(i: number) {
    if (!local) return;
    const n = local.cameras.length;
    const index = (i + n) % n;
    viewpoint = local.cameras[index];
    scrubber.max = String(n - 1);
    scrubber.value = String(index);
    scrubber.style.setProperty("--progress", String((index * 100) / Math.max(1, n - 1)) + "%");
    highlight(-1, viewpoint.label);
    if (mode === "live") jump();
  }
  scrubber.oninput = () => pickLocal(Number(scrubber.value));

  function choose(i: number) {
    at = (i + rooms.length) % rooms.length;
    viewpoint = rooms[at];
    highlight(at, viewpoint.label);
    if (mode === "live") jump();
    else void poster(at);
  }
  function leave(focus = true) {
    if (mode === "cover") return;
    controller?.abort();
    controller = undefined;
    scene?.dispose();
    scene = undefined;
    canvas = undefined;
    stage.replaceChildren();
    local = undefined;
    track.hidden = true;
    reel.hidden = false;
    delete document.body.dataset.local;
    setMode("cover");
    warning.hidden = true;
    choose(at);
    if (focus) enter.focus({ preventScroll: true });
  }

  async function start(target?: Viewpoint, custom?: LocalScene) {
    if (mode !== "cover") leave(false);
    if (target) {
      viewpoint = target;
      highlight(-1, target.label);
    }
    if (custom) {
      local = custom;
      track.hidden = false;
      reel.hidden = true;
      document.body.dataset.local = "true";
      pickLocal(0);
    }
    const key = quality.get();
    quality.close();
    el("#problem").hidden = true;
    setMode("loading");
    controller = new AbortController();
    const { signal } = controller;
    canvas = document.createElement("canvas");
    canvas.tabIndex = 0;
    canvas.setAttribute(
      "aria-label",
      "Walk through the apartment. Drag to turn, click to walk, or use W A S D and the arrow keys.",
    );
    canvas.addEventListener(
      "webglcontextlost",
      () => {
        if (signal.aborted) return;
        leave();
        failure(
          "The graphics context was lost. Try the Light model or play the film.",
          new Error("WebGL context lost"),
        );
      },
      { signal },
    );
    stage.replaceChildren(canvas);
    status.textContent = local
      ? "Opening local scene…"
      : `Loading ${key === "full" ? "full" : "light"} model · ${(guide.models[key].bytes / 1e6).toFixed(1)} MB`;
    el("#cancel").focus({ preventScroll: true });
    try {
      const { startScene } = await import("./walk/scene");
      signal.throwIfAborted();
      const localUrl = local && URL.createObjectURL(local.file);
      if (localUrl) signal.addEventListener("abort", () => URL.revokeObjectURL(localUrl), { once: true });
      const handle = await startScene({
        canvas,
        signal,
        urls: localUrl ? [localUrl] : guide.files[key].map(berlin),
        bytes: local ? local.file.size : guide.models[key].bytes,
        startPose: viewpoint.pose,
        startFov: viewpoint.fov,
        floorPlan: local ? undefined : "berlin",
        eyeRange: local?.heights,
        onDecoded: () => {
          status.textContent = "Sorting splats…";
        },
        onWalkableFallback: (reason, detail) => {
          console.warn("Walkable area unavailable", reason, detail);
          warning.textContent = "Couldn’t find a safe walking area. Drag to look or switch cameras.";
          warning.hidden = false;
        },
      });
      if (signal.aborted) {
        handle.dispose();
        return;
      }
      scene = handle;
      setMode("live");
      runIfVisible();
      canvas.focus({ preventScroll: true });
    } catch (error) {
      if (signal.aborted) return;
      leave();
      failure(
        custom
          ? "Couldn’t open the local scene. Check the SPZ and WebGL 2 support."
          : "Couldn’t start 3D. Check WebGL 2 support, try Light or play the film.",
        error,
      );
    }
  }
  enter.disabled = false;
  enter.onclick = () => start();
  el("#cancel").onclick = () => leave();
  el("#exit").onclick = () => leave();
  el("#reset").onclick = jump;
  el("#help").onclick = () => {
    show("#instructions");
    runIfVisible();
  };
  document.addEventListener("visibilitychange", runIfVisible);
  document.addEventListener("close", runIfVisible, true);
  document.addEventListener("keydown", (e) => {
    if (document.body.dataset.page !== "explore" || document.querySelector("dialog[open]")) return;
    if (e.key === "Escape" && mode !== "cover") leave();
    if (
      !e.defaultPrevented &&
      mode === "cover" &&
      (e.key === "ArrowLeft" || e.key === "ArrowRight") &&
      !e.altKey &&
      !e.ctrlKey &&
      !e.metaKey &&
      el("#quality").hidden
    ) {
      e.preventDefault();
      choose(at + (e.key === "ArrowLeft" ? -1 : 1));
    }
  });
  stepper("#prev", "#next", (step) => (local ? pickLocal(Number(scrubber.value) + step) : choose(at + step)));
  choose(0);
  return { start, leave, runIfVisible };
}

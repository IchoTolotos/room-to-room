import { berlin, el, read } from "./dom";

type Patch = { name: string; polygon: [number, number][] };

async function showInputs() {
  const panel = el("#mask-views");
  const button = el<HTMLButtonElement>("#reveal");
  const toggle = (on: boolean) => {
    panel.classList.toggle("masked", on);
    button.setAttribute("aria-pressed", String(on));
    button.textContent = on ? "Hide masks" : "Show masks";
  };
  const views = await read<Patch[]>("completion/patch.json");
  const crops = await Promise.all(
    views.map(async ({ name, polygon }, i) => {
      const image = new Image();
      image.src = berlin("completion/" + name);
      image.alt = `Guitar on the living room wall, view ${i + 1} of ${views.length}`;
      await image.decode();
      const crop = document.createElement("div");
      const mask = document.createElement("span");
      const points = polygon.map(
        ([x, y]) => `${(x / image.naturalWidth) * 100}% ${(y / image.naturalHeight) * 100}%`,
      );
      mask.style.clipPath = "polygon(" + points.join(",") + ")";
      const view = document.createElement("div");
      view.append(image, mask);
      crop.append(view);
      return crop;
    }),
  );
  panel.replaceChildren(...crops);
  button.onclick = () => toggle(!panel.classList.contains("masked"));
  button.disabled = false;
  toggle(true);
}

export function completion() {
  const observer = new IntersectionObserver(
    ([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      showInputs().catch((error) => {
        console.error("Couldn’t load the example completion inputs", error);
        el("#mask-views").textContent = "The guitar views couldn’t load.";
        el("#reveal").hidden = true;
      });
    },
    { rootMargin: "160px" },
  );
  observer.observe(el("#mask-views"));
}
